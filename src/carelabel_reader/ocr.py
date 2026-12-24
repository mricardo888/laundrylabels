"""In-process text detection and recognition with the installed RapidOCR models."""

from importlib.resources import files
from math import ceil, floor

from PIL import Image

from .types import Box, Line

_MODELS = {
    "det_model_path": "ch_PP-OCRv4_det_infer.onnx",
    "cls_model_path": "ch_ppocr_mobile_v2.0_cls_infer.onnx",
    "rec_model_path": "ch_PP-OCRv4_rec_infer.onnx",
}


def _model_paths() -> dict[str, str]:
    directory = files("rapidocr_onnxruntime").joinpath("models")
    paths = {}
    for key, filename in _MODELS.items():
        path = directory.joinpath(filename)
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing OCR asset {filename}. Reinstall rapidocr-onnxruntime==1.4.4."
            )
        paths[key] = str(path)
    return paths


def _reading_order(lines: list[Line]) -> list[Line]:
    """Keep fragments in one row left to right, allowing small vertical offsets."""
    rows: list[list[Line]] = []
    for line in sorted(lines, key=lambda item: item.box_xyxy[1]):
        _, top, _, bottom = line.box_xyxy
        if rows:
            _, y1, _, y2 = rows[-1][0].box_xyxy
            overlap = min(bottom, y2) - top
            if overlap >= 0.5 * min(bottom - top, y2 - y1):
                rows[-1].append(line)
                continue
        rows.append([line])
    return [item for row in rows for item in sorted(row, key=lambda x: x.box_xyxy[0])]


class OCR:
    """Load the three CPU sessions once and reuse them for each garment."""

    def __init__(self) -> None:
        import onnxruntime as ort

        ort.disable_telemetry_events()
        from rapidocr_onnxruntime import RapidOCR

        self._engine = RapidOCR(
            **_model_paths(),
            intra_op_num_threads=2,
            inter_op_num_threads=1,
            # Bound detection memory for narrow labels.
            det_limit_type="max",
            det_limit_side_len=1600,
        )

    def read_crop(self, image: Image.Image, box: Box) -> list[tuple[str, float]]:
        """Recognize one short text in a known place, without searching for text first."""
        left, top, right, bottom = map(round, box)
        width, height = right - left, bottom - top
        if min(width, height) < 8 or max(width, height) > 16 * min(width, height):
            return []
        found, _ = self._engine(
            image.crop((left, top, right, bottom)), use_det=False, use_cls=False, use_rec=True
        )
        return [(text, float(score)) for text, score in found or []]

    def read(self, image: Image.Image) -> list[Line]:
        """Read orientation-corrected RGB pixels in the input coordinate space."""
        if image.mode != "RGB":
            image = image.convert("RGB")
        if min(image.size) < 16 or max(image.size) > 64 * min(image.size):
            return []
        detections, _ = self._engine(image)
        lines = []
        for quad, text, score in detections or []:
            x, y = zip(*quad)
            left, top = max(0, floor(min(x))), max(0, floor(min(y)))
            right = min(image.width, ceil(max(x)))
            bottom = min(image.height, ceil(max(y)))
            if text.strip() and right > left and bottom > top:
                lines.append(Line(text.strip(), float(score), (left, top, right, bottom)))
        return _reading_order(lines)
