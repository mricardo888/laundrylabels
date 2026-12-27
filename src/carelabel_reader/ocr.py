"""In-process text detection and recognition with the installed RapidOCR models."""

from collections.abc import Sequence
from importlib.resources import files
from math import ceil, floor
from typing import Protocol, cast

from PIL import Image

from .types import Line, Region


class _RecOutput(Protocol):
    txts: Sequence[str] | None
    scores: Sequence[float] | None


class _FullOutput(_RecOutput, Protocol):
    boxes: Sequence[Sequence[Sequence[float]]] | None


class _ClsOutput(Protocol):
    cls_res: Sequence[tuple[str, float]] | None


_MODELS = {
    "Det.model_path": "PP-OCRv6_det_small.onnx",
    "Cls.model_path": "ch_ppocr_mobile_v2.0_cls_mobile.onnx",
    "Rec.model_path": "PP-OCRv6_rec_small.onnx",
}


def _model_paths() -> dict[str, str]:
    directory = files("rapidocr").joinpath("models")
    paths = {}
    for key, filename in _MODELS.items():
        path = directory.joinpath(filename)
        if not path.is_file():
            raise FileNotFoundError(
                f'Missing OCR asset {filename}. Reinstall with: pip install "rapidocr>=3.10.1,<3.11"'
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
    """Load each CPU session on first use and reuse it for every garment."""

    def __init__(self) -> None:
        import onnxruntime as ort

        ort.disable_telemetry_events()
        from rapidocr import RapidOCR

        params = {
            # Explicit paths to the bundled models, so RapidOCR never tries to download one.
            **_model_paths(),
            "Global.log_level": "error",
            "EngineConfig.onnxruntime.intra_op_num_threads": 2,
            "EngineConfig.onnxruntime.inter_op_num_threads": 1,
            # Bound detection memory for narrow labels.
            "Det.limit_type": "max",
            "Det.limit_side_len": 1600,
        }
        self._engine = RapidOCR(params=params)
        # RapidOCR remembers use_det and use_cls from one call to the next, so crops get their own
        # engine instead of switching detection off for the following photo.
        self._recognizer = RapidOCR(params={**params, "Global.use_det": False, "Global.use_cls": False})
        self._classifier = RapidOCR(params={**params, "Global.use_det": False, "Global.use_rec": False})

    def detect_rotation(self, image: Image.Image, lines: list[Line]) -> Image.Transpose | None:
        """Return the transpose needed to make a rotated label photo upright, or None."""
        if not lines or getattr(self, "_classifier", None) is None:
            return None
        votes = {0: 0, 90: 0, 180: 0, 270: 0}
        for line in lines:
            clean = line.text.strip()
            if len(clean) < 2:
                continue
            left, top, right, bottom = line.box_xyxy
            width, height = right - left, bottom - top
            if min(width, height) < 8 or max(width, height) < 2 * min(width, height):
                continue
            crop = image.crop((left, top, right, bottom))
            tall = height > width
            if tall:
                crop = crop.transpose(Image.Transpose.ROTATE_90)
            res = cast(_ClsOutput, self._classifier(crop))
            if not res.cls_res:
                continue
            label, score = res.cls_res[0]
            if float(score) < 0.8:
                continue
            inverted = "180" in str(label)
            if not tall:
                angle = 180 if inverted else 0
            else:
                angle = 270 if inverted else 90
            votes[angle] += len(clean)
        total = sum(votes.values())
        if total < 3:
            return None
        best = max(votes, key=lambda k: votes[k])
        if best == 0 or votes[best] < 0.7 * total:
            return None
        return {
            90: Image.Transpose.ROTATE_90,
            180: Image.Transpose.ROTATE_180,
            270: Image.Transpose.ROTATE_270,
        }[best]

    def read_crop(self, image: Image.Image, box: Region) -> list[tuple[str, float]]:
        """Recognize one short text in a known place, without searching for text first."""
        left, top, right, bottom = map(round, box)
        width, height = right - left, bottom - top
        if min(width, height) < 8 or max(width, height) > 16 * min(width, height):
            return []
        found = cast(_RecOutput, self._recognizer(image.crop((left, top, right, bottom))))
        if found.txts is None or found.scores is None:
            return []
        return [(text, float(score)) for text, score in zip(found.txts, found.scores)]

    def read(self, image: Image.Image) -> list[Line]:
        """Read orientation-corrected RGB pixels in the input coordinate space."""
        if image.mode != "RGB":
            image = image.convert("RGB")
        if min(image.size) < 16 or max(image.size) > 64 * min(image.size):
            return []
        found = cast(_FullOutput, self._engine(image))
        if found.boxes is None or found.txts is None or found.scores is None:
            return []
        lines = []
        for quad, text, score in zip(found.boxes, found.txts, found.scores):
            x, y = zip(*quad)
            left, top = max(0, floor(min(x))), max(0, floor(min(y)))
            right = min(image.width, ceil(max(x)))
            bottom = min(image.height, ceil(max(y)))
            if text.strip() and right > left and bottom > top:
                lines.append(Line(text.strip(), float(score), (left, top, right, bottom)))
        return _reading_order(lines)
