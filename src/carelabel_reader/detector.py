"""Decode the RF-DETR Nano export created by training/export.py."""

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from .types import Box, Symbol

FULL_IMAGE = 0.9  # share of the image area
FULL_IMAGE_SCORE = 0.7


def overlap(a: Box, b: Box) -> float:
    def area(box: Box) -> int:
        return (box[2] - box[0]) * (box[3] - box[1])

    common = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return common / (area(a) + area(b) - common)


class Detector:
    def __init__(self, directory: Path, threshold: float | None = None) -> None:
        import onnxruntime as ort

        ort.disable_telemetry_events()

        model, config = directory / "symbols.onnx", directory / "symbols.json"
        if not (model.is_file() and config.is_file()):
            raise FileNotFoundError(
                f"Expected symbols.onnx and symbols.json in {directory}. "
                "Pass a folder that holds both files or use Reader(ocr_only=True)."
            )
        meta = json.loads(config.read_text(encoding="utf-8"))
        if meta["schema_version"] != 1:
            raise ValueError("Unsupported detector schema version")
        self.names = meta["classes"]
        self.size = int(meta["size"])
        self.threshold = float(meta["threshold"] if threshold is None else threshold)
        if (
            not self.names
            or len(self.names) != len(set(self.names))
            or self.size <= 0
            or not 0 < self.threshold <= 1
        ):
            raise ValueError("Invalid detector metadata or threshold")
        self.mean, self.std = (np.asarray(meta[k], np.float32) for k in ("mean", "std"))
        if (
            self.mean.shape != (3,)
            or self.std.shape != (3,)
            or np.any(self.std <= 0)
            or not np.isfinite([self.mean, self.std]).all()
        ):
            raise ValueError("Expected three normalization values per channel")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        self.session = ort.InferenceSession(
            str(model), sess_options=opts, providers=["CPUExecutionProvider"]
        )

    def detect(self, image: Image.Image) -> tuple[list[Symbol], list[str]]:
        # Pillow averages all source pixels when shrinking. OpenCV's linear mode skips most of them in
        # a large photo, which breaks up thin symbol lines. training/evaluate.py resizes the same way.
        small = image.convert("RGB").resize((self.size, self.size), Image.Resampling.BILINEAR)
        scaled = np.asarray(small, dtype=np.float32) / 255.0
        x = (scaled - self.mean) / self.std
        boxes, logits = self.session.run(["dets", "labels"], {"input": x.transpose(2, 0, 1)[None]})
        if (
            boxes.ndim != 3
            or boxes.shape[0] != 1
            or boxes.shape[-1] != 4
            or logits.shape != (1, boxes.shape[1], len(self.names) + 1)
        ):
            raise ValueError(
                "Model output incompatible with symbols.json. Re-export both files together."
            )
        if not np.isfinite(boxes).all() or not np.isfinite(logits).all():
            raise ValueError("Nonfinite model output")
        scores = 1 / (1 + np.exp(-np.clip(logits[0, :, :-1], -80, 80)))
        candidates: list[Symbol] = []
        warnings: list[str] = []
        for (cx, cy, w, h), row in zip(boxes[0], scores):
            c = int(row.argmax())
            if row[c] < self.threshold:
                continue
            xyxy = np.clip([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 0, 1)
            x1, y1, x2, y2 = xyxy * [*image.size, *image.size]
            if x2 <= x1 or y2 <= y1:
                continue
            box = (math.floor(x1), math.floor(y1), math.ceil(x2), math.ceil(y2))
            # The training data still holds some boxes drawn around a whole photo. A real symbol
            # almost never fills the frame, so such a box needs high confidence to count.
            if (x2 - x1) * (y2 - y1) >= FULL_IMAGE * image.width * image.height and row[
                c
            ] < FULL_IMAGE_SCORE:
                warnings.append("full_image_box_ignored")
                continue
            if (row >= self.threshold).sum() > 1:
                warnings.append("ambiguous_symbol")
                continue
            candidates.append(Symbol(self.names[c], float(row[c]), box))

        keep: list[Symbol] = []
        for obj in sorted(candidates, key=lambda a: -a.score):
            matches = [
                other
                for other in candidates
                if other is not obj and overlap(obj.box_xyxy, other.box_xyxy) > 0.6
            ]
            if any(other.id != obj.id for other in matches):
                warnings.append("conflicting_symbols")
            elif not any(other in keep for other in matches):
                keep.append(obj)
        if not keep:
            warnings.append("no_symbols_detected")
        return sorted(keep, key=lambda o: (o.box_xyxy[1], o.box_xyxy[0])), list(dict.fromkeys(warnings))
