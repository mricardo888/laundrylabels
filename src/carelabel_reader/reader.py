"""Reusable, local-only reader."""

from dataclasses import replace
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageOps

from .detector import Detector
from .ocr import OCR
from .parser import parse_composition
from .symbols import CATEGORIES, category, prohibits
from .temperature import check_wash_temperature
from .types import Box, Line, Result, Symbol


def upright_rgb(image: Image.Image) -> Image.Image:
    """Apply the EXIF rotation and flatten any transparency onto white.

    Transparent pixels usually hold black, so converting straight to RGB would hide dark print.
    """
    image = ImageOps.exif_transpose(image)
    if not image.has_transparency_data:
        return image.convert("RGB")
    flat = Image.new("RGBA", image.size, "white")
    flat.alpha_composite(image.convert("RGBA"))
    return flat.convert("RGB")


def unrotate_box(box: Box, transpose: Image.Transpose, size: tuple[int, int]) -> Box:
    """Map a box from the rotated upright frame back to the input image's (width, height)."""
    width, height = size
    x1, y1, x2, y2 = box
    if transpose == Image.Transpose.ROTATE_90:
        return (width - y2, x1, width - y1, x2)
    if transpose == Image.Transpose.ROTATE_180:
        return (width - x2, height - y2, width - x1, height - y1)
    if transpose == Image.Transpose.ROTATE_270:
        return (y1, height - x2, y2, height - x1)
    return box


def care_warnings(symbols: list[Symbol]) -> list[str]:
    """Flag contradictions and gaps that a reader of the result should check on the label."""
    warnings = []
    groups: dict[str | None, set[str]] = {}
    for symbol in symbols:
        groups.setdefault(category(symbol.id), set()).add(symbol.id)
    for group in CATEGORIES:
        ids = groups.get(group, set())
        if any(map(prohibits, ids)) and not all(map(prohibits, ids)):
            warnings.append(f"care_conflict:{group}")
    if symbols:
        missing = [group for group in CATEGORIES if group not in groups]
        if missing:
            warnings.append("care_missing:" + ",".join(missing))
    return warnings


class Reader:
    """Read a care label photo with the bundled detector, or a model directory exported from Colab.

    ocr_only=True skips symbol detection and reads only text and fiber composition.
    """

    def __init__(
        self,
        model_dir: str | Path | None = None,
        *,
        ocr_only: bool = False,
        threshold: float | None = None,
    ) -> None:
        if ocr_only and (model_dir is not None or threshold is not None):
            raise ValueError("ocr_only cannot be combined with detector options")
        directory = Path(model_dir) if model_dir is not None else Path(__file__).parent / "assets"
        self.detector = None if ocr_only else Detector(directory, threshold)
        self.ocr = OCR()

    def read(self, source: str | Path | bytes | Image.Image) -> Result:
        if isinstance(source, Image.Image):
            image = upright_rgb(source)
        else:
            if isinstance(source, str) and "://" in source:
                raise ValueError("Pass a local path, bytes or a PIL image.")
            with Image.open(BytesIO(source) if isinstance(source, bytes) else source) as handle:
                image = upright_rgb(handle)

        lines = self.ocr.read(image)
        transpose = self.ocr.detect_rotation(image, lines)
        if transpose is not None:
            work = image.transpose(transpose)
            lines = self.ocr.read(work)
        else:
            work = image

        symbols, flags = self.detector.detect(work) if self.detector else ([], ["ocr_only"])
        symbols, conflicts = check_wash_temperature(
            symbols, lines, lambda box: self.ocr.read_crop(work, box)
        )
        if transpose is not None:
            symbols = [
                replace(s, box_xyxy=unrotate_box(s.box_xyxy, transpose, image.size))
                for s in symbols
            ]
            lines = [
                Line(line.text, line.score, unrotate_box(line.box_xyxy, transpose, image.size))
                for line in lines
            ]
        flags.extend(conflicts)
        if self.detector:
            flags.extend(care_warnings(symbols))
        fibers, warnings = parse_composition(lines)
        if not lines:
            flags.append("no_text_detected")
        if any(line.score < 0.8 for line in lines):
            flags.append("low_text_confidence")
        return Result(symbols, lines, fibers, flags + warnings)
