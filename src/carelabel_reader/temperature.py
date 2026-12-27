"""Cross-check detected wash temperatures against the number OCR reads inside the tub."""

import re
import unicodedata
from collections.abc import Callable
from dataclasses import replace

from .types import Box, Line, Region, Symbol

# A lone two-digit Celsius value. Fahrenheit equivalents are ignored.
_CELSIUS = re.compile(r"(?<!\d)(\d{2})(?!\d)(?!\s*[°º]?\s*F)", re.IGNORECASE)


# Where the number sits, as fractions of the tub box: whole tub, above dots, lower half.
_CROPS = ((0.12, 0.2, 0.88, 0.72), (0.15, 0.25, 0.85, 0.6), (0.12, 0.3, 0.88, 0.85))
# Printed wash temperatures. OCR also produces others, such as 06 for an upside-down 90.
_PRINTED = {"20", "30", "40", "50", "60", "70", "90", "95"}
# wash_90 covers both 90 °C and ISO 3758 95 °C (6-dot) wash tubs.
_AGREES = {"90": {"90", "95"}}
_MIN_SCORE = 0.6

# Reads the text in a box of the photo as (text, score) pairs.
ReadCrop = Callable[[Region], list[tuple[str, float]]]


def _celsius_numbers(text: str) -> list[str]:
    # NFKC turns fullwidth digits, ℃ (U+2103) and ℉ (U+2109) into ASCII digits, °C and °F.
    return [n for n in _CELSIUS.findall(unicodedata.normalize("NFKC", text)) if n in _PRINTED]


def _numbers_in_tub(box: Box, read_crop: ReadCrop) -> set[str]:
    """Read the tub up close. Text search over the whole photo misses many of these small numbers."""
    x, y, right, bottom = box
    width, height = right - x, bottom - y
    return {
        number
        for a, b, c, d in _CROPS
        for text, score in read_crop((x + a * width, y + b * height, x + c * width, y + d * height))
        if score >= _MIN_SCORE
        for number in _celsius_numbers(text)
    }


def _inside(line: Line, symbol: Symbol) -> bool:
    """At least half of the text box must lie within the symbol box."""
    a, b = line.box_xyxy, symbol.box_xyxy
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    area = (a[2] - a[0]) * (a[3] - a[1])
    return min(width, height) > 0 and 2 * width * height >= area


def check_wash_temperature(
    symbols: list[Symbol], lines: list[Line], read_crop: ReadCrop | None = None
) -> tuple[list[Symbol], list[str]]:
    """Withhold a temperature that the printed number contradicts. Never pick a winner.

    When the text lines hold no number for a tub, read_crop is used to look inside it.
    """
    checked, warnings = [], []
    for symbol in symbols:
        match = re.fullmatch(r"wash_(\d+)", symbol.id)
        if match is not None:
            detected = match[1]
            printed = {
                number
                for line in lines
                if _inside(line, symbol)
                for number in _celsius_numbers(line.text)
            }
            if not printed and read_crop is not None:
                printed = _numbers_in_tub(symbol.box_xyxy, read_crop)
            conflicts = sorted(printed - _AGREES.get(detected, {detected}))
            if conflicts:
                warnings.append(f"wash_temperature_conflict:{detected}:{','.join(conflicts)}")
                symbol = replace(symbol, id="wash_unknown")
        checked.append(symbol)
    return checked, warnings
