"""Cross-check detected wash temperatures against the number OCR reads inside the tub."""

import re
from dataclasses import replace

from .types import Line, Symbol

# A lone two-digit Celsius value. Fahrenheit equivalents are ignored.
_CELSIUS = re.compile(r"(?<!\d)(\d{2})(?!\d)(?!\s*[°º]?\s*F)", re.IGNORECASE)


def _inside(line: Line, symbol: Symbol) -> bool:
    """At least half of the text box must lie within the symbol box."""
    a, b = line.box_xyxy, symbol.box_xyxy
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    area = (a[2] - a[0]) * (a[3] - a[1])
    return min(width, height) > 0 and 2 * width * height >= area


def check_wash_temperature(symbols: list[Symbol], lines: list[Line]) -> tuple[list[Symbol], list[str]]:
    """Withhold a temperature that the printed number contradicts. Never pick a winner."""
    checked, warnings = [], []
    for symbol in symbols:
        match = re.fullmatch(r"wash_(\d+)", symbol.id)
        printed = {
            number
            for line in lines
            if match and _inside(line, symbol)
            for number in _CELSIUS.findall(line.text)
        }
        conflicts = sorted(printed - {match[1]}) if match else []
        if conflicts:
            warnings.append(f"wash_temperature_conflict:{match[1]}:{','.join(conflicts)}")
            symbol = replace(symbol, id="wash_unknown")
        checked.append(symbol)
    return checked, warnings
