"""Conservative, deterministic extraction of printed component percentages."""

import math
import re
import unicodedata
from itertools import groupby
from typing import NamedTuple

from .types import Fiber, Line

# Names in each group resolve to the first spelling. Keep distinct materials
# separate even when they can belong to a broader family (e.g. viscose, modal).
_FIBERS = (
    "cotton|coton|algodon|algodao|baumwolle|cotone",
    "polyester|poliester|poliestere|pes",
    "elastane|elastan|elasthane|elastano|spandex|lycra",
    "nylon|nailon",
    "polyamide|poliamida|poliammide",
    "wool|laine|lana|wolle",
    "merino wool|merino",
    "cashmere|cachemire",
    "mohair",
    "alpaca",
    "angora",
    "silk|soie|seta|seda|seide",
    "linen|flax|lin|lino|leinen",
    "viscose|viscosa",
    "rayon",
    "lyocell",
    "modal",
    "bamboo",
    "hemp",
    "acrylic|acrylique|acrilico",
    "modacrylic",
    "acetate",
    "triacetate",
    "polyurethane",
    "polypropylene",
    "polyethylene",
    "aramid",
    "cupro",
    "down",
    "feather|feathers",
    "rubber",
    "other fibers|other fibres",
)
_SECTIONS = (
    "main|main fabric|body",
    "shell|outer shell|outer fabric|outer|exterior",
    "lining|inner lining|doublure|forro|futter",
    "filling|fill|padding|insulation",
    "sleeves|sleeve",
    "sleeve lining",
    "body lining",
    "trim",
    "collar",
    "rib|ribbing",
    "pocket lining|pocketing",
    "contrast",
    "hood",
)


def _aliases(groups: tuple[str, ...]) -> dict[str, str]:
    # The recognizer sometimes joins the words of a multiword heading.
    return {
        form: group.split("|")[0]
        for group in groups
        for name in group.split("|")
        for form in (name, name.replace(" ", ""))
    }


_FIBER = _aliases(_FIBERS)
_SECTION = _aliases(_SECTIONS)
_NAMES = "|".join(sorted(_FIBER.keys() | _SECTION.keys(), key=len, reverse=True))
_TOKEN = re.compile(
    r"(?P<percent>[-−+]?[0-9.,]+)\s*%"
    rf"|(?P<name>(?<![a-z])(?:{_NAMES})(?![a-z]))"
    r"|(?P<modifier>organic|recycled|pure|combed|virgin|certified|and)\b"
    r"|(?P<other>\w+|%)"
)


class _Token(NamedTuple):
    kind: str
    value: str
    line: int


def _normalize(text: str) -> str:
    folded = unicodedata.normalize("NFKD", text.casefold())
    unaccented = "".join(c for c in folded if not unicodedata.combining(c))
    # The comma in "cotton,20%" separates fields. Keep numeric decimal commas.
    return " ".join(re.sub(r"(?<=[a-z]),", " ", unaccented).split())


def _pairs(tokens: list[_Token]) -> list[tuple[_Token, _Token]] | None:
    """A pair must have one percentage and one fiber in either order."""
    if len(tokens) % 2:
        return None
    pairs = []
    for left, right in zip(tokens[::2], tokens[1::2]):
        if left.kind == right.kind:
            return None
        pairs.append((left, right) if left.kind == "fiber" else (right, left))
    return pairs


def _extract(tokens: list[_Token], section: str, warnings: list[str]) -> list[Fiber]:
    # Prefer complete lines over connecting a stranded token to a valid next line.
    matches = []
    pending: list[_Token] = []

    def finish() -> None:
        pairs = _pairs(pending)
        if pairs is None:
            warnings.append(f"composition_ambiguous:{section}")
        else:
            matches.extend(pairs)
        pending.clear()

    for _, group in groupby(tokens, key=lambda t: t.line):
        line = list(group)
        pairs = _pairs(line)
        if pairs is None:
            pending.extend(line)
        else:
            finish()
            matches.extend(pairs)
    finish()
    return [Fiber(section, f.value, float(p.value), sorted({f.line, p.line})) for f, p in matches]


def _deduplicate(items: list[Fiber]) -> list[Fiber]:
    """Drop repeated complete translations only if all blends agree."""
    total = 0.0
    blocks: list[list[Fiber]] = []
    block: list[Fiber] = []
    for item in items:
        block.append(item)
        total += item.percent
        if math.isclose(total, 100):
            blocks.append(block)
            block = []
            total = 0.0
    if block or len(blocks) < 2:
        return items
    signatures = {tuple(sorted((f.fiber, f.percent) for f in b)) for b in blocks}
    if len(signatures) != 1:
        return items
    return blocks[0]


def parse_composition(lines: list[Line]) -> tuple[list[Fiber], list[str]]:
    """Parse OCR lines in reading order. Retain original one-based source IDs."""
    section = "main"
    by_section: dict[str, list[Fiber]] = {}
    warnings: list[str] = []
    tokens: list[_Token] = []

    def flush() -> None:
        if tokens:
            items = _extract(tokens, section, warnings)
            if items:
                by_section.setdefault(section, []).extend(items)
            tokens.clear()

    for line_id, line in enumerate(lines, 1):
        text = _normalize(line.text)
        if not text:
            flush()
        for match in _TOKEN.finditer(text):
            kind, value = match.lastgroup, match.group()
            if kind == "modifier":
                continue
            if kind == "name" and value in _SECTION:
                flush()
                section = _SECTION[value]
            elif kind == "name":
                item = _Token("fiber", _FIBER[value], line_id)
                # Cotton / coton / algodón can all describe the same percentage.
                if not tokens or tokens[-1] != item:
                    tokens.append(item)
            elif kind == "percent":
                value = match["percent"].replace(",", ".")
                if not re.fullmatch(r"(?:\d+|\d*\.\d+)", value) or not 0 < float(value) <= 100:
                    flush()
                    warnings.append(f"composition_invalid_percentage:{line_id}")
                else:
                    tokens.append(_Token("percent", value, line_id))
            else:
                # Unrelated words or stray numbers must not join distant pairs.
                flush()
                if value == "%":
                    warnings.append(f"composition_invalid_percentage:{line_id}")
    flush()

    result = []
    for section, items in by_section.items():
        items = _deduplicate(items)
        if not math.isclose(sum(f.percent for f in items), 100):
            warnings.append(f"composition_total:{section}")
        if len({f.fiber for f in items}) < len(items):
            warnings.append(f"composition_repeated_fiber:{section}")
        result.extend(items)
    if not result:
        warnings.append("composition_not_found")
    return result, list(dict.fromkeys(warnings))
