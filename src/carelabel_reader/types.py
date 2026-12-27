"""Public result types, independent of image and model runtimes."""

from dataclasses import asdict, dataclass

from .symbols import CATEGORIES, MEANINGS, category

Box = tuple[int, int, int, int]
Region = tuple[float, float, float, float]


@dataclass
class Line:
    text: str
    score: float
    box_xyxy: Box


@dataclass
class Symbol:
    id: str
    score: float
    box_xyxy: Box

    @property
    def meaning(self) -> str:
        return MEANINGS.get(self.id, "Unknown symbol. Check the original label.")


@dataclass
class Fiber:
    section: str
    fiber: str
    percent: float
    line_ids: list[int]


@dataclass
class Result:
    symbols: list[Symbol]
    lines: list[Line]
    composition: list[Fiber]
    warnings: list[str]

    @property
    def care(self) -> dict[str, list[str]]:
        """Detected symbol IDs grouped by care category. An empty list means none was detected,
        which is not permission: the symbol may be missing from the label or missed by the model."""
        grouped: dict[str, list[str]] = {name: [] for name in CATEGORIES}
        for symbol in self.symbols:
            group = category(symbol.id)
            if group and symbol.id not in grouped[group]:
                grouped[group].append(symbol.id)
        return grouped

    @property
    def raw_text(self) -> str:
        return "\n".join(line.text for line in self.lines)

    def to_dict(self) -> dict:
        """Return a detached JSON-compatible result with one-based line IDs."""
        return {
            "symbols": [
                {
                    "id": s.id,
                    "meaning": s.meaning,
                    "score": float(s.score),
                    "box_xyxy": list(map(int, s.box_xyxy)),
                }
                for s in self.symbols
            ],
            "lines": [
                {
                    "id": i,
                    "text": line.text,
                    "score": float(line.score),
                    "box_xyxy": list(map(int, line.box_xyxy)),
                }
                for i, line in enumerate(self.lines, start=1)
            ],
            "care": {
                group: [{"id": i, "meaning": MEANINGS.get(i, "Unknown symbol.")} for i in ids]
                for group, ids in self.care.items()
            },
            "raw_text": self.raw_text,
            "composition": [asdict(fiber) for fiber in self.composition],
            "warnings": list(self.warnings),
        }
