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
    "cotton|coton|algodon|algodao|baumwolle|cotone|綿|棉|면",
    "polyester|poliester|poliestere|pes|ポリエステル|聚酯纤维|聚酯纖維|涤纶|滌綸|폴리에스터|폴리에스테르",
    "elastane|elastan|elasthane|elasthanne|elastano|spandex|lycra|氨纶|氨綸|彈性纖維",
    "nylon|nailon|ナイロン|锦纶|錦綸|尼龙|尼龍|나일론",
    "polyamide|poliamida|poliammide|ポリアミド|聚酰胺纤维|聚醯胺纖維|폴리아미드",
    "wool|laine|lana|wolle|毛|ウール|羊毛|绵羊毛|綿羊毛|모|양모",
    "merino wool|merino",
    "cashmere|cachemire|カシミヤ|カシミア|山羊绒|山羊絨|羊绒|羊絨|캐시미어",
    "mohair|モヘヤ|モヘア|马海毛|馬海毛|모헤어",
    "alpaca|アルパカ|羊驼毛|羊駝毛|알파카",
    "angora|アンゴラ|兔毛|安哥拉兔毛|앙고라",
    "silk|soie|seta|seda|seide|絹|シルク|桑蚕丝|桑蠶絲|蚕丝|蠶絲|真丝|真絲|견|실크",
    "linen|flax|lin|lino|leinen|麻|亜麻|亞麻|亚麻|リネン|마|린넨",
    "viscose|viscosa|ビスコース|粘纤|粘胶纤维|黏膠纖維|비스코스",
    "rayon|レーヨン|人造丝|人造絲|嫘縈|레이온",
    "lyocell|リヨセル|莱赛尔|萊賽爾|天丝|天絲|라이오셀",
    "modal|モダール|莫代尔|莫代爾|모달",
    "bamboo",
    "hemp|ヘンプ|大麻|汉麻|漢麻",
    "acrylic|acrylique|acrilico|アクリル|腈纶|腈綸|聚丙烯腈纤维|壓克力纖維|아크릴",
    "modacrylic",
    "acetate|アセテート|醋纤|醋酯纤维|醋酸纖維|아세테이트",
    "triacetate|トリアセテート|三醋酯纤维|三醋酸纖維",
    "polyurethane|ポリウレタン|聚氨酯纤维|聚氨酯彈性纖維|폴리우레탄",
    "polypropylene|ポリプロピレン|丙纶|丙綸",
    "polyethylene",
    "aramid",
    "cupro|キュプラ|铜氨纤维|銅氨纖維",
    "down|ダウン|羽绒|羽絨|鸭绒|鴨絨|鹅绒|鵝絨|다운",
    "feather|feathers|フェザー|羽毛|깃털",
    "rubber",
    "other fibers|other fibres|その他の繊維|その他|其他纤维|其他纖維|기타섬유",
)
_SECTIONS = (
    "main|main fabric|body|本体|身頃|主料|大身",
    "shell|outer shell|outer fabric|outer|exterior|表地|表側|面料|表布|겉감",
    "lining|inner lining|doublure|forro|futter|裏地|裏側|里料|裡布|内里|안감",
    "filling|fill|padding|insulation|中わた|中綿|詰め物|詰物|填充物|填料|충전재",
    "sleeves|sleeve",
    "sleeve lining",
    "body lining",
    "trim|付属|装飾|辅料|配料",
    "collar",
    "rib|ribbing|リブ部分|リブ|罗纹|羅紋",
    "pocket lining|pocketing",
    "contrast|別布|配色|배색",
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
    r"|(?P<prose>(?<![a-z])exclusive of (?:trim|trimming|decoration|ornamentation|elastic)(?![a-z]))"
    rf"|(?P<name>(?<![a-z])(?:{_NAMES})(?![a-z]))"
    r"|(?P<modifier>(?<![a-z])(?:organic|recycled|pure|combed|virgin|certified|and)(?![a-z])"
    r"|オーガニック|リサイクル|再生)"
    r"|(?P<other>\w+|%)"
)


class _Token(NamedTuple):
    kind: str
    value: str
    line: int


def _strip_latin_accents(match: re.Match[str]) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFD", match.group()) if not unicodedata.combining(c)
    )


def _normalize(text: str) -> str:
    folded = unicodedata.normalize("NFKC", text).casefold()
    unaccented = re.sub(r"[\u00c0-\u024f]+", _strip_latin_accents, folded)
    # The comma in "cotton,20%" or "綿、20%" separates fields. Keep numeric decimal commas.
    return " ".join(re.sub(r"(?<=[^\W\d_]),|、", " ", unaccented).split())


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


def _extract(
    tokens: list[_Token], section: str, warnings: list[str], prose_lines: set[int]
) -> list[Fiber]:
    # Prefer complete lines over connecting a stranded token to a valid next line.
    matches = []
    pending: list[_Token] = []

    def finish() -> None:
        if not pending:
            return
        pairs = _pairs(pending)
        if pairs is None:
            if not all(t.kind == "fiber" and t.line in prose_lines for t in pending):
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
    prose_lines: set[int] = set()

    def flush() -> None:
        if tokens:
            items = _extract(tokens, section, warnings, prose_lines)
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
            elif kind == "prose":
                prose_lines.add(line_id)
                flush()
            else:
                # Unrelated words or stray numbers must not join distant pairs.
                if value != "%" and not re.fullmatch(r"[-−+]?[0-9.,]+", value):
                    prose_lines.add(line_id)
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
