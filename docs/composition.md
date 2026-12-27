# Reading fabric composition

The parser accepts OCR lines in reading order. It works locally and uses the same rules with hand-transcribed text, so you can isolate parser mistakes from OCR errors.

```python
from carelabel_reader.parser import parse_composition
from carelabel_reader.types import Line

lines = [
    Line("SHELL 80% cotton 20% polyester", 0.95, (0, 0, 280, 24)),
    Line("LINING", 0.98, (0, 25, 80, 49)),
    Line("Polyester 100%", 0.95, (0, 50, 180, 74)),
]
fibers, warnings = parse_composition(lines)
assert [(f.section, f.fiber, f.percent) for f in fibers] == [
    ("shell", "cotton", 80.0),
    ("shell", "polyester", 20.0),
    ("lining", "polyester", 100.0),
]
assert not warnings
```

Each fiber carries one-based `line_ids` for its name and percentage. Use these IDs to inspect the original text, OCR score and box in `result.to_dict()["lines"]`. The original OCR text remains available in `result.raw_text`.

## What the parser assumes

- A section heading applies until the next recognized heading. Unheaded text uses `main`. Each section has its own 100% total.
- A percentage must include a percent sign. Decimal commas and decimal points are accepted. A fiber and percentage can appear in either order or wrap onto neighboring lines.
- Matching covers English, major European languages, Japanese, Chinese and Korean fiber and section names (for example, `spandex` maps to `elastane`, `algodón` and `綿` map to `cotton`, and `表地` maps to `shell`). `"Exclusive of trim"` and similar care prose do not switch sections or warn as ambiguous. Material qualifiers such as "organic" and `再生` stay in the original text.
- When complete blends repeat within a section and contain identical material and percentage pairs, the result keeps the first occurrence. The original lines preserve all repetitions.
- The parser cannot reliably separate columns or distinguish unrecognized section headings. A total of 100% alone cannot verify the OCR. Check the label when a field matters.

## Warning codes

| Code | What to check |
|---|---|
| `composition_not_found` | No readable material and percentage pair was extracted. The composition may be on the reverse side. |
| `composition_ambiguous:<section>` | Some names or percentages could not be paired. Check missing words and reading order. |
| `composition_invalid_percentage:<line_id>` | A percentage was malformed, signed, zero or above 100. Inspect that line. |
| `composition_total:<section>` | The retained values do not add up to 100%. They remain unchanged. |
| `composition_repeated_fiber:<section>` | A material occurs more than once in a section. Check whether the text describes different garment parts. |
