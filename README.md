# carelabel-reader

[![PyPI](https://img.shields.io/pypi/v/carelabel-reader)](https://pypi.org/project/carelabel-reader/)
[![Python versions](https://img.shields.io/pypi/pyversions/carelabel-reader)](https://pypi.org/project/carelabel-reader/)
[![Tests](https://github.com/mricardo888/laundrylabels/actions/workflows/tests.yml/badge.svg)](https://github.com/mricardo888/laundrylabels/actions/workflows/tests.yml)
[![License](https://img.shields.io/pypi/l/carelabel-reader)](LICENSE)

Read a close-up photo of one garment care label in Python. It returns the care symbols, the printed text, the fabric percentages and warnings about anything doubtful. Everything runs locally on the CPU, with no network access and no API key.

> **Do not rely on it alone to decide how to wash something.** On 42 web photos the reader got 93 of 128 symbols right (73%) and made 10 wrong or false detections, 3 of them wrong wash temperatures. Most errors give no warning. A missing symbol is never permission, so check the printed label.

## Install

```sh
pip install carelabel-reader
```

It works on Python 3.10 to 3.14. Python 3.15 is not supported yet, because `onnxruntime`, which runs the models, has no release for it. The symbol model (about 55 MB) is included.

## Use

```python
from carelabel_reader import Reader

reader = Reader()                         # reuse it, including across threads
result = reader.read("photo.jpg")         # path, bytes or a Pillow image
print(result.care)         # {'washing': ['wash_30'], 'bleaching': ['bleach'], 'drying': ['tumble_dry'], ...}
print(result.composition)  # fibers with section, percentage and supporting line numbers
print(result.warnings)     # read these before trusting the result
print(result.to_dict())    # JSON-ready: symbols with boxes, care, lines, raw_text, composition, warnings
```

One `Reader` is safe to share across threads; each ONNX session uses up to 2 CPU threads. `Reader(ocr_only=True)` reads only the text and fabric composition. `Reader(threshold=0.6)` keeps only symbols scored 0.6 or higher (the default is 0.5).

From the command line, which prints JSON:

```sh
carelabel photo.jpg
carelabel --ocr-only photo.jpg
carelabel a.jpg b.jpg                     # one JSON object per line, with "path"
carelabel --jsonl labels/*.jpg            # always JSON Lines, even for one file
```

In JSON Lines mode, an unreadable photo produces `{"path": ..., "error": ...}` and exits with status 1 after reading the rest.

Coordinates refer to the upright image after EXIF rotation. Sideways (90°/270°) and upside-down (180°) photos with readable text are automatically turned upright before reading symbols and text, with returned boxes mapped back to the input frame. `care` groups the detected symbols into the five ISO 3758 categories. An empty category means nothing was detected there, which is never permission.

## Symbols it knows

| Category | Symbols |
|---|---|
| Washing | 30, 40, 50, 60 and 90/95 °C, hand wash, do not wash |
| Bleaching | bleach, do not bleach |
| Drying | tumble dry, do not tumble dry, other drying method |
| Ironing | low, medium and high heat, do not iron |
| Professional care | dry clean, do not dry clean |

It does not read the bars under a symbol, the tumble dryer heat dots or the dry-cleaning letters. Dots in place of numbers, blurry or tilted symbols and older Japanese and Korean symbols are weak spots. Fabric names match English, major European languages, Japanese, Chinese and Korean (the bundled OCR model reads Latin, Chinese and Japanese scripts).

## Warnings

| Warning | Meaning |
|---|---|
| `care_missing:<categories>` | Symbols were found, but none for these categories. The label may not print them, or the model missed them. |
| `care_conflict:<category>` | Both a prohibition and a permission were detected in one category, such as bleach and do not bleach. |
| `wash_temperature_conflict:<detected>:<printed>` | The tub's printed number, read from the text lines or by looking inside the tub, contradicts the detected temperature. The symbol becomes `wash_unknown`; the reader never picks one. |
| `ambiguous_symbol`, `conflicting_symbols` | A box scored above the threshold for two classes, or overlapping boxes disagree. Those boxes are dropped. |
| `full_image_box_ignored` | A low-confidence box covering the whole image was dropped. Real symbols rarely fill the frame. |
| `no_symbols_detected`, `no_text_detected`, `low_text_confidence` | Nothing found, or OCR confidence below 0.8. |
| `composition_*` | See [composition rules](https://github.com/mricardo888/laundrylabels/blob/main/docs/composition.md). |

## More

- [Model card](https://github.com/mricardo888/laundrylabels/blob/main/src/carelabel_reader/assets/MODEL_CARD.md) and [measured results](https://github.com/mricardo888/laundrylabels/blob/main/docs/baseline.md)
- [Fabric composition rules](https://github.com/mricardo888/laundrylabels/blob/main/docs/composition.md) and [text recognition](https://github.com/mricardo888/laundrylabels/blob/main/docs/ocr.md)
- [Development, training and packaging](https://github.com/mricardo888/laundrylabels/blob/main/docs/development.md)

## License

The code is under the MIT license. The bundled model is fine-tuned from [RF-DETR Nano](https://github.com/roboflow/rf-detr) (Apache 2.0) on [LaundryMate WashingSymbols](https://universe.roboflow.com/laundrymate/washingsymbols) (CC BY 4.0). See [third-party notices](https://github.com/mricardo888/laundrylabels/blob/main/THIRD_PARTY_NOTICES.md).
