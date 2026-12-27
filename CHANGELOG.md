# Changelog

## 0.1.0 (2026-12-27)

- Photos with transparency, such as cut-out PNG or WebP labels, are placed on white before reading and packing (`tools/pack_photos.py`). Before, their transparent areas turned black and hid dark print.
- Printed `95` °C tubs now agree with `wash_90` instead of being withheld as a temperature conflict, and the `wash_90` meaning notes 90 or 95 °C.
- The `carelabel` command now accepts multiple image paths and `--jsonl` (one JSON object per line, loading models once), and reports images too large to open safely as an error instead of a traceback.
- Verified and documented that one `Reader` can be shared safely across threads; fixed static type annotations (`mypy`) across the package.
- JSON files are read as UTF-8 on every system.
- Sideways (90°/270°) and upside-down (180°) label photos are automatically turned upright before reading symbols and text, with boxes mapped back to the input image.
- Fabric composition parsing now recognizes Japanese, Chinese and Korean fiber and section names (the bundled OCR reads Latin, Chinese and Japanese scripts), ignores `"exclusive of trim/decoration"` headings, and no longer warns `composition_ambiguous` when care-instruction prose mentions a fiber word without a percentage.
- Wash-tub temperature checking normalizes Unicode `℃`, `℉` and fullwidth digits (so `70℉` is ignored as Fahrenheit and `４０℃` is checked as `40 °C`).

## 0.1.0a1 (2026-12-24)

First version prepared for PyPI.

- Text recognition now uses `rapidocr` 3.10 (PP-OCRv6) instead of `rapidocr-onnxruntime` 1.4.4 (PP-OCRv4). On the 42 web test photos it reads more fabric lines and withholds two more wrong wash temperatures.
- Python 3.13 and 3.14 are supported, and newer `onnxruntime` 1.x releases are accepted.
- Building without the bundled model, or with a model that does not match its model card, now fails.
- Added `carelabel --version`, `carelabel_reader.__version__`, type information and license notices.
- The `carelabel` command no longer fails when the terminal cannot show a character it read.
