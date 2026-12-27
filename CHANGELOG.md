# Changelog

## Unreleased

- Photos with transparency, such as cut-out PNG or WebP labels, are placed on white before reading. Before, their transparent areas turned black and hid dark print.
- The `carelabel` command reports an image too large to open safely as an error instead of a traceback.
- JSON files are read as UTF-8 on every system.

## 0.1.0a1 (2026-12-24)

First version prepared for PyPI.

- Text recognition now uses `rapidocr` 3.10 (PP-OCRv6) instead of `rapidocr-onnxruntime` 1.4.4 (PP-OCRv4). On the 42 web test photos it reads more fabric lines and withholds two more wrong wash temperatures.
- Python 3.13 and 3.14 are supported, and newer `onnxruntime` 1.x releases are accepted.
- Building without the bundled model, or with a model that does not match its model card, now fails.
- Added `carelabel --version`, `carelabel_reader.__version__`, type information and license notices.
- The `carelabel` command no longer fails when the terminal cannot show a character it read.
