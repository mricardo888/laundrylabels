# Offline OCR

The text pipeline is usable before training the care symbol detector. It reads an upright photo of one tag, then extracts English fabric percentages and the garment sections they belong to.

```python
from PIL import Image, ImageOps
from carelabel_reader.ocr import OCR
from carelabel_reader.parser import parse_composition

engine = OCR()
with Image.open("garment.jpg") as image:
    lines = engine.read(ImageOps.exif_transpose(image).convert("RGB"))

fibers, warnings = parse_composition(lines)
for number, line in enumerate(lines, 1):
    print(number, line.text, round(line.score, 2), line.box_xyxy)
print(fibers, warnings)
```

## Installation and model provenance

The [rapidocr 3.10 wheel](https://pypi.org/project/rapidocr/) includes all three ONNX assets. Pip installs that wheel as a dependency. No OCR training, model cache, API key, or hosted inference service is required. The reader resolves the following files from the installed package's `models/` directory and passes their paths explicitly, so RapidOCR never downloads one. Other minor versions of rapidocr bundle different models, so the dependency is limited to 3.10.

| Model | Task |
|---|---|
| `PP-OCRv6_det_small.onnx` | Locate printed text |
| `ch_ppocr_mobile_v2.0_cls_mobile.onnx` | Classify upright and upside-down line crops |
| `PP-OCRv6_rec_small.onnx` | Read text with an embedded character dictionary |

[RapidOCR](https://github.com/RapidAI/RapidOCR) provides the CPU pipeline and ONNX conversions of [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) models. Both upstream projects list Apache-2.0. This project relies on the published dependency for the OCR assets. Preserve upstream licenses and applicable notices when repackaging dependencies for offline distribution.

## Behavior and checks

- Reuse one engine for multiple images. Keep the original resolution for OCR input. The text detector caps its longest side at 1,600 pixels before rounding its dimensions to model-compatible multiples.
- Output uses top-to-bottom ordering, with overlapping fragments ordered left to right. Coordinates refer to the supplied image. `Reader.read` automatically detects and corrects 90°/180°/270° rotated labels when readable text is present (mapping output boxes back to the input frame), whereas calling `OCR.read` directly reads the supplied orientation. The bundled recognition model covers Latin, Chinese and Japanese scripts (not Korean Hangul or Cyrillic).
- Scores are recognition estimates. Cross-check percentages against the printed image, particularly on folded or faded tags. For blank or extremely narrow inputs, expect an empty list.
- Run `python -m pytest tests/test_ocr.py` to check local model loading, synthetic text recognition with Python network calls blocked, blank-image behavior, missing assets and box ordering. A rendered text fixture exercises the software, without measuring accuracy on real garments.
