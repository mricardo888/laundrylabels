# Third-party notices

The code of carelabel-reader is under the MIT license (`LICENSE`). The bundled symbol detector (`carelabel_reader/assets/symbols.onnx`) builds on the work below.

## RF-DETR Nano (Apache License 2.0)

Copyright 2025 Roboflow, Inc. <https://github.com/roboflow/rf-detr>

The weights are a modified version of RF-DETR Nano: fine-tuned on care label photos and drawn labels, exported to ONNX and stored in float16. The license text is in `licenses/RF-DETR-Apache-2.0.txt`.

## LaundryMate WashingSymbols (CC BY 4.0)

Training data by LaundryMate: <https://universe.roboflow.com/laundrymate/washingsymbols>. License: <https://creativecommons.org/licenses/by/4.0/>

Changes: some labels were corrected or removed, sideways images were rotated and duplicates were merged. No photo from the dataset is included in this package.

## Installed separately

RapidOCR and its PaddleOCR text models (Apache License 2.0) are installed by pip as the `rapidocr` package, with their own license files.
