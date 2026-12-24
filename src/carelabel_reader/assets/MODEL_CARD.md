# Bundled care-symbol detector

- **Model:** RF-DETR Nano (Apache 2.0), fine-tuned at 640 × 640 and exported to ONNX (`symbols.onnx`, `symbols.json`). Weights are stored in float16 and cast to float32 at load, so inference runs in float32 (55 MB instead of 109 MB; made with `tools/shrink_model.py`). `symbols.onnx` SHA-256 `897c19e824b4f3d656de614ad2babbf3e37eeeaabf1f103408130c7f2d84e29a`.
- **Run:** `retrain-1` run B, trained on Google Colab on 2026-12-24 with augmentation and 360 drawn labels. Archive SHA-256 `53d2ae42dc124ef150af163a6b458274eefedc9209de0a4d742cb5907defc948`.
- **Training data:** [LaundryMate WashingSymbols](https://universe.roboflow.com/laundrymate/washingsymbols) by LaundryMate, CC BY 4.0, used through an unaugmented fork with reviewed label corrections and rotations (`training/label_fixes.json` in the source repository).
- **Classes (18):** wash 30/40/50/60/90 °C, hand wash, do not wash, bleach, do not bleach, tumble dry, do not tumble dry, drying method, iron low/medium/high, do not iron, dry clean, do not dry clean.

## Accuracy

On the dataset's held-out test split (213 images, 1,096 symbols, scored in Colab with these float16 weights): mAP@50 0.727, mAP@50–95 0.521; at the default 0.5 threshold, 872 correct (80%), 56 wrong class, 168 missed and 166 extra detections. Weakest classes: do not wash, 40 °C and drying method.

On 42 openly licensed web photos checked by eye (23 with symbols, 19 without), the full reader gets 93 of 128 symbols right (73%), withholds 3 after a temperature conflict and makes 12 wrong or false detections. Five of those are wrong wash temperatures: three times 40 °C read as 30 °C, once 30 °C read as 40 °C, and once a size label read as a 30 °C tub. Most errors give no warning. Dots in place of numbers, blurry or sideways symbols and older Japanese and Korean symbols are weak spots.

## Limits

This is an early model. It misses symbols and sometimes confuses similar ones, especially temperatures and dot counts. A missing symbol is never permission. Check the printed label when a result matters, and heed the `care_missing`, `care_conflict` and `wash_temperature_conflict` warnings.
