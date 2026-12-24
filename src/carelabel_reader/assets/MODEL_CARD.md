# Bundled care-symbol detector

- **Model:** RF-DETR Nano (Apache 2.0), fine-tuned at 640 × 640 and exported to ONNX (`symbols.onnx`, `symbols.json`). Weights are stored in float16 and cast to float32 at load, so inference runs in float32 (55 MB instead of 109 MB; made with `tools/shrink_model.py`). `symbols.onnx` SHA-256 `4ce6bc74427ad043dfaf82051b358c829c08da62670543dfb997c36e34460ab7`.
- **Run:** `clean2-roboflow-baseline-gpu`, trained on Google Colab on 2026-12-20. Archive SHA-256 `47f3678ae17e28bf499272fdbadf356f0f55f35564b0c62b71a9155516d7f02d`.
- **Training data:** [LaundryMate WashingSymbols](https://universe.roboflow.com/laundrymate/washingsymbols) by LaundryMate, CC BY 4.0, used through an unaugmented fork with reviewed label corrections and rotations (`training/label_fixes.json` in the source repository).
- **Classes (18):** wash 30/40/50/60/90 °C, hand wash, do not wash, bleach, do not bleach, tumble dry, do not tumble dry, drying method, iron low/medium/high, do not iron, dry clean, do not dry clean.

## Accuracy

On the dataset's held-out test split (213 images, 1,096 symbols, scored in Colab with the float32 weights): mAP@50 0.578, mAP@50–95 0.425; at the default 0.5 threshold, 753 correct, 103 wrong class, 240 missed and 176 extra detections. Rebuilt locally (219 images, 1,150 symbols), these float16 weights score the same as float32: mAP@50 0.577 for both, mAP@50–95 0.420 against 0.418, 779 against 780 correct. Weakest classes: bleach, do not wash, 40 °C and drying method.

On 42 openly licensed web photos checked by eye (23 with symbols, 19 without), the full reader gets 78 of 128 symbols right (61%), withholds 1 after a temperature conflict and makes 18 wrong or false detections. Five of those are wrong wash temperatures, three of them 40 °C read as 30 °C and one 30 °C read as 40 °C, and most errors give no warning. Older Japanese and Korean symbols, dots in place of numbers and tumble-dry symbols are weak spots.

## Limits

This is an early model. It misses symbols and sometimes confuses similar ones, especially temperatures and dot counts. A missing symbol is never permission. Check the printed label when a result matters, and heed the `care_missing`, `care_conflict` and `wash_temperature_conflict` warnings.
