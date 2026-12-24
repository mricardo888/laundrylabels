# Train the care-symbol detector

The detector learns one class per complete symbol box. OCR and fiber parsing do not need this training. Use the Colab notebook for setup or run the same commands from the repository root. The GPU run downloads pretrained RF-DETR Nano weights. The exported reader runs locally.

## Before starting

**Training runs only on Google Colab.** `training/train.py` stops outside a Colab runtime. Locally, use only `--check-only`.

Use a single GPU Colab runtime, preferably A100. Install `training/requirements.txt` in that environment and keep Colab’s matched PyTorch and torchvision. The training environment is separate from the reader’s installation. Work from a local copy of the prepared dataset in the VM, with a run directory on mounted persistent storage.

```sh
python -m pip install -r training/requirements.txt
python training/train.py --data /content/data --check-only
```

The input directory contains `train/` and `valid/`, each with images and `_annotations.coco.json`. The same category list must use IDs 1 through K. Every class needs examples in training. A missing validation class gets a warning. The check reads images, checks dimensions and boxes, rejects identical images across splits and prints a dataset fingerprint. Keep related photos of the same garment together during splitting. The trainer never evaluates the test directory. Reserve independent test garments for final reporting.

## The automatic plan

The notebook runs `training/pipeline.py`, which does all of this in one go and saves everything in `My Drive/CareLabel/<PLAN_NAME>`:

1. **Setup check.** One epoch on 64 drawn labels, then an export, so a broken setup fails within minutes.
2. **Run A.** RF-DETR Nano with augmentation (`AUGMENT` in `train.py`, plus random crops). No flips.
3. **Run B.** The same, plus up to 360 drawn labels from `generate_targeted` in `synthetic.py`. They join the training split only, so A and B share the same validation photos.
4. **Run C.** The better recipe on RF-DETR Small, only if B gains less than 0.01 validation mAP@50-95 over A. If it fails, the plan continues with A and B.
5. **Comparison.** Validation chooses the winner. The winner is stored in float16, then scored against the current model on the test split and, if `web-photos.zip` is present, on the web photos.

`summary.json` says whether to replace the current model. All of these must hold: higher test mAP@50, fewer missed test symbols, at least 10% of all web photo symbols more correct than now, no more wrong or false web detections than now, and fewer wrong temperatures. With at least 20 test photos of [your own](own-photos.md), those decide instead, and the web photos only must not get worse. If the web photos or the current model are missing, their checks are skipped.

Each run lasts at most 60 epochs and stops after 12 without improvement. No new run starts once the plan has used `MAX_GPU_HOURS`. Running the notebook again with the same settings skips finished runs and resumes an interrupted one from its last saved epoch. An attempt stopped before its first saved epoch is kept as `stopped-run-…` and started again. Use a new `PLAN_NAME` to change settings.

## Data

`--own` adds a COCO ZIP of [your own photos](own-photos.md) to `prepare.py`, `evaluate.py` and `pipeline.py`. Every run then trains on them, except for the tags reserved for testing.

The notebook's default source is version 1 of `ric-development/washingsymbols-7l6gp`, a fork of LaundryMate WashingSymbols made with Auto-Orient only: no resize, no contrast change and no augmentation. Every published LaundryMate version bakes in flips, rotations, a 416-pixel stretch and contrast equalization. See [baseline results](baseline.md).

`prepare.py` applies [`label_fixes.json`](../training/label_fixes.json): 86 reviewed corrections that drop junk boxes and relabel 30 °C tubs labeled 40C. A fix matches by image name, class and box position. `report.json` lists any fix that found no box, which means the export differs from the review. `--no-fixes` imports the raw labels. Images larger than 1,280 pixels on the long side are shrunk on import (`--max-side`), with boxes scaled to match. Images are turned upright by their EXIF tag when that matches the annotated size. An image whose pixels match neither frame, or whose boxes fall outside it, is skipped and listed under `skipped_images` in `report.json` instead of stopping the import. The trainer resizes to 640 anyway.

**Inspect the labels visually before spending compute.** Check prohibitions, dots, bars and numbers. A class representing temperature alone cannot also predict the wash cycle. Synthetic data can verify the pipeline but cannot establish accuracy on real garments.

## Training and recovery

The notebook does this for you. By hand, one run looks like this; add `--augment` and `--model small` as needed.

```sh
python training/train.py --data /content/data \
  --output /content/drive/MyDrive/carelabel/run01 \
  --size 640 --epochs 40 --batch 16 --accum 1 --workers 2 --resume auto
```

The notebook defaults to batch 16 on A100, 8 on L4 and 4 on T4. Gradient accumulation keeps the nominal effective batch size at 16. Auto mode preserves the recorded batch when resuming. These are [starting settings](https://rfdetr.roboflow.com/latest/learn/train/training-parameters/). Automatic mixed precision and early stopping (`--patience`, default eight epochs) are enabled. Without `--augment`, photos are used unchanged. Flips and multi-scale training stay off in both cases. If memory runs out, halve the batch and double accumulation in a new run. Try `--workers 0` for data-loading errors. Review per-class validation metrics and inspect errors before changing resolution.

### GPU, not TPU

Checked on 2026-12-20: Colab's TPU runtime (v5e-1) runs Python 3.13 with Google's TorchTPU backend (`torch_tpu` 0.2.0, torch 2.14) and no PyTorch/XLA. RF-DETR 1.13.2 trains on TPUs only through PyTorch/XLA 2.9, whose `libtpu` 0.0.21 dependency has no Python 3.13 wheel, so it cannot be installed there, and RF-DETR has no TorchTPU support. The notebook stops early on a TPU runtime. Revisit when RF-DETR supports TorchTPU or PyTorch/XLA ships Python 3.13 support.

Each run writes `timing-<time>.json` with the elapsed time at every saved epoch, and the notebook reports the total training hours. Multiply hours by the rate in Colab's Runtime > View resources.

- `run.json` records the ordered class names, dataset fingerprint and essential settings. Keep the entire run directory.
- `last.ckpt` contains training state for resuming. Rerun the same command after an interruption with the same prepared data. The first epoch must have completed. If it failed earlier, choose a fresh output directory.
- `finished.json` marks a completed training run, so the plan goes straight to export.
- Every 30th epoch also saves a full checkpoint. For a damaged latest checkpoint, replace `auto` with the basename of a trusted `.ckpt` in that run. Changing data, resolution or training settings requires a separate run.
- `checkpoint_best_total.pth` holds the validation-selected weights at the end of training. Proceed directly to export when this file is ready. Keep checkpoints private and load only your own.

## Compare runs on the test split

Validation splits differ between runs, so compare models on the test split instead. The notebook compares the current model with every run of the plan and saves `comparison.json`. By hand:

```sh
python training/evaluate.py --archive source.zip --split test \
  --model run2=/path/to/run2/carelabel-model.zip --model run3=/path/to/run3/carelabel-model.zip
```

It reads images exactly as training does (upright, with label fixes), reports mAP and the correct, wrong-class, missed and extra counts at the 0.5 threshold, and per-class AP. Models trained on older LaundryMate versions saw some of today's test images, so their scores are optimistic.

## Export after training

Choose several representative **validation** photos, including small symbols and low contrast. Substitute the real filenames below.

```sh
python training/export.py --run /content/drive/MyDrive/carelabel/run01 \
  --output /content/drive/MyDrive/carelabel/export01 \
  --image /content/data/valid/example1.jpg /content/data/valid/example2.jpg
```

The exporter checks the class order and resolution against the checkpoint. It verifies a self-contained ONNX file on CPU and matches RF-DETR queries between runtimes. Every detection above 50% must have a partner in the other runtime whose coordinates and scores differ by at most 0.005. Above 5%, near-tied proposals can fall either way, so up to 10% (at least 3) may lack a partner on each photo; the export log lists them. This check measures numerical parity, not prediction quality. Investigate any mismatch before releasing a model.

Keep `symbols.onnx` and `symbols.json` together. The input is RGB with bilinear stretching, channel-first layout and ImageNet normalization. The graph outputs normalized center-format boxes and class logits. RF-DETR remaps categories to zero-based class indices in increasing COCO ID order. The last logit is background. Tune the default 0.5 score threshold on validation photos using `--threshold`, then evaluate the finished reader on unseen garments.

See the upstream [RF-DETR training settings](https://rfdetr.roboflow.com/latest/learn/train/training-parameters/) and [ONNX export instructions](https://rfdetr.roboflow.com/latest/exports/basics/).
