# First baseline: `first-roboflow-baseline`

Trained on Google Colab (A100) on 2026-12-20. RF-DETR Nano, 640 px, batch 16, LaundryMate WashingSymbols v6. Training stopped early after 24 logged epochs. Figures below are validation results at epoch 16, the best by mAP@50–95. They are not results on independent garments.

| Metric | Value |
|---|---|
| mAP@50 | 0.566 |
| mAP@50–95 | 0.408 |
| F1 | 0.600 |

The plan's beta targets are 95% precision and 90% recall. This model is far from them.

| Class | AP@50–95 | Training boxes | Validation boxes |
|---|---|---|---|
| wash_90 | 0.052 | 67 | 3 |
| **wash_40** | **0.063** | **346** | **84** |
| dry_method | 0.217 | 133 | 20 |
| hand_wash | 0.261 | 149 | 42 |
| do_not_iron | 0.290 | 133 | 27 |
| iron_medium | 0.311 | 347 | 69 |
| iron_high | 0.373 | 129 | 34 |
| bleach | 0.409 | 159 | 39 |
| wash_30 | 0.458 | 825 | 201 |
| wash_50 | 0.502 | 153 | 61 |
| do_not_dry_clean | 0.504 | 709 | 157 |
| iron_low | 0.522 | 784 | 203 |
| tumble_dry | 0.522 | 387 | 101 |
| wash_60 | 0.525 | 133 | 33 |
| do_not_wash | 0.545 | 153 | 57 |
| do_not_bleach | 0.565 | 1245 | 311 |
| do_not_tumble_dry | 0.575 | 801 | 210 |
| dry_clean | 0.590 | 455 | 135 |

## What to look at

- `wash_40` scores far below `wash_50` and `wash_60` despite having more than twice their training boxes, and it got worse as training went on (0.11 at epoch 4, 0.06 at epoch 16). Too little data does not explain that. Check its source labels before training again.
- `wash_90` has three validation boxes, so its score says little.
- On `examples/synthetic-tag.jpg` the model finds one of five symbols and reads 30 °C as 40 °C. On the 64 synthetic smoke images it gets 13 of 305 boxes right at the 0.5 threshold. Synthetic art differs from the training photos, so this shows weak generalization, not real-photo accuracy.
- The reader does not warn when symbols are missed. A short symbol list is not evidence that a label has no other instructions.

Model archive SHA-256: `8f183f6c32fc02b2adc6386041ce073106333fa913eb15f9e9fafb0fd519d0f5`

## Label review (2026-12-20)

Checked by eye on Roboflow Universe, read-only. Universe shows the project as it is now, which has changed since v6, so counts differ from the v6 import.

**All 695 `40C` boxes** (517 images) were cropped and reviewed:

| Finding | Boxes |
|---|---|
| A different temperature: 30 °C (6) or 95 °C (4) | 10 |
| Not a wash symbol: whole tags, symbol charts, text strips, blank or black patches, other care symbols | about 50 |
| Doubtful: washing-machine pictograms with "40" and unreadable crops | about 12 |

About 1 in 10 boxes is wrong. The class also mixes two drawings: tubs printed "40" and tubs marked with two dots (the dot form is common). Bars under the tub are ignored, as our classes intend.

**This noise is not specific to 40 °C.** About 7% of a 136-box `30C` sample and 10% of a 135-box `60C` sample have the same kinds of error, and those classes scored far higher. Noise lowers every class but does not explain the gap.

**Every published version is preprocessed and augmented.** v6, the version we trained on, was:

- resized by stretching to 416 × 416 and contrast-equalized ("adaptive equalization")
- augmented 3× per training image with horizontal flips, 90° rotations, ±15° rotation, and brightness, exposure, saturation and blur changes

v7 to v9 use the same settings (v9 at 640 × 640). Consequences:

- Training saw mirrored and sideways numbers under the same label, although `train.py` turns flips off. A mirrored "40" is still labeled 40 °C.
- The reader feeds raw photos. Training images were equalized and stretched, so real use differs from training.
- Our validation split was cut from the augmented training images, so 0.57 mAP@50 was measured partly on flipped and rotated copies.

The cause of the low `40C` score is still unproven. Augmentation and noise affect all classes, so neither explains why 40 °C in particular is worse.

## Changes for the next Colab run (done 2026-12-20)

1. **Unaugmented data.** Forked to `ric-development/washingsymbols-7l6gp` and generated version 1 with Auto-Orient only (2,221 images: 1,780 train, 222 valid, 219 test). `training/fetch.py` downloads it by default.
2. **Label fixes.** Instead of editing boxes one by one in Roboflow, the review is kept as [`training/label_fixes.json`](../training/label_fixes.json) and applied on every import: 80 boxes dropped, 6 relabeled from 40C to 30C. It covers every 40C box plus a rule sweep of all boxes (whole images, edge strips, very narrow boxes). Other classes were not reviewed one by one, so expect some noise to remain.
3. **Timing.** Every run records minutes per epoch, shown in notebook step 7. A TPU option was tried and dropped: it cannot run on Colab's current TPU image. See [training](training.md#gpu-not-tpu).

## Second baseline: `clean-roboflow-baseline-gpu` (2026-12-20)

A100, 32 epochs before early stopping (best at epoch 24), 19.4 minutes, about 4 compute units. Data: clean fork v1 with the label fixes, 1,350 training and 301 validation images. Model archive SHA-256: `1e52f0c671748fbfee38415cc4adca7e91284fe6b11887dd94dbcab8ca28ff7f`.

| Metric | First baseline | Second baseline |
|---|---|---|
| mAP@50 | 0.566 | 0.549 |
| mAP@50–95 | 0.408 | 0.387 |
| F1 | 0.600 | 0.553 |
| `wash_40` AP | 0.063 | **0.316** |

The two validation sets differ, so the overall numbers are not directly comparable. The first one held flipped and rotated copies of training photos, which flatter the score. The new one has only real, unaugmented images. `wash_40` is no longer an outlier.

| Class | AP@50–95 | Class | AP@50–95 |
|---|---|---|---|
| hand_wash | 0.162 | wash_50 | 0.392 |
| dry_method | 0.167 | dry_clean | 0.406 |
| iron_medium | 0.262 | wash_30 | 0.409 |
| do_not_iron | 0.284 | do_not_dry_clean | 0.424 |
| wash_40 | 0.316 | wash_60 | 0.430 |
| iron_low | 0.325 | bleach | 0.441 |
| wash_90 | 0.342 | iron_high | 0.507 |
| tumble_dry | 0.378 | do_not_wash | 0.526 |
| | | do_not_bleach | 0.587 |
| | | do_not_tumble_dry | 0.605 |

**This run left out 269 images**, about 14% of the data:

- 202 screenshots that Roboflow stores sideways with no EXIF tag. The direction differs per image. 194 now have a reviewed rotation in `label_fixes.json`; 34 multi-box photos and charts (some in the test split) stay out.
- 67 photos uploaded twice and labeled separately. Their boxes differ by a few pixels, or one copy misses a symbol. The importer now merges the copies and leaves a photo out only when overlapping boxes have different classes.

The 21 label fixes "not found in this export" belong to these skipped images. A third run with the updated importer should train on roughly 250 more images.

### Local check of the second model

Installed in `model/` (the first model is kept in `model-v1/`). Both run on the same local images at the default 0.5 threshold:

| | First model | Second model |
|---|---|---|
| `examples/synthetic-tag.jpg` (5 symbols) | 1 found, 30 °C read as 40 °C | 3 correct: `wash_30`, `iron_low`, `dry_clean`; bleach and tumble dry missed |
| 64 synthetic smoke images (305 symbols) | 13 correct, 10 wrong class | 139 correct, 31 wrong class |

The synthetic images are computer-drawn, unlike the training photos, so they test generalization rather than real-photo accuracy. A missed symbol still produces no warning.

## Third baseline: `clean2-roboflow-baseline-gpu` (2026-12-20)

A100 40 GB, 25 epochs before early stopping (best at epoch 20), 15.5 minutes, about 2.5 compute units at 9.6 an hour. The importer turned 174 sideways screenshots upright and merged duplicate uploads, so 33 images were skipped instead of 269: 1,440 training and 447 validation images. Model archive SHA-256: `47f3678ae17e28bf499272fdbadf356f0f55f35564b0c62b71a9155516d7f02d`. Installed in `model/`; the second model is kept in `model-v2/`, the first in `model-v1/`.

### All three models on the same test split

Each run drew a different validation split, so validation scores cannot rank the runs. The dataset's test split (213 usable images, 1,096 boxes) was never used to train or select the second and third models. Scores from `training/evaluate.py`, with label fixes and rotations applied as in training:

| | mAP@50 | mAP@50–95 | Correct at 0.5 | Wrong class | Missed | Extra |
|---|---|---|---|---|---|---|
| First (LaundryMate v6, augmented) | 0.617* | 0.461* | 826 | 73 | 197 | 145 |
| Second (clean, 269 images skipped) | 0.558 | 0.405 | 714 | 101 | 281 | 175 |
| **Third (clean, 33 skipped)** | **0.578** | **0.425** | 753 | 103 | 240 | 176 |

\*The first model's score is inflated. All 917 images that existed when v6 was made went into v6, which had only 89 test images, yet 158 of today's test images predate v6. So at least 69 of these test images were in its training data. It also scores 0.000 on `wash_60`.

AP@50–95 per class (first, second, third): bleach 0.536 / 0.314 / 0.206 · do_not_bleach 0.616 / 0.544 / 0.573 · do_not_dry_clean 0.616 / 0.446 / 0.442 · do_not_iron 0.404 / 0.244 / 0.292 · do_not_tumble_dry 0.577 / 0.477 / 0.489 · do_not_wash 0.256 / 0.242 / 0.232 · dry_clean 0.657 / 0.530 / 0.601 · dry_method 0.551 / 0.266 / 0.289 · hand_wash 0.343 / 0.231 / 0.307 · iron_high 0.415 / 0.454 / 0.399 · iron_low 0.545 / 0.369 / 0.415 · iron_medium 0.515 / 0.485 / 0.521 · tumble_dry 0.610 / 0.506 / 0.447 · wash_30 0.588 / 0.387 / 0.422 · wash_40 0.207 / 0.217 / 0.247 · wash_50 0.552 / 0.543 / 0.552 · wash_60 0.000 / 0.402 / 0.434 · wash_90 0.303 / 0.634 / 0.787

Weakest classes for the current model: bleach (0.21), do_not_wash (0.23), wash_40 (0.25) and dry_method (0.29). Bleach fell from 0.31 to 0.21 between the second and third runs and is worth checking first.

Locally, the third model gets 165 of the 305 synthetic smoke symbols right at 0.5 (second: 139, first: 13). On `examples/synthetic-tag.jpg` it finds tumble dry and dry clean but misses the 30 °C tub and iron that the second model found, so a single image is not a reliable comparison.

Notebook step 10 now repeats this comparison for every saved model after each run.

### Web photos (2026-12-20)

14 openly licensed photos found through Openverse and Wikimedia Commons (stored locally in `data/realworld/` with `sources.json`; not redistributed), checked by eye against the third model:

- 7 photos without care symbols (quilt instructions, a coat, jeans, plant tags, a teddy bear, brand labels): no detections.
- 6 photos with 27 readable symbols: 20 correct, 1 wrong (two-dot iron read as low), 1 withheld by the temperature check (40 °C detected as 30 °C, printed 40), 5 missed. Three labels were read perfectly (5/5, 5/5, 3/3); one label in an uncommon drawing style got 1 of 4.
- 3 false detections: a knitting-needle icon as do not bleach, a "Textilien" logo as dry clean, and printed text as hand wash.

The project's own text-only sample (`examples/composition.png`) produced a whole-image hand-wash box at 0.52, learned from whole-photo boxes left in the training data. The detector now drops boxes covering at least 90% of the image unless they score 0.7 or more (`full_image_box_ignored`).

### Web photos, second batch (2026-12-21)

28 more openly licensed photos (`rw15`–`rw42` in `data/realworld/`), scored with the bundled float16 model at 0.5 and checked by eye. Expected symbols per photo are in `batch2-expected-and-results.json`.

| | First batch | Second batch | Both |
|---|---|---|---|
| Photos (with symbols) | 14 (6) | 28 (17) | 42 |
| Readable symbols | 29 | 99 | 128 |
| Correct | 20 | 48 | 68 (53%) |
| Wrong class | 1 | 8 | 9 |
| Withheld by the temperature check | 1 | 0 | 1 |
| Missed | 7 | 43 | 50 |
| False detections | 3 | 5 | 8 |

- The second batch is harder: two labels repeat the symbols for several countries (30 of the 99 symbols; 12 correct), and two are Japanese.
- Silent temperature errors: 40 °C read as 30 °C twice (`rw24`, `rw33`) and 30 °C read as 40 °C once (`rw37`). One-dot irons were read as medium twice (`rw37`, `rw39`).
- Not found, or given another class: do not bleach 10 of 21, 40 °C 6 of 7, medium iron 6 of 7, tumble dry 6 of 6, dry clean 6 of 13.
- Three of the five false detections are hand wash on lettering or creases (0.51 to 0.57).
- Results change with small edits to the photo. Cropping closer took `rw31` from 3 correct symbols to 0 and `rw32` from 4 to 1. Training uses no augmentation (`aug_config` is empty), the likely cause.

The first batch now counts 29 symbols instead of 27: a closer look found a one-dot iron (`rw07`) and a dry-flat square (`rw13`) that the model had missed.

These photos are a test set. Keep them out of training. The expected symbols for all 42 are in `web-photos.json`, and `data/web-photos.zip` packs them for the notebook.

### Photo resizing in the reader (fixed 2026-12-21)

The reader used to shrink photos to 640 pixels with OpenCV linear interpolation, which skips pixels in large photos. It now averages them with Pillow, exactly as `training/evaluate.py` does. All 42 web photos through the full reader, same model:

| | Before | After |
|---|---|---|
| Correct | 68 of 128 (53%) | 78 of 128 (61%) |
| Wrong or false | 17 | 18 |
| of which wrong temperatures | 4 | 5 |
| Withheld by the temperature check | 1 | 1 |

Seven of the ten extra symbols are on one label (`rw36`). The web photo tables above were measured before this change. Test split scores are unaffected, because `evaluate.py` already resized this way.

### Float16 weights (2026-12-20)

`tools/shrink_model.py` stores each large weight in float16 and casts it back to float32, so all arithmetic stays float32. The model drops from 109.3 MB to 54.9 MB. ONNX Runtime folds the casts away at load time, so speed is unchanged (about 0.51 s per image with two threads on this Mac).

Test split rebuilt locally from the public dataset (219 images, 1,150 boxes after label fixes):

| | mAP@50 | mAP@50–95 | Correct | Wrong class | Missed | Extra |
|---|---|---|---|---|---|---|
| Third model, float32 | 0.577 | 0.418 | 780 | 108 | 262 | 181 |
| Third model, float16 weights | 0.577 | 0.420 | 779 | 108 | 263 | 181 |
| Second model (reference) | 0.564 | 0.409 | 746 | 102 | 302 | 182 |

Per-class AP differs by at most 0.004 except `wash_90` (0.793 against 0.819, 3 test boxes are enough to move it). On 80 local images, 78 gave identical detections; one detection at 0.501 fell just below the 0.5 threshold, and one box shifted slightly. The local rebuild agrees with the Colab run (third model 0.577 against 0.578; second 0.564 against 0.558).

## Fourth model: `retrain-1` (2026-12-24) — current model

One automatic notebook run on an A100 40 GB, 1.2 training hours in total. Both runs use RF-DETR Nano with augmentation and the same 447 validation images.

| | Data | Epochs (best) | Time | Validation mAP@50–95 |
|---|---|---|---|---|
| Run A | 1,440 real images | 53 (42) | 33 min | 0.381 |
| **Run B (chosen)** | the same, plus 360 drawn labels | 55 (43) | 38 min | **0.393** |

B beat A by more than 0.01, so run C (RF-DETR Small) was skipped.

Test split (213 images, 1,096 boxes), against the third model's scores from its own Colab run on the same split:

| | mAP@50 | mAP@50–95 | Correct at 0.5 | Wrong class | Missed | Extra |
|---|---|---|---|---|---|---|
| Third (current) | 0.578 | 0.425 | 753 (69%) | 103 | 240 | 176 |
| Run A | 0.714 | 0.525 | 846 (77%) | 66 | 184 | 188 |
| **Run B, float16 (candidate)** | **0.727** | **0.521** | **872 (80%)** | **56** | **168** | **166** |

AP@50–95 per class (third, run A, candidate): bleach 0.206 / 0.504 / 0.434 · do_not_bleach 0.573 / 0.633 / 0.614 · do_not_dry_clean 0.442 / 0.544 / 0.547 · do_not_iron 0.292 / 0.436 / 0.462 · do_not_tumble_dry 0.489 / 0.598 / 0.595 · do_not_wash 0.232 / 0.279 / 0.347 · dry_clean 0.601 / 0.625 / 0.618 · dry_method 0.289 / 0.378 / 0.357 · hand_wash 0.307 / 0.386 / 0.430 · iron_high 0.399 / 0.625 / 0.469 · iron_low 0.415 / 0.461 / 0.489 · iron_medium 0.521 / 0.577 / 0.599 · tumble_dry 0.447 / 0.592 / 0.576 · wash_30 0.422 / 0.507 / 0.511 · wash_40 0.247 / 0.292 / 0.348 · wash_50 0.552 / 0.670 / 0.682 · wash_60 0.434 / 0.480 / 0.447 · wash_90 0.787 / 0.860 / 0.853

The candidate beats the third model in all 18 classes. Most of the gain is already in run A, so it comes from augmentation and longer training. The drawn labels added a little overall, but bleach and iron_high score lower in B than in A. The weakest classes are now do_not_wash (0.35), wash_40 (0.35) and dry_method (0.36).

The notebook reported NOT YET because it found neither the current model nor `web-photos.zip` in Drive, so the web photos were scored locally. Archive SHA-256: `53d2ae42dc124ef150af163a6b458274eefedc9209de0a4d742cb5907defc948`, extracted to `model-v4/`.

### Web photos (42 photos, 128 symbols)

| | Current | Candidate | Goal | |
|---|---|---|---|---|
| Correct (detector) | 78 | **93 (73%)** | 91 | met |
| Wrong or false (detector) | 19 | **16** | at most 19 | met |
| Wrong temperatures (detector) | 6 | 8 | at most 5 | **not met** |
| Correct (full reader) | 78 | 93 | | |
| Wrong or false (full reader) | 18 | 13 | | |
| Wrong temperatures (full reader) | 5 | 6 | | |
| Temperatures withheld (full reader) | 1 | 2 | | |

The candidate gets 10 of 19 printed temperatures right (current: 8), but it also reports more tubs. Two of its errors are too hot: `rw01` 50 °C read as 90 °C, which the current model misses, and `rw36` 30 °C read as 40 °C.

### Reading the number inside the tub (installed 2026-12-23)

The candidate was installed together with a new check in `temperature.py`. If the text lines hold no number for a detected tub, the reader runs only the text recognizer on three crops of its inside. A clear, different temperature withholds the symbol, as before. In a trial over both models it agreed with 14 correct temperatures, contradicted none and contradicted 6 wrong ones.

Full reader on the web photos: **93 of 128 correct, 3 withheld, 12 wrong or false, of which 5 wrong temperatures.** The check catches `rw01` (50 °C read as 90 °C). It costs about 0.02 s per photo, out of about 1.5 s. The wrong temperatures that remain are `rw24` (dots only), `rw35` (a size label), `rw36` (30 °C read as 40 °C, tilted), `rw38` (sideways and blurry) and `rw41` (the recognizer reads 40° as 406).

The 64 synthetic smoke labels showed that the older text-line check withheld three correct 90 °C symbols, because the recognizer read an upside-down 90 as 06. Both checks now accept only real wash temperatures (20, 30, 40, 50, 60, 70, 90, 95). With that fix the full reader gets 299 of the 305 smoke symbols right. That score is not independent, since run B was trained on similar drawn labels.

### Newer text recognition (2026-12-24)

The reader moved from `rapidocr-onnxruntime` 1.4.4 (PP-OCRv4) to `rapidocr` 3.10.1 (PP-OCRv6), because the old package does not support Python 3.13. The symbol model is unchanged. Full reader on the 42 web photos, both versions run on the same Mac:

| | PP-OCRv4 | PP-OCRv6 |
|---|---|---|
| Correct | 93 of 128 | 93 of 128 |
| Wrong or false | 12 | 10 |
| of which wrong temperatures | 5 | 3 |
| Temperatures withheld | 3 | 5 |

The number check now also catches `rw36` (30 °C read as 40 °C) and `rw41` (40 °C read as 30 °C). The wrong temperatures that remain are `rw24` (dots only), `rw35` (a size label) and `rw38` (sideways and blurry). Fabric composition changed on five photos (`rw21`, `rw24`, `rw34`, `rw38`, `rw40`): each now has a fiber that was missing before, though `rw38` still lacks its 55% acrylic. On the 64 synthetic smoke labels, symbols and composition are identical.
