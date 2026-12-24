# Care label reader

A local Python reader for a close-up of one garment tag. It returns symbol boxes, text lines, section-specific fabric percentages and warnings. **OCR and symbol detection both run locally once `model/` holds a Colab export.** The current model (`retrain-1`, mAP@50 0.73 on the held-out test split) is still early and not accurate enough to rely on. See [baseline results](docs/baseline.md). Weights are not committed to the repository.

## Start in Colab

Upload **[CareLabel_Colab.ipynb](notebooks/CareLabel_Colab.ipynb)** to [Google Colab](https://colab.research.google.com/). This file contains the training code. No GitHub checkout or project ZIP is needed in Colab.

1. **Set up.** In Runtime > Change runtime type, choose the A100 GPU. Add `ROBOFLOW_API_KEY` in Colab Secrets and enable notebook access. TPUs are not supported; see [GPU, not TPU](docs/training.md#gpu-not-tpu).
2. **Optional: web photos.** Upload `data/web-photos.zip` to `My Drive/CareLabel` so the notebook can also score 42 web photos.
3. **Run all.** Approve Drive and the secret in the first minute. The notebook then trains up to three models, exports and compares them, saves the best one and releases the GPU. After a disconnect, choose Run all again with the same settings and it continues.
4. **Bring the model home.** Download `My Drive/CareLabel/<PLAN_NAME>/carelabel-model.zip` and extract it into a new folder such as `model-v5/`. Try it with `--model-dir model-v5`. The weights are already stored in float16.

**To improve the model, [add your own label photos](docs/own-photos.md).** Training again on the same photos is unlikely to help much.

Set `ACTION` to `preview` to check the data on a CPU without training. The notebook checks the exported ONNX predictions against PyTorch before packaging. Training runs only on Google Colab. See [the automatic plan and recovery](docs/training.md).

## Models and photos

Git holds the code, docs and photo credits. The larger files are attached to two releases:

| Release | File | Contents | Extract to |
|---|---|---|---|
| [`retrain-1`](https://github.com/mricardo888/laundrylabels/releases/tag/retrain-1) (current) | `bundled-model.zip` | The model the package ships (float16) | `src/carelabel_reader/assets/` |
| | `carelabel_reader-0.1.0-py3-none-any.whl` | Ready to install, model included | |
| [`models-2026-12-23`](https://github.com/mricardo888/laundrylabels/releases/tag/models-2026-12-23) | `model.zip`, `model-v2.zip`, `model-v1.zip` | Third, second and first baselines (float32) | the project folder |
| | `data.zip` | Web test photos, annotated results and the synthetic smoke set | the project folder |
| | `web-photos.zip` | The web photos packed for the Colab notebook | keep zipped, in `data/` |

The older release also has its own `bundled-model.zip` and wheel, with the previous model.

After cloning, the reader needs the bundled model:

```sh
gh release download retrain-1 --pattern bundled-model.zip
unzip -o bundled-model.zip -d src/carelabel_reader/assets
```

The web photos belong to their photographers, and some licenses forbid commercial use or changes (see [`sources.json`](data/realworld/sources.json)). Remove `data.zip` and `web-photos.zip` from the `models-2026-12-23` release before making this repository public.

## Use on a computer

Use Python 3.10–3.12. The trained symbol detector ships inside the package (`src/carelabel_reader/assets/`, see its [model card](src/carelabel_reader/assets/MODEL_CARD.md)), and RapidOCR supplies the text models. Everything runs on the CPU with ONNX Runtime, offline from the first scan.

Install the built wheel into any environment:

```sh
pip install dist/carelabel_reader-0.1.0-py3-none-any.whl
```

To work on the code instead, from the project root with uv:

```sh
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e ".[dev]"
```

```sh
carelabel photo.jpg                      # bundled model
carelabel --ocr-only examples/composition.png
carelabel --model-dir model photo.jpg    # another exported model
```

```python
from carelabel_reader import Reader

reader = Reader()                         # reuse it for repeated scans
result = reader.read("photo.jpg")         # path, bytes or a Pillow image
print(result.care)         # {'washing': ['wash_30'], 'bleaching': ['bleach'], 'drying': ['tumble_dry'], ...}
print(result.composition)  # fibers with section, percentage and supporting line numbers
print(result.warnings)     # read these before trusting the result
print(result.to_dict())    # JSON-ready: symbols with boxes, care, lines, raw_text, composition, warnings
```

Coordinates refer to the upright image after EXIF rotation. `care` groups the detected symbols into the five ISO 3758 categories. An empty category means nothing was detected there, which is never permission.

### Warnings

| Warning | Meaning |
|---|---|
| `care_missing:<categories>` | Symbols were found, but none for these categories. The label may not print them, or the model missed them. |
| `care_conflict:<category>` | Both a prohibition and a permission were detected in one category, such as bleach and do not bleach. |
| `wash_temperature_conflict:<detected>:<printed>` | The tub's printed number, read from the text lines or by looking inside the tub, contradicts the detected temperature. The symbol becomes `wash_unknown`; the reader never picks one. |
| `ambiguous_symbol`, `conflicting_symbols` | A box scored above the threshold for two classes, or overlapping boxes disagree. Those boxes are dropped. |
| `full_image_box_ignored` | A low-confidence box covering the whole image was dropped. Real symbols rarely fill the frame. |
| `no_symbols_detected`, `no_text_detected`, `low_text_confidence` | Nothing found, or OCR confidence below 0.8. |
| `composition_*` | See [composition rules](docs/composition.md). |

See [composition rules](docs/composition.md) and [OCR models](docs/ocr.md).

## Training data and checks

- For COCO ZIPs, place `_annotations.coco.json` beside the images in each split. The importer combines development splits and builds a new grouped split. A folder named `test` is excluded. Keep a separate final test of previously unseen garments.
- The importer checks box geometry and category IDs, removes exact pixel duplicates and groups Roboflow filenames before `.rf.`. For your own labels, set `garment_id` on each COCO image record to group all sides and views of a garment. Review near duplicates under unrelated names manually.
- [Class definitions](src/carelabel_reader/symbols.py) cover the 18 LaundryMate categories. The demo generator covers 17 and omits the generic drying method; the targeted generator for run B covers all except hand wash. Only represented classes are trained. Unknown annotations stop preparation. Extend `training/prepare.py` and the meaning table together if you add a new class, then rebuild the notebook.
- Retain source metadata, license notices and modification records for each dataset. The optional LaundryMate project lists CC BY 4.0. No third-party garment photos are bundled. Before a public release, confirm rights and attribution for the data, weights and sample images.
- Interpret scores cautiously. A detected temperature does not determine cycle intensity. Check the printed label when details are missing. An absent prohibition never establishes permission. Review exact symbol sets, critical confusion pairs, incorrect percentages and unknown rates on real held-out labels before distribution.

To regenerate the demonstration and run the test suite locally, use a fresh output directory.

```sh
python training/prepare.py --output data/demo --synthetic 64
python training/train.py --data data/demo --check-only
python training/preview.py --data data/demo --output data/demo/preview.jpg --count 4
python tools/build_notebook.py
python -m pytest -q
```

For a real export, replace `--synthetic 64` with `--archive WashingSymbols.zip` and choose a new directory. Each run writes a manifest and per-class report. Review the original images for labeling errors. Development metrics do not establish accuracy on personal photos.

## Packaging

The bundled weights are run B of `retrain-1` in float16 (`model-v4/`). The previous model is kept in `model-fp16/` (float16) and `model/` (float32). To ship a newer Colab export, copy **both** `symbols.onnx` and `symbols.json` into `src/carelabel_reader/assets/`, update `MODEL_CARD.md`, then build and test the wheel in a fresh environment with networking blocked:

```sh
uv build --wheel
```

The wheel is about 50 MB, well under [PyPI's default 100 MB file limit](https://docs.pypi.org/project-management/storage-limits/), because `tools/shrink_model.py` stores the weights in float16 (computation stays float32), halving the 109 MB model:

```sh
python tools/shrink_model.py model/symbols.onnx model-fp16/symbols.onnx
```

On the 219-image test split the third baseline scored the same as the float32 model (mAP@50 0.577 for both, 779 against 780 correct detections) at the same speed. Shrink and re-score any new model the same way before copying it into `assets/`. The distribution name is provisional, nothing has been published, and the model weights (`*.onnx`) are not committed to the repository. The training data is CC BY 4.0: keep the attribution in the model card.
