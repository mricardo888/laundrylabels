# Development

How to work on the code, train a new model and build the package. To only use the reader, see the [README](../README.md).

## Set up

Use Python 3.10 to 3.14. From the project root with uv:

```sh
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e ".[dev]"
python -m pytest -q
```

This works without the bundled model, but reading symbols then needs a `model_dir`.

```sh
carelabel --ocr-only examples/composition.png
carelabel --model-dir model photo.jpg    # another exported model
```

## Models and photos

Git holds the code, docs and photo credits. The larger files are attached to two releases:

| Release | File | Contents | Extract to |
|---|---|---|---|
| [`retrain-1`](https://github.com/mricardo888/laundrylabels/releases/tag/retrain-1) (current) | `bundled-model.zip` | The model the package ships (float16) | `src/carelabel_reader/assets/` |
| [`models-2026-12-23`](https://github.com/mricardo888/laundrylabels/releases/tag/models-2026-12-23) | `model.zip`, `model-v2.zip`, `model-v1.zip` | Third, second and first baselines (float32) | the project folder |

The older release also has its own `bundled-model.zip`, with the previous model.

After cloning, the reader needs the bundled model:

```sh
gh release download retrain-1 --pattern bundled-model.zip
unzip -o bundled-model.zip symbols.onnx symbols.json -d src/carelabel_reader/assets
```

The 42 web test photos (`data/realworld/` and `data/web-photos.zip`) are kept only on the maintainer's computer. They belong to their photographers, and some licenses forbid commercial use or changes (see [`sources.json`](../data/realworld/sources.json)). Never commit them or attach them to a release.

## Train in Colab

Upload **[CareLabel_Colab.ipynb](../notebooks/CareLabel_Colab.ipynb)** to [Google Colab](https://colab.research.google.com/). This file contains the training code. No GitHub checkout or project ZIP is needed in Colab.

1. **Set up.** In Runtime > Change runtime type, choose the A100 GPU. Add `ROBOFLOW_API_KEY` in Colab Secrets and enable notebook access. TPUs are not supported; see [GPU, not TPU](training.md#gpu-not-tpu).
2. **Optional: web photos.** Upload `data/web-photos.zip` to `My Drive/CareLabel` so the notebook can also score 42 web photos.
3. **Run all.** Approve Drive and the secret in the first minute. The notebook then trains up to three models, exports and compares them, saves the best one and releases the GPU. After a disconnect, choose Run all again with the same settings and it continues.
4. **Bring the model home.** Download `My Drive/CareLabel/<PLAN_NAME>/carelabel-model.zip` and extract it into a new folder such as `model-v5/`. Try it with `--model-dir model-v5`. The weights are already stored in float16.

**To improve the model, [add your own label photos](own-photos.md).** Training again on the same photos is unlikely to help much.

Set `ACTION` to `preview` to check the data on a CPU without training. The notebook checks the exported ONNX predictions against PyTorch before packaging. Training runs only on Google Colab. See [the automatic plan and recovery](training.md).

## Training data and checks

- For COCO ZIPs, place `_annotations.coco.json` beside the images in each split. The importer combines development splits and builds a new grouped split. A folder named `test` is excluded. Keep a separate final test of previously unseen garments.
- The importer checks box geometry and category IDs, removes exact pixel duplicates and groups Roboflow filenames before `.rf.`. For your own labels, set `garment_id` on each COCO image record to group all sides and views of a garment. Review near duplicates under unrelated names manually.
- [Class definitions](../src/carelabel_reader/symbols.py) cover the 18 LaundryMate categories. The demo generator covers 17 and omits the generic drying method; the targeted generator for run B covers all except hand wash. Only represented classes are trained. Unknown annotations stop preparation. Extend `training/prepare.py` and the meaning table together if you add a new class, then rebuild the notebook.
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

The bundled weights are run B of `retrain-1` in float16 (`model-v4/`). The previous model is kept in `model-fp16/` (float16) and `model/` (float32).

**To ship a newer Colab export,** copy both `symbols.onnx` and `symbols.json` into `src/carelabel_reader/assets/`, then update `MODEL_CARD.md` (including the SHA-256 of `symbols.onnx`), upload a new `bundled-model.zip` release, and update the release tag (`retrain-1`) in `.github/workflows/tests.yml` and `.github/workflows/publish.yml`. [`setup.py`](../setup.py) stops the build if the model is missing or does not match the card, because git does not hold the weights.

**To publish a release:**

One-time setup on PyPI: under `carelabel-reader` → Publishing → Add a GitHub trusted publisher with owner `mricardo888`, repository `laundrylabels`, workflow `publish.yml` and environment `pypi`.

1. Set `__version__` in `src/carelabel_reader/__init__.py` and update `CHANGELOG.md`. PyPI never accepts the same version twice.
2. Commit and push to `main`, and wait for the `Tests` workflow to pass.
3. Tag the commit and push the tag:

   ```sh
   git tag v0.1.0
   git push origin v0.1.0
   ```

   `.github/workflows/publish.yml` checks that the tag matches `__version__`, builds the wheel and source archive, runs `ruff`, `twine check --strict`, `mypy src`, the CLI smoke read and `pytest` against the built wheel, and uploads both files to PyPI via trusted publishing (OIDC).

**Manual fallback:** starting from an empty `dist/`, run `uv build` and `uvx twine check --strict dist/*`, test the wheel offline in a fresh environment, then upload with `twine`.

The wheel is about 50 MB, under [PyPI's default 100 MB file limit](https://docs.pypi.org/project-management/storage-limits/), because `tools/shrink_model.py` stores the weights in float16 (computation stays float32), halving the 109 MB model:

```sh
python tools/shrink_model.py model/symbols.onnx model-fp16/symbols.onnx
```

On the 219-image test split the third baseline scored the same as the float32 model (mAP@50 0.577 for both, 779 against 780 correct detections) at the same speed. Shrink and re-score any new model the same way before copying it into `assets/`.

The license files in the package cover RF-DETR (Apache 2.0) and the training data (CC BY 4.0). Update [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md) if either changes.
