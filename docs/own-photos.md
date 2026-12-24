# Add your own label photos

Real photos are the best way to improve the model. Aim for 200 to 300 garment tags as a rough start; 50 already help you measure. Training still runs only on Google Colab.

## 1. Take the photos

Put all photos of one tag in one folder. A photo outside a folder counts as its own tag.

```
labels/
  blue shirt/   IMG_0101.HEIC, IMG_0102.HEIC
  wool sweater/ IMG_0103.HEIC
```

- One or two photos per tag are enough. More different tags beat more photos of one tag.
- Take them the way you would when using the reader: by hand, in normal light. Fill most of the frame with the tag.
- Include difficult ones: tilted, wrinkled, faded, slightly blurry, dark fabric.
- Leave out faces, addresses and anything else private.

What helps most, because the current model is weakest there:

| Collect | Aim for |
|---|---|
| 40 °C tubs | 80 tags |
| 50, 60 and 90/95 °C tubs | 20 tags each |
| Dots instead of numbers, on tubs, irons and tumble dryers | 40 tags |
| Do not wash | 30 tags |
| Drying squares (line, flat, drip, shade) | 40 tags |
| Tags without any care symbol, such as size or brand tags | 20 tags |

One tag usually covers several rows.

## 2. Pack them

```sh
.venv/bin/python tools/pack_photos.py ~/Pictures/labels
```

This only runs the finished model on your computer; it trains nothing. It turns photos upright, converts iPhone HEIC files (on a Mac), removes the location and other hidden data, and suggests a box for each symbol it recognizes. The result is a new folder, `data/own-photos/batch-01`. Your originals stay as they are, and `data/own-photos` is never uploaded to GitHub.

Run it again after adding photos. Only the new ones go into the next batch. **Keep the folder names**, because they decide which tags are used for testing.

## 3. Check the boxes in Roboflow

1. Create an Object Detection project in the same workspace as before. **Untick "Published" to keep your photos private**: new projects start out public. Older Public workspaces cannot hide projects.
2. Upload the whole `batch-01` folder, including `_annotations.coco.json`. The suggested boxes appear on the photos.
3. Check every photo. The suggestions come from a model that misses about a quarter of the symbols and confuses some temperatures. Correct wrong names, draw missing boxes and delete false ones. **An unmarked symbol teaches the model to ignore it.**
4. Generate a version with **Auto-Orient only**: no resize, no other preprocessing, no augmentation. The train/valid/test split chosen there does not matter.

### Naming rules

Draw one box around the whole symbol, including its bars, dots and cross. Leave out nearby text.

| Symbol | Name |
|---|---|
| Tub with 30, 40, 50 or 60, or with 1, 2, 3 or 4 dots | `wash_30`, `wash_40`, `wash_50`, `wash_60` |
| Tub with 90 or 95, or with 6 dots | `wash_90` |
| Tub with a hand / crossed tub | `hand_wash` / `do_not_wash` |
| Triangle, empty, striped or with Cl / crossed | `bleach` / `do_not_bleach` |
| Square with a circle, any dots / crossed | `tumble_dry` / `do_not_tumble_dry` |
| Square with lines or a curve instead of a circle | `dry_method` |
| Iron with 1, 2 or 3 dots / crossed | `iron_low`, `iron_medium`, `iron_high` / `do_not_iron` |
| Circle, empty or with a letter / crossed | `dry_clean` / `do_not_dry_clean` |

Leave a photo out if it shows a symbol without a matching name, such as a 20 or 70 °C tub, or if you cannot tell what a symbol is.

## 4. Train on Colab

1. Upload the latest [`CareLabel_Colab.ipynb`](../notebooks/CareLabel_Colab.ipynb) and choose the A100 GPU.
2. Set `OWN_PROJECT` to the project name from its Roboflow URL and `OWN_VERSION` to the version number. Or leave `OWN_PROJECT` empty and put the COCO export at `My Drive/CareLabel/own-photos.zip`.
3. To check the data first, set `ACTION` to `preview` and run all cells on a CPU. Look at the sheet "Your own photos".
4. Set `ACTION` back to `auto` and choose **Run all**. Use a new `PLAN_NAME` whenever your photos change.

## How the test stays fair

About one tag in five is reserved for testing. A fixed rule picks it from the folder name, so adding photos never moves a test tag into training, and all photos of one tag stay together. `prepare.py` leaves these photos out, along with exact copies of them elsewhere in the training data.

With at least 20 reserved photos, they decide whether the new model replaces the current one: more symbols right than now, no more wrong or false readings, and no more wrong temperatures. The older test photos must still improve, and the 42 web photos must not get worse. With fewer than 20, your photos are reported but do not decide.

The suggested boxes come from the current model, so check the photos with extra care: a mistake left in a test photo makes that model look better than it is.
