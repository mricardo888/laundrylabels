import io
import json
import shutil
import subprocess
from types import SimpleNamespace
from zipfile import ZipFile

import pytest
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from tools.pack_photos import pack, slug
from training.evaluate import load_own, main
from training.pipeline import verdict
from training.prepare import build, own_images, own_tag, reserved_for_test


def picture(i, size=(640, 800)):
    image = Image.new("RGB", size, (250, 250, 250))
    image.paste((i * 7 % 256, i * 13 % 256, i * 29 % 256), (100, 100, 300, 300))
    return image


def find_symbol(image):
    return [SimpleNamespace(id="wash_40", box_xyxy=(100, 100, 300, 300))]


def zip_batch(folder, path, split="train", rename=lambda name: name):
    """What Roboflow returns: renamed files inside split folders, whatever split it chose."""
    doc = json.loads((folder / "_annotations.coco.json").read_text())
    with ZipFile(path, "w") as z:
        for item in doc["images"]:
            source = folder / item["file_name"]
            item["file_name"] = rename(item["file_name"])
            z.write(source, f"{split}/{item['file_name']}")
        z.writestr(f"{split}/_annotations.coco.json", json.dumps(doc))


def roboflow_name(name):
    return name.replace(".jpg", "_jpg.rf.0a1b2c.jpg")


@pytest.fixture
def own(tmp_path):
    """60 tags with two photos each, packed and exported."""
    for i in range(60):
        folder = tmp_path / f"photos/Tag {i}"
        folder.mkdir(parents=True)
        for k in range(2):
            picture(2 * i + k).save(folder / f"IMG_{i}{k}.jpg")
    report = pack(tmp_path / "photos", tmp_path / "packed", find_symbol)
    zip_batch(tmp_path / "packed/batch-01", tmp_path / "own.zip", "test", roboflow_name)
    return tmp_path / "own.zip", report


def source_zip(path, extra=()):
    images, annotations = [], []
    with ZipFile(path, "w") as z:
        for i, image in enumerate([*(picture(500 + i) for i in range(20)), *extra], 1):
            data = io.BytesIO()
            image.save(data, format="PNG")
            z.writestr(f"train/s{i}.png", data.getvalue())
            size = {"width": image.width, "height": image.height}
            images.append({"id": i, "file_name": f"s{i}.png", **size})
            box = [100, 100, 200, 200]
            annotations.append({"id": i, "image_id": i, "category_id": 1, "bbox": box})
        doc = {"images": images, "annotations": annotations, "categories": [{"id": 1, "name": "40C"}]}
        z.writestr("train/_annotations.coco.json", json.dumps(doc))


def test_tags_survive_roboflow_and_keep_their_side():
    assert own_tag("own-tag-12-3.jpg") == own_tag("train/own-tag-12-1_jpg.rf.9f8e.jpg") == "tag12"
    assert own_tag("IMG_0042.jpg") == own_tag("IMG_0042_jpg.rf.77.jpg") == "img0042"
    share = sum(reserved_for_test(f"tag{i}") for i in range(2000)) / 2000
    assert 0.17 < share < 0.23
    # Fixed for good: changing the rule would move test photos into training.
    assert [i for i in range(30) if reserved_for_test(f"tag{i}")] == RESERVED


RESERVED = [7, 12, 25, 27]


def test_reserved_tags_never_reach_training(tmp_path, own):
    path, packed = own
    assert packed["tags"] == 60 and packed["new_photos"] == 120
    test = list(own_images(path, True))
    train = list(own_images(path, False))
    assert len(test) == 2 * packed["test_tags"] and len(test) + len(train) == 120
    assert not {t for _, t, *_ in test} & {t for _, t, *_ in train}

    # The public dataset holds an exact copy of a reserved photo. It must be left out as well.
    source_zip(tmp_path / "source.zip", [test[0][2]])
    report = build(tmp_path / "data", tmp_path / "source.zip", own=path)
    rows = json.loads((tmp_path / "data/manifest.json").read_text())
    mine = [row for row in rows if row["group"].startswith("own:")]
    assert {row["group"] for row in mine} == {t for _, t, *_ in train}
    assert all(row["file_name"].endswith("own.jpg") for row in mine)
    assert report["own"]["photos"] == len(train) and report["own"]["reserved_for_test"] == len(test)
    assert 0 < report["own"]["in_validation"] < len(train)
    assert [s["reason"] for s in report["skipped_images"]] == [
        "same pixels as a photo reserved for testing"
    ]
    assert len(rows) == 20 + len(train)
    by_split = {(row["group"], row["split"]) for row in rows}
    assert len(by_split) == len({group for group, _ in by_split})  # no tag on both sides


def test_scores_only_the_reserved_photos(tmp_path, own):
    from tests.test_reader import fixture_detector

    path, packed = own
    assert len(load_own(path)) == 2 * packed["test_tags"]
    source_zip(tmp_path / "source.zip")
    model = tmp_path / "model"
    model.mkdir()
    fixture_detector(model)
    args = ["--archive", str(tmp_path / "source.zip"), "--split", "train", "--own", str(path)]
    result = main([*args, "--model", f"m={model}"])["m"]["own"]
    assert result["photos"] == result["symbols"] == 2 * packed["test_tags"]
    assert result["correct"] == 0 and result["wrong_temperature"] == 0


def test_packing_is_private_repeatable_and_grouped(tmp_path):
    photos = tmp_path / "photos"
    (photos / "シャツ").mkdir(parents=True)
    (photos / "ズボン").mkdir()
    exif = Image.Exif()
    exif[0x0112] = 6  # stored sideways
    exif[0x8825] = {1: "N", 2: (51.0, 30.0, 0.0)}  # GPS position
    picture(1, (800, 640)).save(photos / "loose.jpg", exif=exif)
    picture(2).save(photos / "シャツ/a.png")
    picture(3).save(photos / "ズボン/a.png")
    (photos / "broken.jpg").write_bytes(b"not a photo")
    before = {p: p.read_bytes() for p in photos.rglob("*") if p.is_file()}

    report = pack(photos, tmp_path / "packed", find_symbol)
    assert report["new_photos"] == 3 and report["tags"] == 3  # the two folders stay separate
    assert len(report["problems"]) == 1 and "broken.jpg" in report["problems"][0]
    with Image.open(tmp_path / "packed/batch-01/own-loose-1.jpg") as image:
        assert image.size == (640, 800) and not image.getexif()
    assert {p: p.read_bytes() for p in before} == before

    again = pack(photos, tmp_path / "packed", find_symbol)
    assert again["batch"] is None and again["already_packed"] == 3
    picture(4).save(photos / "シャツ/b.png")
    more = pack(photos, tmp_path / "packed", find_symbol)
    assert more["new_photos"] == 1 and more["tags"] == 3 and more["batch"].endswith("batch-02")
    assert next((tmp_path / "packed/batch-02").glob("*.jpg")).name == f"own-{slug('シャツ')}-2.jpg"


def test_no_hidden_data_survives_packing(tmp_path):
    photos = tmp_path / "photos"
    photos.mkdir()
    xmp = b'<x:xmpmeta xmlns:x="adobe:ns:meta/"><GPSLatitude>SECRET-xmp</GPSLatitude></x:xmpmeta>'
    exif = Image.Exif()
    exif[0x010F] = "SECRET-exif"
    text = PngInfo()
    text.add_text("comment", "SECRET-png")
    text.add_itxt("XML:com.adobe.xmp", xmp.decode())
    picture(1).save(photos / "a.jpg", comment=b"SECRET-comment", xmp=xmp, exif=exif)
    picture(2).save(photos / "b.png", pnginfo=text, exif=exif)
    picture(3).save(photos / "c.webp", xmp=xmp, exif=exif)
    assert all(b"SECRET" in p.read_bytes() for p in photos.iterdir())
    assert pack(photos, tmp_path / "packed", find_symbol)["new_photos"] == 3
    for path in (tmp_path / "packed/batch-01").iterdir():
        assert b"SECRET" not in path.read_bytes(), path.name


def test_pack_flattens_transparency_and_skips_oversized_photo(tmp_path, monkeypatch):
    photos = tmp_path / "photos"
    photos.mkdir()
    transparent = Image.new("RGBA", (600, 600), (0, 0, 0, 0))
    transparent.paste((0, 0, 0, 255), (200, 200, 300, 300))
    transparent.save(photos / "cutout.png")
    picture(2, (600, 600)).save(photos / "huge.png")

    real_open = Image.open

    def open_with_limit(path, *args, **kwargs):
        if str(path).endswith("huge.png"):
            raise Image.DecompressionBombError("too many pixels")
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(Image, "open", open_with_limit)
    report = pack(photos, tmp_path / "packed", find_symbol)
    assert report["new_photos"] == 1
    assert any("huge.png" in p and "DecompressionBombError" in p for p in report["problems"])
    packed_image = next((tmp_path / "packed/batch-01").glob("*.jpg"))
    with Image.open(packed_image) as image:
        assert min(image.getpixel((10, 10))) > 240
        assert max(image.getpixel((250, 250))) < 20


@pytest.mark.skipif(not shutil.which("sips"), reason="HEIC conversion uses macOS")
def test_iphone_heic(tmp_path):
    photos = tmp_path / "photos"
    photos.mkdir()
    exif = Image.Exif()
    exif[0x0112] = 6
    sideways = picture(1, (800, 640))
    sideways.save(tmp_path / "a.jpg", exif=exif)
    made = subprocess.run(
        ["sips", "-s", "format", "heic", str(tmp_path / "a.jpg"), "--out", str(photos / "IMG_1.HEIC")],
        check=False,
        capture_output=True,
    )
    if made.returncode or not (photos / "IMG_1.HEIC").is_file():
        pytest.skip("This Mac cannot write HEIC")
    pack(photos, tmp_path / "packed", find_symbol)
    with Image.open(tmp_path / "packed/batch-01/own-img-1-1.jpg") as image:
        assert image.size == (640, 800)  # turned upright exactly once
        red, green, blue = image.getpixel((640 - 200, 200))
        assert max(red, green, blue) < 120  # the dark square moved with the turn


def test_own_photos_decide_once_there_are_enough():
    def result(correct, wrong, temperatures, photos=50, web=93):
        return {
            "mAP_50": 0.7 + correct / 1000,
            "at_threshold": {"missed": 200 - correct},
            "own": {
                "photos": photos,
                "symbols": 250,
                "correct": correct,
                "wrong_class": wrong,
                "extra": 0,
                "wrong_temperature": temperatures,
            },
            "web": {"symbols": 128, "correct": web, "wrong_or_false": 16, "wrong_temperature": 8},
        }

    old = result(150, 30, 6)
    assert all(verdict({"current": old, "winner": result(170, 25, 5)}).values())
    assert not all(verdict({"current": old, "winner": result(170, 25, 7)}).values())
    assert not all(verdict({"current": old, "winner": result(170, 25, 5, web=90)}).values())
    few = verdict({"current": result(150, 30, 6, 5), "winner": result(170, 25, 7, 5)})
    assert not any(text.startswith("your photos") for text in few)
