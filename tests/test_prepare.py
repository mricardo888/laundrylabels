import io
import json
from zipfile import ZipFile

import pytest
from PIL import Image

from training.prepare import build, label
from training.train import inspect_data


def make_archive(path, mode="normal"):
    with ZipFile(path, "w") as z:
        if mode == "unsafe":
            z.writestr("../escape", b"")
        for split in ["train", "valid", "test"]:
            images, anns = [], []
            for i in range(8):
                name = f"sample{i}.rf.{split}.png"
                b = io.BytesIO()
                Image.new("RGB", (200, 150), (i * 20, 100 if split == "valid" and i else 55, 10)).save(
                    b, format="PNG"
                )
                z.writestr(f"{split}/{name}", b.getvalue())
                images.append({"id": i + 1, "file_name": name, "width": 200, "height": 150})
                anns.append(
                    {
                        "id": i + 1,
                        "category_id": 3,
                        "image_id": i + 1,
                        "bbox": [10, 12, 220 if mode == "invalid" else 20, 18],
                    }
                )
            z.writestr(
                split + "/_annotations.coco.json",
                json.dumps(
                    {
                        "categories": [{"id": 0, "name": "symbols"}, {"id": 3, "name": "DoNotIron"}],
                        "images": images,
                        "annotations": anns,
                    }
                ),
            )


def test_grouped_dedup(tmp_path):
    archive = tmp_path / "real.zip"
    make_archive(archive)
    output = tmp_path / "prepared"
    report = build(output, archive)
    assert report["duplicates_removed"] == 1
    rows = json.loads((output / "manifest.json").read_text())
    assert len(rows) == 15 and not any(r["source"].startswith("test/") for r in rows)
    assert len({(r["group"], r["split"]) for r in rows}) == 8
    assert inspect_data(output)[0] == ["do_not_iron"]
    with pytest.raises(FileExistsError):
        build(output, archive)


@pytest.mark.parametrize("mode", ["unsafe", "invalid"])
def test_bad_archive(tmp_path, mode):
    archive = tmp_path / "bad.zip"
    make_archive(archive, mode)
    with pytest.raises(ValueError):
        build(tmp_path / "prepared", archive)
    assert not (tmp_path / "prepared").exists()


def test_synthetic_and_aliases(tmp_path):
    assert label("30C") == "wash_30" and label("DryMethod") == "dry_method"
    with pytest.raises(ValueError):
        label("30C delicate")
    build(tmp_path / "s1", count=24)
    build(tmp_path / "s2", count=24)
    first = inspect_data(tmp_path / "s1")
    assert len(first[0]) == 17
    assert first == inspect_data(tmp_path / "s2")


def test_all_class_meanings():
    from carelabel_reader.symbols import MEANINGS
    from training.prepare import CANONICAL

    # The reader adds wash_unknown for conflicting temperatures. It is never trained.
    assert set(MEANINGS) - {"wash_unknown"} == set(CANONICAL)
    assert "cycle" in MEANINGS["wash_30"]


def test_image_key_matches_roboflow_export_names():
    from training.prepare import image_key

    exported = "Screenshot-2025-04-24-at-03-08-07_png.rf.0a1b2c.jpg"
    assert image_key(exported) == image_key("Screenshot 2025-04-24 at 03.08.07.png")
    assert image_key("train/img85_jpg.rf.ffff.jpg") == image_key("img85.jpg") == "img85"


def test_label_fixes_drop_and_relabel_matching_boxes(tmp_path):
    archive = tmp_path / "real.zip"
    make_archive(archive)
    box = [10, 12, 20, 18]
    fixes = tmp_path / "fixes.json"
    fixes.write_text(
        json.dumps(
            {
                "fixes": [
                    {"image": "sample1.png", "label": "DoNotIron", "box": box, "action": "drop"},
                    {
                        "image": "sample2.png",
                        "label": "DoNotIron",
                        "box": box,
                        "action": "relabel",
                        "to": "IronLow",
                    },
                    {
                        "image": "sample3.png",
                        "label": "DoNotIron",
                        "box": [100, 100, 20, 18],
                        "action": "drop",
                    },
                    {"image": "sample4.png", "label": "IronLow", "box": box, "action": "drop"},
                    {"image": "gone.png", "label": "30C", "box": box, "action": "drop", "split": "test"},
                ]
            }
        )
    )
    report = build(tmp_path / "prepared", archive, fixes=fixes)
    # sample1 and sample2 appear in train and valid; the test folder is never read.
    assert report["label_fixes"] == {
        "reviewed": 5,
        "dropped": 2,
        "relabelled": 2,
        "unmatched": ["sample3.png", "sample4.png"],
        "rotated": 0,
    }
    rows = json.loads((tmp_path / "prepared/manifest.json").read_text())
    names = sorted(n for r in rows for n, *_ in r["boxes"])
    assert names.count("iron_low") == 2


def test_invalid_label_fix(tmp_path):
    from training.prepare import LabelFixes

    path = tmp_path / "fixes.json"
    path.write_text(
        json.dumps(
            {"fixes": [{"image": "a.png", "label": "40C", "box": [0, 0, 1, 1], "action": "relabel"}]}
        )
    )
    with pytest.raises(ValueError, match="Invalid label fix"):
        LabelFixes(path)
    path.write_text(
        json.dumps(
            {"fixes": [{"image": "a.png", "label": "45C", "box": [0, 0, 1, 1], "action": "drop"}]}
        )
    )
    with pytest.raises(ValueError, match="Unrecognized"):
        LabelFixes(path)


def test_shrink_scales_boxes_with_the_image():
    from training.prepare import shrink

    image, boxes = shrink(Image.new("RGB", (4000, 2000)), [("wash_40", 1000, 500, 400, 200)], 1000)
    assert image.size == (1000, 500)
    assert boxes == [("wash_40", 250.0, 125.0, 100.0, 50.0)]
    small = Image.new("RGB", (300, 200))
    assert shrink(small, [("wash_40", 1, 2, 3, 4)], 1000) == (small, [("wash_40", 1, 2, 3, 4)])


def test_exif_rotated_and_mismatched_images(tmp_path):
    """Roboflow stores the rotated size; files may still carry the rotation as an EXIF tag."""
    archive = tmp_path / "rotated.zip"
    entries = []

    def jpeg(size, orientation=None):
        b = io.BytesIO()
        image = Image.new("RGB", size, (len(entries) * 30, 90, 40))
        exif = image.getexif()
        if orientation:
            exif[274] = orientation
        image.save(b, format="JPEG", exif=exif)
        return b.getvalue()

    # raw 132x162 + "rotate 90" tag -> upright 162x132, as annotated
    entries.append(("tagged.jpg", jpeg((132, 162), 6), (162, 132)))
    # raw size already matches
    entries.append(("plain.jpg", jpeg((162, 132)), (162, 132)))
    # swapped size and no tag: no frame matches the annotations
    entries.append(("swapped.jpg", jpeg((132, 162)), (162, 132)))
    # a box that does not fit the image
    entries.append(("badbox.jpg", jpeg((162, 132)), (162, 132)))
    with ZipFile(archive, "w") as z:
        for split in ["train", "valid"]:
            images, anns = [], []
            for i, (name, data, (w, h)) in enumerate(entries, 1):
                stem = f"{split}{i}_" + name.replace(".", "_") + ".rf.x.jpg"
                z.writestr(f"{split}/{stem}", data)
                images.append({"id": i, "file_name": stem, "width": w, "height": h})
                box = [10, 10, 400, 20] if name == "badbox.jpg" else [10, 10, 30, 20]
                anns.append({"id": i, "image_id": i, "category_id": 1, "bbox": box})
            z.writestr(
                f"{split}/_annotations.coco.json",
                json.dumps(
                    {"categories": [{"id": 1, "name": "40C"}], "images": images, "annotations": anns}
                ),
            )
    report = build(tmp_path / "prepared", archive, fixes=None)
    reasons = {
        item["image"].split("/")[-1].split("_")[0]: item["reason"] for item in report["skipped_images"]
    }
    assert sorted(reasons) == ["train3", "train4", "valid3", "valid4"]
    assert "do not match" in reasons["train3"] and "exceeds" in reasons["train4"]
    rows = json.loads((tmp_path / "prepared/manifest.json").read_text())
    # The same two good images appear in both splits, so the duplicate check keeps one copy of each.
    assert report["duplicates_removed"] == 2
    assert [r["source"].split("/")[-1][:6] for r in rows] == ["train1", "train2"]
    assert all((r["width"], r["height"]) == (162, 132) for r in rows)


def test_duplicates_merge_or_drop_out(tmp_path):
    archive = tmp_path / "dupes.zip"

    def png(color):
        b = io.BytesIO()
        Image.new("RGB", (120, 90), color).save(b, format="PNG")
        return b.getvalue()

    a, b, c, d = (png((i * 50, 120, 30)) for i in range(4))
    files = [
        # same photo, same symbol a few pixels apart, plus a symbol only the second copy has
        ("87_jpg.rf.a.png", a, [("40C", [10, 10, 30, 20])]),
        ("87_jpg.rf.b.png", a, [("40C", [12, 11, 30, 21]), ("Bleach", [60, 40, 30, 20])]),
        # same photo, overlapping boxes with different classes: contradiction
        ("45_jpg.rf.c.png", b, [("40C", [10, 10, 30, 20])]),
        ("45_jpg.rf.d.png", b, [("30C", [11, 10, 30, 20])]),
        ("x0_jpg.rf.e.png", c, [("40C", [5, 5, 20, 20])]),
        ("x1_jpg.rf.f.png", d, [("Bleach", [5, 5, 20, 20])]),
    ]
    names = {"40C": 1, "30C": 2, "Bleach": 3}
    with ZipFile(archive, "w") as z:
        images, anns = [], []
        for i, (name, data, boxes) in enumerate(files, 1):
            z.writestr(f"train/{name}", data)
            images.append({"id": i, "file_name": name, "width": 120, "height": 90})
            for label_name, box in boxes:
                anns.append(
                    {"id": len(anns) + 1, "image_id": i, "category_id": names[label_name], "bbox": box}
                )
        z.writestr(
            "train/_annotations.coco.json",
            json.dumps(
                {
                    "categories": [{"id": v, "name": k} for k, v in names.items()],
                    "images": images,
                    "annotations": anns,
                }
            ),
        )
    report = build(tmp_path / "prepared", archive, fixes=None)
    assert report["duplicates_removed"] == 2
    assert [s["image"] for s in report["skipped_images"]] == ["train/45_jpg.rf.c.png"]
    rows = {
        r["source"].split("/")[1][:2]: r
        for r in json.loads((tmp_path / "prepared/manifest.json").read_text())
    }
    assert sorted(rows) == ["87", "x0", "x1"]
    assert [b[0] for b in rows["87"]["boxes"]] == ["wash_40", "bleach"]
    assert rows["87"]["boxes"][0][1:] == [10, 10, 30, 20]
    stored = {p.name for p in (tmp_path / "prepared").rglob("*.jpg")}
    assert stored == {r["file_name"] for r in rows.values()}


def test_reviewed_rotation_turns_sideways_images_upright(tmp_path):
    from training.prepare import LabelFixes, upright

    # Stored sideways: a 30x60 image whose left half is red; annotated as 60x30 (landscape).
    raw = Image.new("RGB", (30, 60), "white")
    raw.paste((255, 0, 0), (0, 0, 15, 60))
    assert upright(raw, (60, 30)) is None
    turned = upright(raw, (60, 30), "clockwise")
    assert turned.size == (60, 30) and turned.getpixel((30, 2)) == (255, 0, 0)
    assert upright(raw, (60, 30), "counterclockwise").getpixel((30, 28)) == (255, 0, 0)

    path = tmp_path / "fixes.json"
    path.write_text(
        json.dumps({"rotations": [{"image": "Shot 1.png", "size": [60, 30], "rotate": "clockwise"}]})
    )
    fixes = LabelFixes(path)
    assert fixes.rotation("train/Shot-1_png.rf.abc.jpg", (60, 30)) == "clockwise"
    assert fixes.rotation("train/Shot-1_png.rf.abc.jpg", (30, 60)) is None
    path.write_text(json.dumps({"rotations": [{"image": "a.png", "size": [1, 2], "rotate": "upside"}]}))
    with pytest.raises(ValueError, match="Invalid rotation"):
        LabelFixes(path)


def test_shipped_fix_file_loads():
    from training.prepare import FIXES, LabelFixes

    fixes = LabelFixes(FIXES)
    assert len(fixes.entries) == 86 and len(fixes.rotations) == 194


def test_targeted_labels_only_join_training(tmp_path):
    from training.prepare import build

    plain = build(tmp_path / "plain", count=48)
    extra = build(tmp_path / "extra", count=48, targeted=40)
    assert plain["splits"]["valid"] == extra["splits"]["valid"]
    for name in ("_annotations.coco.json", "000001.jpg"):
        a, b = tmp_path / "plain/valid" / name, tmp_path / "extra/valid" / name
        assert a.exists() == b.exists()
        if a.exists():
            assert a.read_bytes() == b.read_bytes()
    assert extra["targeted"] > 20
    assert extra["splits"]["train"]["images"] == plain["splits"]["train"]["images"] + extra["targeted"]


def test_targeted_boxes_fit_and_include_negatives():
    from training.synthetic import generate_targeted

    items = list(generate_targeted(60, seed=3))
    assert [b for _, b in items] == [b for _, b in generate_targeted(60, seed=3)]
    assert sum(not boxes for _, boxes in items) >= 15
    names = set()
    for image, boxes in items:
        for name, x, y, w, h in boxes:
            names.add(name)
            assert x >= 0 and y >= 0 and x + w <= image.width and y + h <= image.height
            assert min(w, h) > 5
    assert {"wash_40", "tumble_dry", "do_not_bleach", "dry_method", "iron_low"} <= names
