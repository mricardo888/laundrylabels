import io
import json
from zipfile import ZipFile

from PIL import Image

from tests.test_reader import fixture_detector
from training.evaluate import counts_at, load_split, main


def make_export(path, split="test"):
    with ZipFile(path, "w") as z:
        b = io.BytesIO()
        Image.new("RGB", (40, 40), "white").save(b, format="PNG")
        z.writestr(f"{split}/a_png.rf.x.png", b.getvalue())
        sideways = io.BytesIO()
        Image.new("RGB", (40, 20), "white").save(sideways, format="PNG")
        z.writestr(f"{split}/b_png.rf.y.png", sideways.getvalue())
        z.writestr(
            f"{split}/_annotations.coco.json",
            json.dumps(
                {
                    "categories": [{"id": 1, "name": "DoNotBleach"}],
                    "images": [
                        {"id": 1, "file_name": "a_png.rf.x.png", "width": 40, "height": 40},
                        {"id": 2, "file_name": "b_png.rf.y.png", "width": 20, "height": 40},
                    ],
                    "annotations": [
                        {"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 20]}
                    ],
                }
            ),
        )


def test_scores_a_model_on_the_test_split(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    fixture_detector(model)
    archive = tmp_path / "export.zip"
    make_export(archive)
    items, skipped = load_split(archive, "test", None)
    assert [name for name, _, _ in items] == ["test/a_png.rf.x.png"]
    assert skipped == ["test/b_png.rf.y.png"]  # sideways without a reviewed rotation
    out = tmp_path / "scores.json"
    results = main(
        ["--archive", str(archive), "--model", f"fixture={model}", "--no-fixes", "--output", str(out)]
    )
    # The fixture predicts do_not_bleach twice on the true box and once elsewhere.
    assert results["fixture"]["at_threshold"] == {
        "correct": 1,
        "wrong_class": 0,
        "missed": 0,
        "extra": 2,
        "recall": 1.0,
        "precision": 0.333,
    }
    assert json.loads(out.read_text())["images"] == 1


def test_counts_wrong_class_and_missed():
    truth = [[("wash_40", 0, 0, 10, 10), ("bleach", 20, 20, 10, 10)]]
    predictions = [[("wash_30", 0.9, 0, 0, 10, 10), ("bleach", 0.2, 20, 20, 30, 30)]]
    assert counts_at(0.5, truth, predictions)["wrong_class"] == 1
    assert counts_at(0.5, truth, predictions)["missed"] == 1
    assert counts_at(0.1, truth, predictions)["correct"] == 1


def test_scores_prepared_data_and_web_photos(tmp_path):
    from training.prepare import build

    model = tmp_path / "model"
    model.mkdir()
    fixture_detector(model)
    build(tmp_path / "data", count=16)
    web = tmp_path / "web.zip"
    b = io.BytesIO()
    Image.new("RGB", (40, 40), "white").save(b, format="PNG")
    with ZipFile(web, "w") as z:
        z.writestr("a.png", b.getvalue())
        z.writestr("web-photos.json", json.dumps({"photos": {"a.png": ["do_not_bleach", "wash_40"]}}))
    results = main(["--data", str(tmp_path / "data"), "--web", str(web), "--model", f"fixture={model}"])
    counts = results["fixture"]["web"]
    assert counts["symbols"] == 2 and counts["correct"] == 1 and counts["wrong_temperature"] == 0
    assert counts["wrong_or_false"] >= 1


def test_web_counts_wrong_temperature():
    from training.evaluate import web_counts

    items = [("a", None, ["wash_40", "bleach"])]
    found = [[("wash_30", 0.9, 0, 0, 1, 1), ("bleach", 0.8, 0, 0, 1, 1), ("iron_low", 0.3, 0, 0, 1, 1)]]
    assert web_counts(0.5, items, found) == {
        "symbols": 2,
        "correct": 1,
        "wrong_or_false": 1,
        "wrong_temperature": 1,
    }
