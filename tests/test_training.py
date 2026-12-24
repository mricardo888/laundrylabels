import json
from pathlib import Path

import pytest
from PIL import Image

from training.export import metadata
from training.train import (
    EpochTimer,
    arguments,
    inspect_data,
    main,
    require_colab,
    resume_file,
    train_options,
)


def write_data(root: Path):
    classes = [{"id": 2, "name": "iron_low"}, {"id": 1, "name": "do_not_iron"}]
    for split, color in [("train", "white"), ("valid", "grey")]:
        dest = root / split
        dest.mkdir()
        Image.new("RGB", (30, 20), color).save(dest / "item.png")
        labels = {
            "categories": classes,
            "images": [{"id": 1, "file_name": "item.png", "width": 30, "height": 20}],
            "annotations": [
                {"id": 1, "image_id": 1, "category_id": 2, "bbox": [0, 0, 10, 10]},
                {"id": 2, "image_id": 1, "category_id": 1, "bbox": [10, 0, 10, 10]},
            ],
        }
        (dest / "_annotations.coco.json").write_text(json.dumps(labels))


def test_offline_preflight_and_indexing(tmp_path):
    write_data(tmp_path)
    main(["--data", str(tmp_path), "--check-only"])
    names, fingerprint = inspect_data(tmp_path)
    assert names == ["do_not_iron", "iron_low"]
    assert len(fingerprint) == 64
    meta = metadata(names, 640, 0.55)
    assert meta["classes"][0] == "do_not_iron" and meta["threshold"] == 0.55
    Image.new("RGB", (30, 20), "white").save(tmp_path / "valid/item.png")
    with pytest.raises(ValueError, match="Identical image"):
        inspect_data(tmp_path)


def test_bad_data(tmp_path):
    write_data(tmp_path)
    path = tmp_path / "train/_annotations.coco.json"
    labels = json.loads(path.read_text())
    labels["annotations"].pop()
    path.write_text(json.dumps(labels))
    with pytest.raises(ValueError, match="do_not_iron"):
        inspect_data(tmp_path)
    labels["annotations"][0]["bbox"][2] = 100
    path.write_text(json.dumps(labels))
    with pytest.raises(ValueError, match="bounding box"):
        inspect_data(tmp_path)


def test_resume_guard(tmp_path):
    config = {"classes": ["wash_40"], "size": 640}
    assert resume_file(tmp_path, "auto", config) is None
    (tmp_path / "run.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="Existing run"):
        resume_file(tmp_path, None, config)
    with pytest.raises(ValueError, match="full checkpoint"):
        resume_file(tmp_path, "auto", config)
    ckpt = tmp_path / "last.ckpt"
    ckpt.touch()
    assert resume_file(tmp_path, "auto", config) == str(ckpt.resolve())
    with pytest.raises(ValueError, match="changed"):
        resume_file(tmp_path, "auto", {**config, "size": 832})


def test_no_flips_or_test_and_single_epoch_checkpoints():
    args = arguments(["--data", "data", "--output", "out", "--epochs", "1"])
    options = train_options(args, ["wash_40"], None)
    assert options["aug_config"] == {} and not options["run_test"]
    assert options["checkpoint_interval"] > 1 and options["skip_best_epochs"] == 0
    assert options["resolution"] == 640
    assert options["scale_jitter"] is False
    args = arguments(["--data", "data", "--output", "out", "--augment", "--patience", "12"])
    options = train_options(args, ["wash_40"], None)
    assert options["scale_jitter"] and options["early_stopping_patience"] == 12
    assert "Affine" in options["aug_config"] and "Flip" not in json.dumps(options["aug_config"])
    with pytest.raises(SystemExit):
        arguments(["--data", "data", "--size", "641", "--check-only"])


def test_training_refuses_to_run_outside_colab(tmp_path, monkeypatch):
    import os

    for key in [k for k in os.environ if k.startswith("COLAB_")]:
        monkeypatch.delenv(key)
    data = tmp_path / "data"
    data.mkdir()
    write_data(data)
    with pytest.raises(RuntimeError, match="only on Google Colab"):
        main(["--data", str(data), "--output", str(tmp_path / "run")])
    assert not (tmp_path / "run").exists()
    require_colab({"COLAB_RELEASE_TAG": "release-colab"})


def test_epoch_timer_records_checkpoints(tmp_path, monkeypatch):
    import json
    import time

    with EpochTimer(tmp_path, "Test GPU") as timer:
        timer.stop.wait(0.01)
        (tmp_path / "last.ckpt").write_text("1")
        deadline = time.monotonic() + 8
        while not timer.info["epochs_s"] and time.monotonic() < deadline:
            time.sleep(0.2)
    report = json.loads(timer.report.read_text())
    assert report["device"] == "Test GPU" and len(report["epochs_s"]) == 1 and report["total_s"] >= 0
