"""The build guard, the version and the command-line output."""

import hashlib
import json
import sys

import pytest

import carelabel_reader
from carelabel_reader import cli
from setup import ASSETS, check_model


def test_build_needs_the_model_named_in_its_card(tmp_path):
    with pytest.raises(SystemExit, match="Missing"):
        check_model(tmp_path)
    model, card = tmp_path / "symbols.onnx", tmp_path / "MODEL_CARD.md"
    model.write_bytes(b"weights")
    card.write_text(f"`symbols.onnx` SHA-256 `{hashlib.sha256(b'weights').hexdigest()}`")
    check_model(tmp_path)
    model.write_bytes(b"other weights")
    with pytest.raises(SystemExit, match="does not match"):
        check_model(tmp_path)


def test_bundled_model_matches_its_card():
    if not (ASSETS / "symbols.onnx").is_file():
        pytest.skip("No bundled model in this checkout")
    check_model()


def test_version(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["carelabel", "--version"])
    with pytest.raises(SystemExit) as stop:
        cli.main()
    assert stop.value.code == 0
    assert capsys.readouterr().out.strip() == f"carelabel {carelabel_reader.__version__}"


def test_output_is_escaped_only_when_the_terminal_needs_it():
    result = {"raw_text": "洗涤 30 °C"}
    assert "洗涤" in cli.to_json(result, "utf-8") and "洗涤" in cli.to_json(result, None)
    escaped = cli.to_json(result, "cp1252")
    escaped.encode("cp1252")
    assert json.loads(escaped) == result


def test_oversized_image_is_a_usage_error(tmp_path, monkeypatch, capsys):
    from PIL import Image

    class Unloaded(carelabel_reader.Reader):
        def __init__(self, *args, **kwargs):  # the image fails to open before any model is needed
            pass

    path = tmp_path / "huge.png"
    Image.new("L", (64, 64)).save(path)
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 10)  # 4096 pixels is over twice the limit
    monkeypatch.setattr(cli, "Reader", Unloaded)
    monkeypatch.setattr(sys, "argv", ["carelabel", str(path)])
    with pytest.raises(SystemExit) as stop:
        cli.main()
    assert stop.value.code == 2
    assert "decompression bomb" in capsys.readouterr().err


def test_multiple_images_and_jsonl(monkeypatch, capsys):
    created = 0

    class StubReader:
        def __init__(self, *args, **kwargs):
            nonlocal created
            created += 1

        def read(self, path):
            if path == "missing.jpg":
                raise FileNotFoundError("No such file")
            return carelabel_reader.Result([], [], [], [f"seen:{path}"])

    monkeypatch.setattr(cli, "Reader", StubReader)

    cli.main(["a.jpg", "b.jpg"])
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert created == 1
    assert [line["path"] for line in lines] == ["a.jpg", "b.jpg"]
    assert all("care" in line for line in lines)

    cli.main(["--jsonl", "single.jpg"])
    out = capsys.readouterr().out.splitlines()
    assert len(out) == 1
    assert json.loads(out[0])["path"] == "single.jpg"

    with pytest.raises(SystemExit) as stop:
        cli.main(["good.jpg", "missing.jpg", "good2.jpg"])
    assert stop.value.code == 1
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [line["path"] for line in lines] == ["good.jpg", "missing.jpg", "good2.jpg"]
    assert "care" in lines[0] and "error" in lines[1] and "care" in lines[2]
