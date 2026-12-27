import json
import socket
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper
from PIL import Image

from carelabel_reader import Reader
from carelabel_reader.detector import Detector
from training.export import metadata


def fixture_detector(directory):
    # Tiny local graph with RF-DETR output shapes. No detector weights needed.
    def tensor(name, data):
        return numpy_helper.from_array(np.array([data], dtype=np.float32), name)

    def spec(name, dims):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, dims)

    boxes = tensor(
        "dets",
        [[0.5, 0.5, 0.5, 0.5], [0.5, 0.5, 0.5, 0.5], [0.25, 0.25, 0.2, 0.2], [0.75, 0.75, 0.2, 0.2]],
    )
    scores = tensor("labels", [[-5, 5, 0], [-4, 4, 0], [-4, -4, 9], [3, 4, 0]])
    graph = helper.make_graph(
        [],
        "smoke",
        [spec("input", [1, 3, 32, 32])],
        [spec(t.name, t.dims) for t in (boxes, scores)],
        initializer=[boxes, scores],
    )
    onnx.save(
        helper.make_model(graph, ir_version=9, opset_imports=[helper.make_opsetid("", 17)]),
        directory / "symbols.onnx",
    )
    (directory / "symbols.json").write_text(json.dumps(metadata(["bleach", "do_not_bleach"], 32, 0.5)))


def test_reader_end_to_end(tmp_path, monkeypatch):
    def offline(*args, **kwargs):
        pytest.fail("Unexpected network access")

    monkeypatch.setattr(socket, "getaddrinfo", offline)
    monkeypatch.setattr(socket.socket, "connect", offline)
    fixture_detector(tmp_path)
    reader = Reader(tmp_path)
    path = Path(__file__).resolve().parents[1] / "examples/composition.png"
    result = reader.read(path.read_bytes())
    assert [s.id for s in result.symbols] == ["do_not_bleach"]
    assert result.symbols[0].box_xyxy == (187, 120, 563, 360)
    assert "ambiguous_symbol" in result.warnings
    assert [(f.section, f.percent) for f in result.composition] == [
        ("shell", 80),
        ("shell", 20),
        ("lining", 100),
    ]
    assert json.loads(json.dumps(result.to_dict()))["raw_text"]
    with pytest.raises(ValueError, match="local"):
        reader.read("https://invalid.invalid/example.jpg")


def test_model_failures(tmp_path):
    with pytest.raises(FileNotFoundError, match="symbols.onnx"):
        Reader(tmp_path)
    with pytest.raises(ValueError, match="ocr_only"):
        Reader(tmp_path, ocr_only=True)
    fixture_detector(tmp_path)
    with pytest.raises(ValueError):
        Reader(tmp_path, threshold=0)
    (tmp_path / "symbols.json").write_text(json.dumps(metadata(["wash_30"], 32, 0.5)))
    with pytest.raises(ValueError, match="incompatible"):
        Detector(tmp_path).detect(Image.new("RGB", (40, 40)))


def test_care_summary_and_warnings():
    from carelabel_reader.reader import care_warnings
    from carelabel_reader.types import Result, Symbol

    symbols = [
        Symbol("wash_30", 0.9, (0, 0, 10, 10)),
        Symbol("bleach", 0.8, (10, 0, 20, 10)),
        Symbol("do_not_bleach", 0.7, (20, 0, 30, 10)),
        Symbol("iron_low", 0.9, (30, 0, 40, 10)),
    ]
    result = Result(symbols, [], [], [])
    assert result.care == {
        "washing": ["wash_30"],
        "bleaching": ["bleach", "do_not_bleach"],
        "drying": [],
        "ironing": ["iron_low"],
        "professional_care": [],
    }
    assert care_warnings(symbols) == ["care_conflict:bleaching", "care_missing:drying,professional_care"]
    assert care_warnings([]) == []
    care = result.to_dict()["care"]
    assert care["washing"][0]["id"] == "wash_30" and "30" in care["washing"][0]["meaning"]


def test_bundled_model_reads_offline(monkeypatch):
    from importlib.resources import files

    assets = files("carelabel_reader").joinpath("assets")
    if not assets.joinpath("symbols.onnx").is_file():
        pytest.skip("No bundled model in this checkout")

    def offline(*args, **kwargs):
        pytest.fail("Unexpected network access")

    monkeypatch.setattr(socket, "getaddrinfo", offline)
    monkeypatch.setattr(socket.socket, "connect", offline)
    result = Reader().read(Path(__file__).resolve().parents[1] / "examples/synthetic-tag.jpg")
    assert result.symbols and "ocr_only" not in result.warnings
    assert set(result.to_dict()["care"]) == {
        "washing",
        "bleaching",
        "drying",
        "ironing",
        "professional_care",
    }


def test_full_image_box_needs_high_confidence(tmp_path):
    def tensor(name, data):
        return numpy_helper.from_array(np.array([data], dtype=np.float32), name)

    def spec(name, dims):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, dims)

    # Query 1 fills the frame at 0.62, query 2 fills it at 0.95, query 3 is a normal symbol.
    boxes = tensor("dets", [[0.5, 0.5, 1.0, 1.0], [0.5, 0.5, 0.98, 0.98], [0.3, 0.3, 0.2, 0.2]])
    scores = tensor("labels", [[0.5, -9, 0], [-9, 3, 0], [4, -9, 0]])
    graph = helper.make_graph(
        [],
        "full",
        [spec("input", [1, 3, 32, 32])],
        [spec(t.name, t.dims) for t in (boxes, scores)],
        initializer=[boxes, scores],
    )
    onnx.save(
        helper.make_model(graph, ir_version=9, opset_imports=[helper.make_opsetid("", 17)]),
        tmp_path / "symbols.onnx",
    )
    (tmp_path / "symbols.json").write_text(json.dumps(metadata(["hand_wash", "bleach"], 32, 0.5)))
    symbols, warnings = Detector(tmp_path).detect(Image.new("RGB", (100, 80)))
    assert sorted(s.id for s in symbols) == ["bleach", "hand_wash"]
    x1, y1, x2, y2 = next(s for s in symbols if s.id == "bleach").box_xyxy
    assert (x2 - x1) * (y2 - y1) >= 0.9 * 100 * 80  # a confident full-frame box is kept
    assert "full_image_box_ignored" in warnings


def test_thin_lines_survive_shrinking_like_in_evaluation(tmp_path):
    from training.evaluate import Model

    fixture_detector(tmp_path)
    detector, scorer = Detector(tmp_path), Model(tmp_path)
    inputs = []

    class Spy:
        def __init__(self, session):
            self.session = session

        def run(self, names, feed):
            inputs.append(feed["input"])
            return self.session.run(names, feed)

    detector.session, scorer.session = Spy(detector.session), Spy(scorer.session)
    pixels = np.full((640, 640, 3), 255, np.uint8)
    pixels[:, 321:323] = 0  # two pixels wide, shrunk 20 times
    detector.detect(Image.fromarray(pixels))
    scorer.predict(Image.fromarray(pixels))
    np.testing.assert_allclose(inputs[0], inputs[1], atol=1e-5)
    middle = inputs[0][0, 0, 16]
    assert middle.min() < middle.max() - 0.1  # the line still darkens its column


def test_transparent_images_are_flattened_onto_white():
    from carelabel_reader.reader import upright_rgb

    # Transparent pixels hold black, as most editors save them. Dark print must stay visible.
    pixels = np.zeros((4, 4, 4), np.uint8)
    pixels[1, 1] = (0, 0, 0, 255)
    for image in (Image.fromarray(pixels, "RGBA"), Image.fromarray(pixels, "RGBA").convert("PA")):
        flat = np.asarray(upright_rgb(image))
        assert flat.shape == (4, 4, 3)
        assert flat[0, 0].tolist() == [255, 255, 255] and flat[1, 1].tolist() == [0, 0, 0]
    opaque = Image.new("RGB", (4, 4), (10, 20, 30))
    assert np.asarray(upright_rgb(opaque))[0, 0].tolist() == [10, 20, 30]


def test_reader_can_be_shared_across_threads(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    fixture_detector(tmp_path)
    examples = Path(__file__).resolve().parents[1] / "examples"
    paths = [examples / "composition.png", examples / "synthetic-tag.jpg"]
    expected = [Reader(tmp_path).read(path).to_dict() for path in paths] * 4
    inputs = paths * 4

    shared = Reader(tmp_path)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = [result.to_dict() for result in pool.map(shared.read, inputs)]
    assert results == expected


def test_rotated_photos_are_read_upright_in_input_coordinates():
    from importlib.resources import files

    from carelabel_reader.reader import unrotate_box

    orig = Image.new("RGB", (720, 540), "white")
    target = (53, 110, 197, 263)
    orig.paste("black", target)
    for to_rot, fix in (
        (Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_270),
        (Image.Transpose.ROTATE_180, Image.Transpose.ROTATE_180),
        (Image.Transpose.ROTATE_270, Image.Transpose.ROTATE_90),
    ):
        rotated = orig.transpose(to_rot)
        expected_box = Image.eval(rotated.convert("L"), lambda v: 255 - v).getbbox()
        assert unrotate_box(target, fix, rotated.size) == expected_box

    examples = Path(__file__).resolve().parents[1] / "examples"
    ocr_reader = Reader(ocr_only=True)
    comp = Image.open(examples / "composition.png")
    for angle in (
        Image.Transpose.ROTATE_90,
        Image.Transpose.ROTATE_180,
        Image.Transpose.ROTATE_270,
    ):
        rotated = comp.transpose(angle)
        result = ocr_reader.read(rotated)
        assert [(f.section, f.fiber, f.percent) for f in result.composition] == [
            ("shell", "cotton", 80.0),
            ("shell", "polyester", 20.0),
            ("lining", "cotton", 100.0),
        ]
        for line in result.lines:
            x1, y1, x2, y2 = line.box_xyxy
            assert 0 <= x1 < x2 <= rotated.width and 0 <= y1 < y2 <= rotated.height

    if files("carelabel_reader").joinpath("assets/symbols.onnx").is_file():
        full_reader = Reader()
        tag = Image.open(examples / "synthetic-tag.jpg")
        for angle in (
            Image.Transpose.ROTATE_90,
            Image.Transpose.ROTATE_180,
            Image.Transpose.ROTATE_270,
        ):
            rotated = tag.transpose(angle)
            result = full_reader.read(rotated)
            assert [s for group in result.care.values() for s in group] == [
                "wash_30",
                "bleach",
                "tumble_dry",
                "iron_low",
                "dry_clean",
            ]
            for symbol in result.symbols:
                x1, y1, x2, y2 = symbol.box_xyxy
                assert 0 <= x1 < x2 <= rotated.width and 0 <= y1 < y2 <= rotated.height
