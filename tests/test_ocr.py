"""CPU inference on local model assets and a synthetic English label."""

import socket
from types import SimpleNamespace

import pytest
from PIL import Image, ImageDraw, ImageFont

from carelabel_reader import ocr


def test_first_scan_and_reuse_without_network(monkeypatch, tmp_path):
    def offline(*args, **kwargs):
        pytest.fail("OCR attempted network access")

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setattr(socket, "getaddrinfo", offline)
    monkeypatch.setattr(socket.socket, "connect", offline)
    monkeypatch.setattr(socket.socket, "connect_ex", offline)
    engine = ocr.OCR()
    image = Image.new("RGB", (750, 480), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=56)
    expected = ["SHELL", "80% COTTON", "20% POLYESTER", "LINING", "100% COTTON"]
    for index, text in enumerate(expected):
        draw.text((36, 15 + index * 90), text, font=font, fill="black")
    lines = engine.read(image)
    assert [line.text.replace(" ", "").upper() for line in lines] == [
        text.replace(" ", "") for text in expected
    ]
    for line in lines:
        x1, y1, x2, y2 = line.box_xyxy
        assert 0 <= x1 < x2 <= image.width and 0 <= y1 < y2 <= image.height
        assert 0 < line.score <= 1
    assert engine.read(Image.new("RGB", (320, 240), "white")) == []


def test_reader_looks_inside_the_tub(monkeypatch):
    from carelabel_reader import Reader
    from carelabel_reader.types import Symbol

    image = Image.new("RGB", (400, 400), "white")
    draw = ImageDraw.Draw(image)
    draw.line([(100, 100), (120, 240), (280, 240), (300, 100)], fill="black", width=6)
    draw.text((165, 130), "50", font=ImageFont.load_default(size=60), fill="black")
    reader = Reader(ocr_only=True)
    assert any("50" in text for text, _ in reader.ocr.read_crop(image, (124, 128, 276, 201)))
    assert reader.ocr.read_crop(image, (100, 100, 104, 200)) == []
    # Reading a crop must not switch off text search for the next photo.
    assert any("50" in line.text for line in reader.ocr.read(image))

    class Detects90:
        def detect(self, image):
            return [Symbol("wash_90", 0.7, (100, 100, 300, 240))], []

    reader.detector = Detects90()
    monkeypatch.setattr(reader.ocr, "read", lambda image: [])  # the full-photo search found nothing
    result = reader.read(image)
    assert result.symbols[0].id == "wash_unknown"
    assert "wash_temperature_conflict:90:50" in result.warnings


def test_reader_accepts_95_inside_wash_90_tub(monkeypatch):
    from carelabel_reader import Reader
    from carelabel_reader.types import Symbol

    image = Image.new("RGB", (400, 400), "white")
    draw = ImageDraw.Draw(image)
    draw.line([(100, 100), (120, 240), (280, 240), (300, 100)], fill="black", width=6)
    draw.text((165, 130), "95", font=ImageFont.load_default(size=60), fill="black")
    reader = Reader(ocr_only=True)

    class Detects90:
        def detect(self, image):
            return [Symbol("wash_90", 0.7, (100, 100, 300, 240))], []

    reader.detector = Detects90()
    monkeypatch.setattr(reader.ocr, "read", lambda image: [])
    result = reader.read(image)
    assert result.symbols[0].id == "wash_90"
    assert not any(w.startswith("wash_temperature_conflict") for w in result.warnings)


def test_missing_ocr_asset(monkeypatch, tmp_path):
    monkeypatch.setattr(ocr, "files", lambda _: tmp_path)
    with pytest.raises(FileNotFoundError, match="rapidocr"):
        ocr.OCR()


def test_fragment_order_and_clipping():
    engine = object.__new__(ocr.OCR)
    engine._engine = lambda image: SimpleNamespace(
        boxes=[
            [[0, 70], [95, 69], [95, 99], [0, 102]],
            [[50, 10], [121, 12], [122, 45], [50, 43]],
            [[-1, 22], [42, 22], [42, 54], [-1, 54]],
            [[2, 4]] * 4,
        ],
        txts=(" LINING ", "COTTON", "80%", "x"),
        scores=(0.85, 0.95, 0.9, 0.5),
    )
    lines = engine.read(Image.new("RGB", (120, 100)))
    assert [line.text for line in lines] == ["80%", "COTTON", "LINING"]
    assert lines[0].box_xyxy == (0, 22, 42, 54)
    assert lines[1].box_xyxy == (50, 10, 120, 45)
    assert lines[2].box_xyxy == (0, 69, 95, 100)
