import json

import pytest
from PIL import Image, ImageChops

from training.preview import preview


def test_preview_deterministic_with_negatives(tmp_path):
    root = tmp_path / "train"
    root.mkdir()
    photos = [{"id": i, "file_name": f"{i}.jpg"} for i in (8, 20)]
    for item in photos:
        Image.new("RGB", (200, 100), "white").save(root / item["file_name"])
    coco = {
        "categories": [{"id": 14, "name": "do_not_wash"}],
        "images": photos,
        "annotations": [{"image_id": 8, "category_id": 14, "bbox": [40, 10, 80, 60]}],
    }
    (root / "_annotations.coco.json").write_text(json.dumps(coco))
    photo = preview(tmp_path, tmp_path / "nested" / "first.jpg")
    assert preview(tmp_path, tmp_path / "second.jpg").read_bytes() == photo.read_bytes()
    with Image.open(photo) as image:
        assert image.format == "JPEG"
        # The saturated blue outline should appear over the white test photo.
        red, _, blue = image.crop((0, 180, image.width, 320)).split()
        assert ImageChops.subtract(blue, red).getextrema()[1] > 100
    with pytest.raises(ValueError, match="positive"):
        preview(tmp_path, photo, count=0)
    with pytest.raises(ValueError, match="outside"):
        photos[0]["file_name"] = "../outside.jpg"
        (root / "_annotations.coco.json").write_text(json.dumps(coco))
        preview(tmp_path, photo)
