"""Prepare your own label photos for Roboflow: upright, no location data, boxes already suggested.

    python tools/pack_photos.py ~/Pictures/labels

Put all photos of one garment tag in one subfolder. A photo outside a subfolder counts as its own tag.
Each call writes the new photos to data/own-photos/batch-NN with an _annotations.coco.json beside them.
Upload that folder to Roboflow, then correct the suggested boxes. Your originals are never changed.
"""

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from carelabel_reader.reader import upright_rgb
from training.prepare import CANONICAL, own_tag, reserved_for_test

PHOTOS = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif"}
MAX_SIDE = 2560


def slug(text):
    """A plain ASCII name that survives Roboflow. Other scripts keep a short hash to stay distinct."""
    plain = re.sub("[^a-z0-9]+", "-", text.lower()).strip("-")
    if text.isascii() and plain:
        return plain
    return f"{plain or 'tag'}-{hashlib.sha256(text.encode()).hexdigest()[:6]}"


def pixels_only(image):
    """Upright RGB without metadata. Pillow would otherwise copy comments into the saved JPEG."""
    rgb = upright_rgb(image)
    rgb.info.clear()
    return rgb


def open_photo(path):
    """Return upright RGB pixels without metadata. macOS converts iPhone HEIC files."""
    if path.suffix.lower() in (".heic", ".heif"):
        with tempfile.TemporaryDirectory() as folder:
            copy = Path(folder) / "photo.png"
            subprocess.run(
                ["sips", "-s", "format", "png", str(path), "--out", str(copy)],
                check=True,
                capture_output=True,
            )
            with Image.open(copy) as image:
                return pixels_only(image)
    with Image.open(path) as image:
        return pixels_only(image)


def pack(source, output, detect):
    """Write one new batch. detect(image) returns symbols with id and box_xyxy."""
    source, output = Path(source), Path(output)
    if not source.is_dir():
        raise NotADirectoryError(f"Not a folder: {source}")
    record = output / "packed.json"
    packed = json.loads(record.read_text(encoding="utf-8")) if record.is_file() else {}  # original SHA-256 -> new name
    used = Counter(own_tag(name) for name in packed.values())
    photos = sorted(
        p
        for p in source.rglob("*")
        if p.suffix.lower() in PHOTOS and not p.name.startswith(".") and output not in p.parents
    )
    batch = output / f"batch-{len(list(output.glob('batch-*'))) + 1:02d}"
    images, annotations, problems, known = [], [], [], 0
    for path in photos:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in packed:
            known += 1
            continue
        parts = path.relative_to(source).parts
        tag = slug("-".join(parts[:-1])) if len(parts) > 1 else slug(path.stem)
        try:
            image = open_photo(path)
        except (OSError, ValueError, Image.DecompressionBombError, subprocess.CalledProcessError) as error:
            problems.append(f"{path.name}: could not be opened ({type(error).__name__})")
            continue
        image.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
        if min(image.size) < 480:
            problems.append(f"{path.name}: small ({image.width} x {image.height}), packed anyway")
        key = own_tag(f"own-{tag}-1.jpg")
        used[key] += 1
        name = f"own-{tag}-{used[key]}.jpg"
        batch.mkdir(parents=True, exist_ok=True)
        image.save(batch / name, quality=95, subsampling=0)
        packed[digest] = name
        images.append(
            {"id": len(images) + 1, "file_name": name, "width": image.width, "height": image.height}
        )
        for symbol in detect(image):
            x1, y1, x2, y2 = symbol.box_xyxy
            annotations.append(
                {
                    "id": len(annotations) + 1,
                    "image_id": len(images),
                    "category_id": CANONICAL.index(symbol.id) + 1,
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "area": (x2 - x1) * (y2 - y1),
                    "iscrowd": 0,
                    "segmentation": [],
                }
            )
    if images:
        doc = {
            "info": {"description": "Suggested boxes. Check every one."},
            "licenses": [],
            "images": images,
            "annotations": annotations,
            "categories": [
                {"id": i, "name": n, "supercategory": "care"} for i, n in enumerate(CANONICAL, 1)
            ],
        }
        (batch / "_annotations.coco.json").write_text(json.dumps(doc))
        record.write_text(json.dumps(packed, indent=1) + "\n")
    tags = {own_tag(name) for name in packed.values()}
    return {
        "batch": str(batch) if images else None,
        "new_photos": len(images),
        "already_packed": known,
        "suggested": Counter(CANONICAL[a["category_id"] - 1] for a in annotations),
        "tags": len(tags),
        "test_tags": sum(map(reserved_for_test, tags)),
        "problems": problems,
    }


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("photos", type=Path, help="Folder with your photos")
    p.add_argument("--output", type=Path, default=ROOT / "data/own-photos")
    p.add_argument("--threshold", type=float, default=0.3, help="Lower values suggest more boxes")
    args = p.parse_args(argv)
    from carelabel_reader.detector import Detector

    detector = Detector(ROOT / "src/carelabel_reader/assets", args.threshold)
    report = pack(args.photos, args.output, lambda image: detector.detect(image)[0])
    print(f"{report['new_photos']} new photos, {report['already_packed']} already packed earlier")
    for problem in report["problems"]:
        print("  Note:", problem)
    if report["suggested"]:
        print("Suggested boxes:", ", ".join(f"{n} {c}" for n, c in report["suggested"].most_common()))
    print(f"So far: {report['tags']} tags, of which {report['test_tags']} are reserved for testing")
    if report["batch"]:
        print(f"Upload this folder to Roboflow and check every box:\n  {report['batch']}")


if __name__ == "__main__":
    main()
