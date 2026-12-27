"""Build train/valid COCO folders from a Roboflow COCO zip or synthetic smoke data."""

import argparse
import hashlib
import io
import json
import math
import random
import re
import tempfile
import zipfile
from collections import Counter, defaultdict
from itertools import chain
from pathlib import Path, PurePosixPath

from PIL import Image, ImageOps

if __package__:
    from .synthetic import GROUPS, generate, generate_targeted
else:
    from synthetic import GROUPS, generate, generate_targeted

CANONICAL = [item for group in GROUPS for item in group] + ["dry_method"]
ALIASES = {
    **{name.replace("_", ""): name for name in CANONICAL},
    **{f"{n}c": f"wash_{n}" for n in (30, 40, 50, 60, 90)},
}


def label(value):
    key = re.sub("[^a-z0-9]", "", value.lower())
    if key not in ALIASES:
        raise ValueError(
            f"Unrecognized symbol {value!r}. Review annotations and update ALIASES explicitly."
        )
    return ALIASES[key]


FIXES = Path(__file__).with_name("label_fixes.json")
_EXTENSION = re.compile(r"_(?:jpe?g|png|webp|bmp|gif|tiff?|heic)$", re.IGNORECASE)


def image_key(name: str) -> str:
    """Match an original upload name to its Roboflow export name.

    "Shot 03.08.png" is exported as "Shot-03-08_png.rf.<hash>.jpg". Both become "shot0308".
    """
    stem = PurePosixPath(name).name
    if ".rf." in stem:
        stem = _EXTENSION.sub("", stem.split(".rf.")[0])
    else:
        stem = stem.rsplit(".", 1)[0]
    return re.sub("[^a-z0-9]", "", stem.lower())


def own_tag(name: str) -> str:
    """The garment tag a photo shows. Photos of one tag must never be split between train and test.

    tools/pack_photos.py names photos own-<tag>-<number>.jpg. Any other name counts as its own tag.
    """
    stem = PurePosixPath(name).name
    stem = _EXTENSION.sub("", stem.split(".rf.")[0]) if ".rf." in stem else stem.rsplit(".", 1)[0]
    match = re.fullmatch(r"own[-_ ](.+)[-_ ]\d+", stem.lower())
    return re.sub("[^a-z0-9]", "", match[1] if match else stem.lower())


def reserved_for_test(tag: str, share=0.2) -> bool:
    """Decide from the tag name alone, so adding photos later never moves a test tag into training."""
    digest = hashlib.sha256(f"carelabel-own-test:{tag}".encode()).digest()
    return int.from_bytes(digest[:8], "big") < share * 2**64


def own_images(path, test, skipped=None):
    """Your own labeled photos: the reserved test tags, or all the others."""
    for file, _, image, boxes in source_images(path, None, skipped, every_split=True):
        tag = own_tag(file)
        if reserved_for_test(tag) == test:
            yield file, f"own:{tag}", image, boxes


def _overlap(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    w = min(ax + aw, bx + bw) - max(ax, bx)
    h = min(ay + ah, by + bh) - max(ay, by)
    common = max(0, w) * max(0, h)
    return common / (aw * ah + bw * bh - common)


class LabelFixes:
    """Reviewed corrections for known bad source boxes, matched by image name, class and position."""

    def __init__(self, path=FIXES):
        doc = json.loads(Path(path).read_text(encoding="utf-8")) if path else {}
        self.entries = doc.get("fixes", [])
        self.rotations = {}
        for item in doc.get("rotations", []):
            if item["rotate"] not in ("clockwise", "counterclockwise"):
                raise ValueError(f"Invalid rotation: {item}")
            self.rotations[(image_key(item["image"]), tuple(item["size"]))] = item["rotate"]
        self.rotated = 0
        self.by_key = defaultdict(list)
        for index, fix in enumerate(self.entries):
            if fix["action"] not in ("drop", "relabel") or (fix["action"] == "relabel") != ("to" in fix):
                raise ValueError(f"Invalid label fix {index}: {fix}")
            label(fix["label"])
            if "to" in fix:
                label(fix["to"])
            self.by_key[image_key(fix["image"])].append(index)
        self.used = set()
        self.dropped = 0
        self.relabelled = 0

    def apply(self, file, boxes):
        """boxes: (canonical name, x, y, w, h) in pixels. Unmatched boxes pass through."""
        candidates = self.by_key.get(image_key(file), [])
        if not candidates:
            return boxes
        result = []
        for name, *box in boxes:
            match = next(
                (
                    i
                    for i in candidates
                    if label(self.entries[i]["label"]) == name
                    and _overlap(box, self.entries[i]["box"]) >= 0.9
                ),
                None,
            )
            if match is None:
                result.append((name, *box))
                continue
            self.used.add(match)
            fix = self.entries[match]
            if fix["action"] == "drop":
                self.dropped += 1
            else:
                self.relabelled += 1
                result.append((label(fix["to"]), *box))
        return result

    def rotation(self, file, expected):
        return self.rotations.get((image_key(file), tuple(expected)))

    def report(self):
        unused = [
            i
            for i in range(len(self.entries))
            if i not in self.used and self.entries[i].get("split") != "test"
        ]
        return {
            "reviewed": len(self.entries),
            "dropped": self.dropped,
            "relabelled": self.relabelled,
            "unmatched": [self.entries[i]["image"] for i in unused],
            "rotated": self.rotated,
        }


_TURN = {
    "clockwise": Image.Transpose.ROTATE_270,
    "counterclockwise": Image.Transpose.ROTATE_90,
}


def upright(im, expected, rotate=None):
    """Return RGB pixels in the frame the boxes were drawn in, or None if no frame matches.

    Roboflow records the EXIF-rotated size and draws boxes on the rotated image. A file can
    still carry its rotation as an EXIF tag, so try the rotated frame first, then the raw one.
    Some files lost the tag; `rotate` is the reviewed direction for those.
    """
    rotated = ImageOps.exif_transpose(im)
    frames = [rotated, im]
    if rotate is not None:
        frames.append(im.transpose(_TURN[rotate]))
    for frame in frames:
        if frame.size == expected:
            return frame.convert("RGB")
    return None


def source_images(path, fixes=None, skipped=None, every_split=False):
    """Read known image and annotation members only. Never extract archive paths.

    Images whose pixels cannot match their annotations are left out and added to `skipped`.
    A folder named test is ignored unless `every_split` is set.
    """
    skipped = [] if skipped is None else skipped
    with zipfile.ZipFile(path) as archive:
        entries = archive.infolist()
        if len(entries) > 50000 or sum(x.file_size for x in entries) > 12_000_000_000:
            raise ValueError("Archive exceeds supported input size")
        if len(set(archive.namelist())) != len(entries):
            raise ValueError("Duplicate archive paths")
        for info in entries:
            fn = PurePosixPath(info.filename)
            if fn.is_absolute() or ".." in fn.parts or "\\" in info.filename:
                raise ValueError("Unsafe archive path")
        docs = [
            PurePosixPath(x.filename)
            for x in entries
            if x.filename.endswith(".json")
            and (every_split or "test" not in PurePosixPath(x.filename.lower()).parts)
            and (
                x.filename.endswith("_annotations.coco.json")
                or PurePosixPath(x.filename).name == "annotations.json"
            )
        ]
        if not docs:
            raise ValueError(
                "Expected _annotations.coco.json with images next to it. Export COCO object detection."
            )
        for doc in sorted(docs, key=str):
            if archive.getinfo(str(doc)).file_size > 100_000_000:
                raise ValueError("Annotation file too large")
            info = json.loads(archive.read(str(doc)))
            categories = {x["id"]: x["name"] for x in info["categories"]}
            ids = {x["id"] for x in info["images"]}
            if len(categories) != len(info["categories"]) or len(ids) != len(info["images"]):
                raise ValueError("Duplicate image/category ID")
            annotations = defaultdict(list)
            for ann in info["annotations"]:
                if ann["image_id"] not in ids or ann.get("iscrowd", 0):
                    raise ValueError("Orphaned or crowd annotation")
                annotations[ann["image_id"]].append(
                    (label(categories[ann["category_id"]]), *ann["bbox"])
                )
            for item in info["images"]:
                file = doc.parent / item["file_name"]
                member = archive.getinfo(str(file))
                if member.file_size > 40_000_000:
                    skipped.append({"image": str(file), "reason": "file over 40 MB"})
                    continue
                expected = (item["width"], item["height"])
                with Image.open(io.BytesIO(archive.read(member))) as im:
                    if im.width * im.height > 36_000_000:
                        skipped.append({"image": str(file), "reason": f"over 36 megapixels: {im.size}"})
                        continue
                    turn = fixes.rotation(str(file), expected) if fixes is not None else None
                    if (
                        turn is not None
                        and im.size == expected[::-1]
                        and ImageOps.exif_transpose(im).size != expected
                    ):
                        fixes.rotated += 1
                    rgb = upright(im, expected, turn)
                    if rgb is None:
                        skipped.append(
                            {
                                "image": str(file),
                                "reason": f"pixels {im.size} do not match annotations {expected}",
                            }
                        )
                        continue
                # Roboflow augmentation suffixes vary, while the source basename is shared.
                origin = file.stem.split(".rf.")[0]
                key = str(item.get("garment_id", origin))
                boxes = annotations[item["id"]]
                if fixes is not None:
                    boxes = fixes.apply(str(file), boxes)
                yield str(file), key, rgb, boxes


def clean_boxes(boxes, image):
    result = []
    for name, x, y, w, h in boxes:
        if not all(math.isfinite(v) for v in (x, y, w, h)) or min(w, h) <= 0:
            raise ValueError("Invalid box")
        if x < -1 or y < -1 or x + w > image.width + 1 or y + h > image.height + 1:
            raise ValueError(f"Box exceeds image bounds: {(x, y, w, h)}")
        l, t = max(0, x), max(0, y)
        w, h = min(x + w, image.width) - l, min(y + h, image.height) - t
        if min(w, h) < 1:
            raise ValueError("Empty box")
        result.append((name, l, t, w, h))
    return sorted(set(result))


def split_groups(rows, seed):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["group"]].append(row)
    keys = sorted(grouped)
    random.Random(seed).shuffle(keys)
    remaining = Counter(n for row in rows for n, *_ in row["boxes"])
    validation = set()
    group_counts = {key: Counter(n for row in grouped[key] for n, *_ in row["boxes"]) for key in keys}
    missing = set(remaining)
    goal = max(1, round(0.2 * len(keys)))
    # Cover rare labels in validation while keeping at least one example of each in train.
    while missing and len(validation) < goal:
        candidates = [
            key
            for key in keys
            if key not in validation
            and missing.intersection(group_counts[key])
            and all(remaining[k] > v for k, v in group_counts[key].items())
        ]
        if not candidates:
            break
        key = max(
            candidates,
            key=lambda key: sum(
                1 / remaining[k] for k in sorted(missing.intersection(group_counts[key]))
            ),
        )
        validation.add(key)
        remaining.subtract(group_counts[key])
        missing.difference_update(group_counts[key])
    for key in keys:
        if len(validation) >= goal:
            break
        counts = group_counts[key]
        if (
            key in validation
            or any(remaining[k] <= v for k, v in counts.items())
            or (not validation and not counts)
        ):
            continue
        validation.add(key)
        remaining.subtract(counts)
    if not validation:
        raise ValueError(
            "Need more distinct annotated garments to create a validation split with training support"
        )
    for row in rows:
        row["split"] = "valid" if row["group"] in validation else "train"


def merge_boxes(kept, other, same=0.5):
    """Combine two annotations of identical pixels, or return None if they disagree.

    Overlapping boxes (IoU >= `same`) of one class are the same symbol, and the first copy's box is
    kept. A box only one copy has is added: annotators of duplicate uploads often miss one. An
    overlapping box with another class is a real disagreement.
    """
    merged = list(kept)
    for name, *box in other:
        overlaps = [k for k in kept if _overlap(box, k[1:]) >= same]
        if any(k[0] != name for k in overlaps):
            return None
        if not overlaps:
            merged.append((name, *box))
    return merged


def shrink(image, boxes, max_side):
    """Cap the longest side so decoding stays cheap. The trainer resizes to 640 pixels anyway."""
    scale = max_side / max(image.size)
    if scale >= 1:
        return image, boxes
    size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
    image = image.resize(size, Image.Resampling.LANCZOS)
    limits = (size[0], size[1], size[0], size[1])
    boxes = [(name, *(min(v * scale, m) for v, m in zip(box, limits))) for name, *box in boxes]
    return image, clean_boxes(boxes, image)


def _digest(image):
    return hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()


def build(output, archive=None, count=48, seed=42, fixes=FIXES, max_side=1280, targeted=0, own=None):
    """Write to a fresh directory. Keep any external final test separate.

    `targeted` adds that many drawn labels to the training split only, so validation stays all real
    and two datasets that differ only in `targeted` share the same validation images.
    `own` is a COCO ZIP of your own photos. Its reserved test tags are left out completely.
    """
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Use a new prepared dataset directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        root = Path(scratch)
        synthetic = archive is None
        skipped = []
        if synthetic:
            if count < 16:
                raise ValueError("Generate at least 16 examples")
            stream = (
                (f"synthetic_{i}", str(i), image, boxes)
                for i, (image, boxes) in enumerate(generate(count, seed))
            )
        else:
            corrections = LabelFixes(fixes)
            stream = source_images(archive, corrections, skipped)
        reserved = set()
        if own:
            for _, _, image, _ in own_images(own, True):
                reserved.add(_digest(shrink(image, [], max_side)[0]))
            stream = chain(stream, own_images(own, False, skipped))
        rows, seen = [], {}
        by_digest = {}
        duplicates = 0
        conflicts = {}
        for src, group, image, boxes in stream:
            try:
                boxes = clean_boxes(boxes, image)
            except ValueError as error:
                if synthetic:
                    raise
                skipped.append({"image": src, "reason": str(error)})
                continue
            image, boxes = shrink(image, boxes, max_side)
            digest = _digest(image)
            if digest in reserved:
                skipped.append({"image": src, "reason": "same pixels as a photo reserved for testing"})
                continue
            if digest in seen:
                merged = merge_boxes(seen[digest], boxes)
                if merged is None:
                    if synthetic:
                        raise ValueError(f"Conflicting annotations for duplicate {src}")
                    # Identical pixels, contradictory classes: no copy can be trusted.
                    conflicts.setdefault(digest, []).append(src)
                else:
                    seen[digest] = merged
                    by_digest[digest]["boxes"] = merged
                duplicates += 1
                continue
            seen[digest] = boxes
            mine = group.startswith("own:")
            filename = f"{len(rows) + 1:06d}{'own' if mine else ''}.jpg"
            image.save(root / filename, quality=97, subsampling=0)
            row = {
                "source": src,
                "group": group,
                "file_name": filename,
                "sha256": digest,
                "boxes": boxes,
                "width": image.width,
                "height": image.height,
            }
            rows.append(row)
            by_digest[digest] = row
        for row in rows:
            if row["sha256"] in conflicts:
                (root / row["file_name"]).unlink()
                names = [row["source"], *conflicts[row["sha256"]]]
                skipped.append(
                    {"image": row["source"], "reason": f"same pixels as {names[1:]} but different boxes"}
                )
        rows = [row for row in rows if row["sha256"] not in conflicts]
        split_groups(rows, seed)
        real_classes = {n for row in rows for n, *_ in row["boxes"]}
        for i, (image, boxes) in enumerate(generate_targeted(targeted, seed)):
            # A class without real photos cannot be validated, so leave it out of the model.
            if any(n not in real_classes for n, *_ in boxes):
                continue
            filename = f"{len(rows) + 1:06d}t.jpg"
            image.save(root / filename, quality=92)
            digest = _digest(image)
            rows.append(
                {
                    "source": f"targeted_{i}",
                    "group": f"targeted_{i}",
                    "file_name": filename,
                    "sha256": digest,
                    "boxes": clean_boxes(boxes, image),
                    "width": image.width,
                    "height": image.height,
                    "split": "train",
                }
            )
        used = {n for row in rows for n, *_ in row["boxes"]}
        names = [n for n in CANONICAL if n in used]
        cats = [{"id": i, "name": n, "supercategory": "care"} for i, n in enumerate(names, 1)]
        report = {
            "source": "synthetic" if synthetic else Path(archive).name,
            "seed": seed,
            "duplicates_removed": duplicates,
            "max_side": max_side,
            "test": "excluded",
            "targeted": sum(row["source"].startswith("targeted_") for row in rows),
            "splits": {},
        }
        if own:
            mine = [row for row in rows if row["group"].startswith("own:")]
            report["own"] = {
                "photos": len(mine),
                "tags": len({row["group"] for row in mine}),
                "in_validation": sum(row["split"] == "valid" for row in mine),
                "reserved_for_test": len(reserved),
            }
        if not synthetic:
            report["label_fixes"] = corrections.report()
            report["skipped_images"] = skipped
        for split in ["train", "valid"]:
            folder = root / split
            folder.mkdir()
            images, annotations, counts = [], [], Counter()
            for row in rows:
                if row["split"] != split:
                    continue
                filename = row["file_name"]
                (root / filename).rename(folder / filename)
                idx = len(images) + 1
                images.append(
                    {"id": idx, "file_name": filename, "width": row["width"], "height": row["height"]}
                )
                for name, x, y, w, h in row["boxes"]:
                    counts[name] += 1
                    annotations.append(
                        {
                            "id": len(annotations) + 1,
                            "image_id": idx,
                            "category_id": names.index(name) + 1,
                            "bbox": [x, y, w, h],
                            "area": w * h,
                            "iscrowd": 0,
                            "segmentation": [],
                        }
                    )
            doc = {
                "info": {"description": "Care symbols"},
                "licenses": [],
                "images": images,
                "annotations": annotations,
                "categories": cats,
            }
            (folder / "_annotations.coco.json").write_text(json.dumps(doc))
            report["splits"][split] = {
                "images": len(images),
                "boxes": len(annotations),
                "per_class": dict(counts),
                "absent": sorted(used - counts.keys()),
            }
        (root / "manifest.json").write_text(json.dumps(rows, indent=2))
        (root / "report.json").write_text(json.dumps(report, indent=2))
        root.rename(output)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive", type=Path)
    source.add_argument("--synthetic", type=int, metavar="COUNT")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--no-fixes", action="store_true", help="Import source labels without label_fixes.json"
    )
    p.add_argument("--max-side", type=int, default=1280, help="Shrink larger images to this size")
    p.add_argument("--targeted", type=int, default=0, help="Add drawn labels to the training split")
    p.add_argument("--own", type=Path, help="COCO ZIP of your own photos; test tags are left out")
    args = p.parse_args()
    fixes = None if args.no_fixes else FIXES
    report = build(
        args.output,
        args.archive,
        args.synthetic,
        args.seed,
        fixes,
        args.max_side,
        args.targeted,
        args.own,
    )
    print(json.dumps(report, indent=2))
    for item in report.get("skipped_images", []):
        print(f"Skipped {item['image']}: {item['reason']}")
    unmatched = report.get("label_fixes", {}).get("unmatched")
    if unmatched:
        print(
            f"Warning: {len(unmatched)} label fixes matched no box. The export may differ from the review."
        )
