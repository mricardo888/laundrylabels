"""Score exported detectors on one split of a COCO export, the same way for every model.

The test split is never used for training or model selection, so it is the fair place to compare runs:

    python training/evaluate.py --archive source.zip --split test \\
        --model run2=/content/drive/MyDrive/CareLabel/run2/carelabel-model.zip --model run3=...

Images are read exactly as for training: turned upright, with the reviewed label fixes applied.
--data scores a prepared folder's validation images instead of an archive, and --web scores a ZIP of
separate photos whose symbols are listed but have no boxes (web-photos.json: {"photos": {name: [class]}}).
--own scores the reserved test tags in a COCO ZIP of your own photos, which prepare.py never trains on.
mAP needs torchmetrics (installed with the training requirements); the threshold counts do not.
"""

from __future__ import annotations

import argparse
import io
import json
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image, ImageOps

if __package__:
    from .prepare import FIXES, LabelFixes, _overlap, clean_boxes, label, own_images, upright
else:
    from prepare import FIXES, LabelFixes, _overlap, clean_boxes, label, own_images, upright


def load_split(archive: Path, split: str, fixes: LabelFixes | None):
    """Yield (name, RGB image, [(canonical class, x, y, w, h)]) and report skipped images."""
    skipped = []
    with zipfile.ZipFile(archive) as z:
        docs = [
            n
            for n in z.namelist()
            if PurePosixPath(n).parts[:1] == (split,) and n.endswith(".coco.json")
        ]
        if len(docs) != 1:
            raise ValueError(f"Expected one annotation file in {split}/, found {docs}")
        doc = json.loads(z.read(docs[0]))
        names = {c["id"]: c["name"] for c in doc["categories"]}
        boxes = {}
        for ann in doc["annotations"]:
            boxes.setdefault(ann["image_id"], []).append(
                (label(names[ann["category_id"]]), *ann["bbox"])
            )
        items = []
        for item in doc["images"]:
            file = str(PurePosixPath(docs[0]).parent / item["file_name"])
            expected = (item["width"], item["height"])
            with Image.open(io.BytesIO(z.read(file))) as im:
                turn = fixes.rotation(file, expected) if fixes else None
                rgb = upright(im, expected, turn)
            if rgb is None:
                skipped.append(file)
                continue
            found = boxes.get(item["id"], [])
            if fixes:
                found = fixes.apply(file, found)
            try:
                found = clean_boxes(found, rgb)
            except ValueError:
                skipped.append(file)
                continue
            items.append((file, rgb, found))
    return items, skipped


def load_prepared(folder: Path):
    """The same triples as load_split, from one split written by prepare.py."""
    doc = json.loads((folder / "_annotations.coco.json").read_text(encoding="utf-8"))
    names = {c["id"]: c["name"] for c in doc["categories"]}
    boxes = {}
    for ann in doc["annotations"]:
        boxes.setdefault(ann["image_id"], []).append((names[ann["category_id"]], *ann["bbox"]))
    items = []
    for item in doc["images"]:
        with Image.open(folder / item["file_name"]) as im:
            items.append((item["file_name"], im.convert("RGB"), boxes.get(item["id"], [])))
    return items


def load_web(path: Path):
    """Return [(name, RGB image, [expected class])] from a web photo ZIP."""
    with zipfile.ZipFile(path) as z:
        photos = json.loads(z.read("web-photos.json"))["photos"]
        items = []
        for name, expected in sorted(photos.items()):
            with Image.open(io.BytesIO(z.read(name))) as im:
                items.append((name, ImageOps.exif_transpose(im).convert("RGB"), expected))
    return items


def web_counts(threshold, items, predictions):
    """Compare symbol lists per photo. Without boxes, a wrong class and a false detection look alike."""
    tally = Counter()
    for (_, _, expected), pred in zip(items, predictions):
        want, got = Counter(expected), Counter(p[0] for p in pred if p[1] >= threshold)
        correct = (want & got).total()
        tally.update(symbols=want.total(), correct=correct, wrong_or_false=got.total() - correct)
        tally["wrong_temperature"] += sum(n for c, n in (got - want).items() if c.startswith("wash_"))
    return {k: tally[k] for k in ("symbols", "correct", "wrong_or_false", "wrong_temperature")}


def load_own(path: Path):
    """The same triples as load_split, for the reserved test tags among your own photos."""
    return [(file, rgb, clean_boxes(boxes, rgb)) for file, _, rgb, boxes in own_images(path, True)]


def own_counts(threshold, items, predictions):
    truth = [boxes for _, _, boxes in items]
    names = [(file, None, [box[0] for box in boxes]) for file, _, boxes in items]
    temperatures = web_counts(threshold, names, predictions)["wrong_temperature"]
    return {
        "photos": len(items),
        "symbols": sum(map(len, truth)),
        **counts_at(threshold, truth, predictions),
        "wrong_temperature": temperatures,
    }


class Model:
    """Run an exported symbols.onnx the way the reader does, without installing the reader."""

    def __init__(self, path: Path):
        import onnxruntime as ort

        path = Path(path)
        if path.suffix == ".zip":
            with zipfile.ZipFile(path) as z:
                meta, graph = json.loads(z.read("symbols.json")), z.read("symbols.onnx")
        else:
            meta, graph = (
                json.loads((path / "symbols.json").read_text(encoding="utf-8")),
                (path / "symbols.onnx").read_bytes(),
            )
        self.classes, self.size = meta["classes"], int(meta["size"])
        self.mean, self.std = np.asarray(meta["mean"], np.float32), np.asarray(meta["std"], np.float32)
        self.session = ort.InferenceSession(graph, providers=["CPUExecutionProvider"])

    def predict(self, image: Image.Image, floor=0.01):
        """Return [(class, score, x1, y1, x2, y2)] in pixels, one best class per query."""
        x = np.asarray(image.resize((self.size, self.size), Image.Resampling.BILINEAR), np.float32) / 255
        x = ((x - self.mean) / self.std).transpose(2, 0, 1)[None]
        boxes, logits = self.session.run(["dets", "labels"], {"input": x})
        scores = 1 / (1 + np.exp(-np.clip(logits[0, :, :-1], -80, 80)))
        best = scores.argmax(1)
        out = []
        w, h = image.size
        for (cx, cy, bw, bh), c, row in zip(boxes[0], best, scores):
            if row[c] >= floor:
                x1, y1, x2, y2 = np.clip([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 0, 1)
                out.append((self.classes[c], float(row[c]), x1 * w, y1 * h, x2 * w, y2 * h))
        return out


def counts_at(threshold, truth, predictions):
    """Greedy one-to-one matching at IoU >= 0.5: correct, wrong class, missed, extra."""
    tally = Counter()
    for gt, pred in zip(truth, predictions):
        kept = sorted((p for p in pred if p[1] >= threshold), key=lambda p: -p[1])
        free = list(range(len(gt)))
        for name, _score, *box in kept:
            xywh = (box[0], box[1], box[2] - box[0], box[3] - box[1])
            match = max(free, key=lambda i: _overlap(gt[i][1:], xywh), default=None)
            if match is not None and _overlap(gt[match][1:], xywh) >= 0.5:
                free.remove(match)
                tally["correct" if gt[match][0] == name else "wrong_class"] += 1
            else:
                tally["extra"] += 1
        tally["missed"] += len(free)
    total = sum(len(g) for g in truth)
    found = tally["correct"] + tally["wrong_class"] + tally["extra"]
    return {
        **{k: tally[k] for k in ("correct", "wrong_class", "missed", "extra")},
        "recall": round(tally["correct"] / total, 3) if total else None,
        "precision": round(tally["correct"] / found, 3) if found else None,
    }


def mean_ap(classes, truth, predictions):
    try:
        import torch
        from torchmetrics.detection import MeanAveragePrecision
    except ImportError:
        return None
    index = {c: i for i, c in enumerate(classes)}
    metric = MeanAveragePrecision(iou_type="bbox", class_metrics=True)

    def tensors(rows, scored):
        boxes = [[x, y, x + w, y + h] for _, x, y, w, h in rows] if not scored else [r[2:] for r in rows]
        result = {
            "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor([index[r[0]] for r in rows], dtype=torch.int64),
        }
        if scored:
            result["scores"] = torch.tensor([r[1] for r in rows], dtype=torch.float32)
        return result

    for gt, pred in zip(truth, predictions):
        metric.update([tensors(pred, True)], [tensors([g for g in gt if g[0] in index], False)])
    r = metric.compute()
    per_class = {classes[int(i)]: round(float(v), 3) for i, v in zip(r["classes"], r["map_per_class"])}
    return {
        "mAP_50": round(float(r["map_50"]), 3),
        "mAP_50_95": round(float(r["map"]), 3),
        "per_class": per_class,
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive", type=Path)
    source.add_argument("--data", type=Path, help="Prepared dataset; scores its valid split")
    p.add_argument("--web", type=Path, help="Also score this ZIP of web photos")
    p.add_argument("--own", type=Path, help="Also score the test tags in this ZIP of your own photos")
    p.add_argument("--split", default="test")
    p.add_argument("--model", action="append", required=True, metavar="NAME=PATH")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--no-fixes", action="store_true")
    p.add_argument("--output", type=Path)
    args = p.parse_args(argv)
    if args.data:
        args.split = "valid"
        items, skipped = load_prepared(args.data / "valid"), []
    else:
        fixes = None if args.no_fixes else LabelFixes(FIXES)
        items, skipped = load_split(args.archive, args.split, fixes)
    web = load_web(args.web) if args.web else []
    own = load_own(args.own) if args.own else []
    truth = [boxes for _, _, boxes in items]
    print(
        f"{args.split}: {len(items)} images, {sum(map(len, truth))} boxes, {len(skipped)} skipped",
        flush=True,
    )
    results = {}
    for spec in args.model:
        name, _, path = spec.partition("=")
        model = Model(Path(path))
        predictions = [model.predict(image) for _, image, _ in items]
        results[name] = {"at_threshold": counts_at(args.threshold, truth, predictions)}
        ap = mean_ap(model.classes, truth, predictions)
        if ap:
            results[name].update(ap)
        line = results[name]["at_threshold"]
        print(
            f"{name}: mAP@50 {results[name].get('mAP_50')} · mAP@50-95 {results[name].get('mAP_50_95')} · "
            f"at {args.threshold}: {line['correct']} correct, {line['wrong_class']} wrong class, "
            f"{line['missed']} missed, {line['extra']} extra",
            flush=True,
        )
        if web:
            found = [model.predict(image) for _, image, _ in web]
            results[name]["web"] = web_counts(args.threshold, web, found)
            print(f"  web photos: {results[name]['web']}", flush=True)
        if own:
            found = [model.predict(image) for _, image, _ in own]
            results[name]["own"] = own_counts(args.threshold, own, found)
            print(f"  your test photos: {results[name]['own']}", flush=True)
    if all("per_class" in r for r in results.values()):
        names = sorted({c for r in results.values() for c in r["per_class"]})
        print("\nAP@50-95 per class: " + " | ".join(results))
        for c in names:
            print(
                f"  {c:18}"
                + "".join(f"{results[n]['per_class'].get(c, float('nan')):8.3f}" for n in results)
            )
    if args.output:
        args.output.write_text(
            json.dumps(
                {"split": args.split, "images": len(items), "skipped": skipped, "results": results},
                indent=2,
            )
        )
    return results


if __name__ == "__main__":
    main()
