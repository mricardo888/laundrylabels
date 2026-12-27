"""Check the prepared COCO splits and fine-tune RF-DETR Nano on a single Colab GPU."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import threading
import time
from collections import Counter
from pathlib import Path

VERSION = "1.13.2"
MODELS = {"nano": "RFDETRNano", "small": "RFDETRSmall"}
# Albumentations settings for --augment. No flips: a mirrored "40" is not a care symbol.
AUGMENT = {
    "Affine": {
        "scale": (0.6, 1.4),
        "rotate": (-10, 10),
        "shear": (-5, 5),
        "translate_percent": (-0.08, 0.08),
        "p": 0.7,
    },
    "RandomBrightnessContrast": {"brightness_limit": 0.3, "contrast_limit": 0.3, "p": 0.5},
    "HueSaturationValue": {"p": 0.3},
    "ToGray": {"p": 0.1},
    "OneOf": {
        "transforms": [
            {"GaussianBlur": {"blur_limit": (3, 5), "p": 1.0}},
            {"MotionBlur": {"blur_limit": (3, 5), "p": 1.0}},
            {"GaussNoise": {"std_range": (0.02, 0.1), "p": 1.0}},
        ],
        "p": 0.3,
    },
    "ImageCompression": {"quality_range": (40, 90), "p": 0.3},
}


def inspect_data(data: Path) -> tuple[list[str], str]:
    """Validate the RF-DETR inputs and bind resume to the same annotations and pixels."""
    from PIL import Image

    digest = hashlib.sha256()
    training_images = set()
    classes = []
    for split in ("train", "valid"):
        root = (data / split).resolve()
        raw = (root / "_annotations.coco.json").read_bytes()
        digest.update(hashlib.sha256(raw).digest())
        table = json.loads(raw)
        categories = sorted(table["categories"], key=lambda c: c["id"])
        names = [c["name"] for c in categories]
        if (
            not all(isinstance(s, str) and s.strip() for s in names)
            or not names
            or len(names) != len(set(names))
            or [c["id"] for c in categories] != list(range(1, len(names) + 1))
        ):
            raise ValueError(f"{split}: expected distinct names and COCO IDs 1 through K")
        if split == "train":
            classes = names
        elif names != classes:
            raise ValueError("Class order differs between training and validation")
        image_sizes = {}
        for item in table["images"]:
            image = (root / item["file_name"]).resolve()
            if not image.is_relative_to(root) or item["id"] in image_sizes:
                raise ValueError(f"Invalid image path or duplicate image ID: {item}")
            key = hashlib.sha256(image.read_bytes()).digest()
            if split == "train":
                training_images.add(key)
            elif key in training_images:
                raise ValueError(f"Identical image in train and valid: {image}")
            digest.update(key)
            with Image.open(image) as im:
                if im.size != (item["width"], item["height"]):
                    raise ValueError(f"Image size differs from annotations: {image}")
                image_sizes[item["id"]] = im.size
                im.verify()
        counted = Counter()
        annotation_ids = set()
        for ann in table["annotations"]:
            if (
                ann["image_id"] not in image_sizes
                or ann["id"] in annotation_ids
                or ann["category_id"] not in range(1, len(classes) + 1)
            ):
                raise ValueError(f"{split}: invalid annotation IDs: {ann}")
            annotation_ids.add(ann["id"])
            x, y, w, h = ann["bbox"]
            width, height = image_sizes[ann["image_id"]]
            if (
                not all(map(math.isfinite, ann["bbox"]))
                or min(x, y) < 0
                or min(w, h) <= 0
                or x + w > width + 0.001
                or y + h > height + 0.001
            ):
                raise ValueError(f"{split}: invalid bounding box: {ann}")
            if not ann.get("iscrowd", 0):
                counted[classes[ann["category_id"] - 1]] += 1
        if not counted:
            raise ValueError(f"Empty {split} split or no usable boxes")
        missing = sorted(set(classes) - counted.keys())
        if missing and split == "train":
            raise ValueError(f"No training examples for {missing}")
        print(f"{split}: {len(image_sizes)} images, {sum(counted.values())} boxes. {dict(counted)}")
        if missing:
            print(f"Warning: validation cannot measure {missing}")
    return classes, digest.hexdigest()


class EpochTimer:
    """Record when each epoch's last.ckpt lands, so runs on different GPUs can be compared."""

    def __init__(self, output: Path, device: str):
        self.file = output / "last.ckpt"
        self.report = output / f"timing-{int(time.time())}.json"
        self.info = {"device": device, "epochs_s": []}
        self.start = time.monotonic()
        self.stop = threading.Event()
        self.seen = self.file.stat().st_mtime if self.file.exists() else None
        self.thread = threading.Thread(target=self.watch, daemon=True)

    def watch(self):
        while not self.stop.wait(5):
            if self.file.exists() and self.file.stat().st_mtime != self.seen:
                self.seen = self.file.stat().st_mtime
                elapsed = time.monotonic() - self.start
                self.info["epochs_s"].append(round(elapsed, 1))
                self.save()
                print(
                    f"[timing] checkpoint {len(self.info['epochs_s'])} at {elapsed / 60:.1f} min",
                    flush=True,
                )

    def save(self):
        self.info["total_s"] = round(time.monotonic() - self.start, 1)
        self.report.write_text(json.dumps(self.info, indent=2) + "\n")

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()
        self.save()


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path)
    p.add_argument("--check-only", action="store_true")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--accum", type=int, default=4)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--size", type=int, default=640)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--patience", type=int, default=8, help="Stop after this many epochs without gain")
    p.add_argument("--model", choices=MODELS, default="nano")
    p.add_argument("--augment", action="store_true", help="Vary size, angle, light and sharpness")
    p.add_argument("--resume", help="auto for last.ckpt, or a trusted full .ckpt in this run")
    args = p.parse_args(argv)
    if not args.output and not args.check_only:
        p.error("Set --output to a durable run directory")
    if (
        min(args.epochs, args.batch, args.accum, args.size, args.patience) <= 0
        or args.workers < 0
        or args.size % 32
    ):
        p.error("Use positive values, a multiple of 32 for --size and nonnegative --workers")
    return args


def require_colab(environ=os.environ) -> None:
    """Training runs on Google Colab only. Colab sets COLAB_* variables in every runtime."""
    if not any(key.startswith("COLAB_") for key in environ):
        raise RuntimeError(
            "Training runs only on Google Colab. Use notebooks/CareLabel_Colab.ipynb, "
            "or --check-only to validate data locally."
        )


def resume_file(output: Path, resume: str | None, config: dict) -> str | None:
    manifest = output / "run.json"
    if manifest.is_file():
        if not resume:
            raise ValueError("Existing run. Use --resume auto or choose a new --output directory.")
        if json.loads(manifest.read_text(encoding="utf-8")) != config:
            raise ValueError("Data, class map or training settings changed. Start a new run directory.")
        file = output / ("last.ckpt" if resume == "auto" else resume)
        if not file.is_file() or file.suffix != ".ckpt" or file.resolve().parent != output.resolve():
            raise ValueError(
                f"Missing or invalid full checkpoint: {file}. Use a new run if epoch 1 failed."
            )
        return str(file.resolve())
    if (resume and resume != "auto") or (output.exists() and any(output.iterdir())):
        raise ValueError("Start in an empty run directory or restore the entire run, including run.json")
    return None


def train_options(args, classes, checkpoint):
    return {
        "dataset_dir": str(args.data.resolve()),
        "dataset_file": "roboflow",
        "output_dir": str(args.output.resolve()),
        "class_names": classes,
        "resolution": args.size,
        "epochs": args.epochs,
        "batch_size": args.batch,
        "grad_accum_steps": args.accum,
        "num_workers": args.workers,
        "accelerator": "gpu",
        "devices": 1,
        "seed": args.seed,
        "amp_dtype": "auto",
        "checkpoint_interval": 30,  # each full checkpoint takes about 0.4 GB of Drive
        "resume": checkpoint,
        "aug_config": AUGMENT if args.augment else {},
        "multi_scale": False,
        "scale_jitter": args.augment,  # random crops, so symbols also appear larger
        "early_stopping": True,
        "early_stopping_patience": args.patience,
        "skip_best_epochs": 2 if args.epochs > 4 else 0,
        "run_test": False,
        "log_per_class_metrics": True,
        "tensorboard": False,
        "wandb": False,
        "progress_bar": "tqdm",
    }


def main(argv=None):
    args = arguments(argv)
    classes, fingerprint = inspect_data(args.data)
    config = {
        "classes": classes,
        "data_sha256": fingerprint,
        "size": args.size,
        "batch": args.batch,
        "accum": args.accum,
        "epochs": args.epochs,
        "seed": args.seed,
        "rfdetr": VERSION,
        "model": args.model,
        "augment": AUGMENT if args.augment else {},
        "patience": args.patience,
    }
    config = json.loads(json.dumps(config))  # tuples become lists, as in a saved run.json
    print(f"Dataset fingerprint: {fingerprint}", flush=True)
    if args.check_only:
        return
    require_colab()
    checkpoint = resume_file(args.output, args.resume, config)

    import rfdetr
    import torch

    if importlib.metadata.version("rfdetr") != VERSION:
        raise RuntimeError("Install the pinned training requirements first")
    if not torch.cuda.is_available():
        raise RuntimeError("Choose a GPU runtime in Colab before training")
    device = torch.cuda.get_device_name(0)
    print("Device:", device, "Resume:", checkpoint, flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    model = getattr(rfdetr, MODELS[args.model])()
    if not checkpoint:
        (args.output / "run.json").write_text(json.dumps(config, indent=2) + "\n")
    with EpochTimer(args.output, device):
        model.train(**train_options(args, classes, checkpoint))
    best = args.output / "checkpoint_best_total.pth"
    if not best.is_file():
        raise RuntimeError("No best weights saved. Inspect the validation log before exporting.")
    (args.output / "finished.json").write_text(json.dumps({"best": best.name}) + "\n")
    print(f"Best weights: {best}")


if __name__ == "__main__":
    main()
