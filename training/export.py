"""Convert this project's best RF-DETR checkpoint to a standalone, checked ONNX detector."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
TOLERANCE = 0.005  # largest accepted difference in a normalized coordinate or a score


def metadata(classes: list[str], size: int, threshold: float) -> dict:
    return {
        "schema_version": 1,
        "classes": classes,
        "size": size,
        "mean": MEAN,
        "std": STD,
        "threshold": threshold,
        "input": "input",
        "boxes": "dets",
        "logits": "labels",
        "box_format": "cxcywh_normalized",
        "resize": "stretch_bilinear",
    }


def compare(reference, outputs, count):
    """Match unordered queries before comparing. Never silently accept a different head."""
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.distance import cdist
    from scipy.special import expit

    boxes, logits = outputs
    if (
        boxes.ndim != 3
        or boxes.shape[0] != 1
        or boxes.shape[2] != 4
        or logits.shape != (*boxes.shape[:2], count + 1)
    ):
        raise ValueError(f"Unexpected detector outputs {boxes.shape}, {logits.shape}")
    if any(
        actual.shape != ref.shape or not np.isfinite(actual).all()
        for actual, ref in zip(outputs, reference)
    ):
        raise ValueError("Non-finite or incorrectly shaped ONNX output")

    def points(raw):
        return np.concatenate([raw[0][0], expit(raw[1][0, :, :count])], axis=1)

    left, right = points(reference), points(outputs)
    worst = 0.0

    def unmatched(source, target, cutoff):
        """Count detections in source without a partner in target. Scores may straddle the cutoff."""
        nonlocal worst
        a = source[source[:, 4:].max(1) >= cutoff]
        b = target[target[:, 4:].max(1) >= cutoff - TOLERANCE]
        if not len(a) or not len(b):
            return len(a), len(a)
        cost = cdist(a, b, metric="chebyshev")
        cost[cost > TOLERANCE] = 1000  # pair as many as possible before minimizing the differences
        row, col = linear_sum_assignment(cost)
        paired = cost[row, col][cost[row, col] <= TOLERANCE]
        worst = max(worst, float(paired.max(initial=0)))
        return len(a) - len(paired), len(a)

    # Everything a reader reports must agree in both directions.
    for source, target, name in ((left, right, "ONNX"), (right, left, "PyTorch")):
        lost, total = unmatched(source, target, 0.5)
        if lost:
            raise ValueError(f"ONNX parity failed: {lost} of {total} final detections differ in {name}")
    # RF-DETR keeps its best 300 proposals, and near ties can fall either way in each runtime. That
    # changes a few faint detections, most of all in a barely trained model. Many would mean a bad export.
    faint = 0
    for source, target in ((left, right), (right, left)):
        lost, total = unmatched(source, target, 0.05)
        if lost > max(3, 0.1 * total):
            raise ValueError(f"ONNX parity failed: {lost} of {total} detections above 5% differ")
        faint = max(faint, lost)
    return worst, faint


def convert(run: Path, output: Path, images: list[Path], threshold: float) -> None:
    import onnx
    import onnxruntime as ort
    import rfdetr
    import torch
    from PIL import Image, ImageOps
    from torchvision.transforms import functional as F

    settings = json.loads((run / "run.json").read_text(encoding="utf-8"))
    classes, size = settings["classes"], settings["size"]
    checkpoint = run / "checkpoint_best_total.pth"
    kind = {"nano": "RFDETRNano", "small": "RFDETRSmall"}[settings.get("model", "nano")]
    model = getattr(rfdetr, kind).from_checkpoint(checkpoint, device="cpu")
    if model.class_names != classes or model.model_config.resolution != size:
        raise ValueError("Checkpoint classes or input size do not match run.json")

    output.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output) as temp:
        path = model.export(
            output_dir=temp,
            format="onnx",
            shape=(size, size),
            batch_size=1,
            dynamic_batch=False,
            verbose=False,
        )
        # Resolve any external data *before* moving the file out of the staging directory.
        graph = onnx.load(path, load_external_data=True)
        onnx.external_data_helper.convert_model_from_external_data(graph)
        onnx.checker.check_model(graph)
        data = graph.SerializeToString()
        # Loading from bytes guarantees that no external weight files are required.
        session = ort.InferenceSession(data, providers=["CPUExecutionProvider"])
        net = model.model.model.cpu().float().eval()
        with torch.inference_mode():
            for image in images:
                with Image.open(image) as im:
                    x = F.to_tensor(ImageOps.exif_transpose(im).convert("RGB"))
                x = F.normalize(F.resize(x, [size, size], antialias=False), MEAN, STD)[None]
                result = net(x)
                reference = [result[key].numpy() for key in ("pred_boxes", "pred_logits")]
                actual = session.run(["dets", "labels"], {"input": x.numpy()})
                error, faint = compare(reference, actual, len(classes))
                note = f", {faint} faint detections differ" if faint else ""
                print(f"{image.name}: worst box/score difference {error:.6g}{note}")

        staged = Path(temp) / "checked.onnx"
        staged.write_bytes(data)
        staged.replace(output / "symbols.onnx")
        info = Path(temp) / "symbols.json"
        info.write_text(json.dumps(metadata(classes, size, threshold), indent=2) + "\n")
        info.replace(output / "symbols.json")
    print(f"Verified detector written to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--image", type=Path, nargs="+", required=True, help="Validation image(s) for parity"
    )
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    if not 0 < args.threshold < 1:
        parser.error("--threshold must be between 0 and 1")
    convert(args.run, args.output, args.image, args.threshold)


if __name__ == "__main__":
    main()
