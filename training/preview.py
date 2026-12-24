"""Sample annotated photos from a prepared COCO split for visual inspection."""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

WIDTH, HEIGHT = 680, 430
COLORS = ("#006AC0", "#B83804", "#007557", "#783CB4", "#AA175F", "#11647A")


def preview(data: Path, output: Path, split="train", count=6, seed=42, only="") -> Path:
    """Save a deterministic JPEG grid with one numbered key per photo."""
    if count < 1:
        raise ValueError("count must be positive")
    root = (Path(data) / split).resolve()
    if root.parent != Path(data).resolve():
        raise ValueError("Expected a split directory inside the dataset")
    coco = json.loads((root / "_annotations.coco.json").read_text(encoding="utf-8"))
    names = {c["id"]: c["name"] for c in coco["categories"]}
    photos = [item for item in coco["images"] if only in item["file_name"]]
    if not photos:
        raise ValueError(f"No images in {split}")
    selected = random.Random(seed).sample(photos, min(count, len(photos)))
    labels = defaultdict(list)
    for ann in coco["annotations"]:
        labels[ann["image_id"]].append(ann)

    columns = min(len(selected), 2)
    rows = (len(selected) + columns - 1) // columns
    key_rows = max(1, max((len(labels[p["id"]]) + 1) // 2 for p in selected))
    tile = HEIGHT + 78 + 30 * key_rows
    sheet = Image.new("RGB", (columns * WIDTH, rows * tile), "#ECF0F5")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=18)
    number = ImageFont.load_default(size=16)

    def badge(x, y, n, color):
        draw.rounded_rectangle((x, y, x + 27, y + 22), radius=4, fill=color)
        draw.text((x + 14, y + 11), str(n), fill="white", font=number, anchor="mm")

    for index, item in enumerate(selected):
        path = (root / item["file_name"]).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Image path outside split")
        left, top = index % columns * WIDTH, index // columns * tile
        draw.rectangle((left + 5, top + 5, left + WIDTH - 6, top + tile - 6), fill="white")
        title = f"{split} / {item['id']}   {path.name}"
        while draw.textlength(title, font=font) > WIDTH - 52:
            title = title[:-5] + "..."
        draw.text((left + 18, top + 15), title, fill="#253345", font=font)
        with Image.open(path) as image:
            frame = ImageOps.contain(
                image.convert("RGB"), (WIDTH - 36, HEIGHT), Image.Resampling.LANCZOS
            )
            sx, sy = frame.width / image.width, frame.height / image.height
        x0 = left + (WIDTH - frame.width) // 2
        y0 = top + 47 + (HEIGHT - frame.height) // 2
        sheet.paste(frame, (x0, y0))
        key_y = top + HEIGHT + 58
        boxes = sorted(labels[item["id"]], key=lambda a: a["bbox"][0])
        if not boxes:
            draw.text((left + 18, key_y), "No annotations", fill="#5E6570", font=font)
        for i, ann in enumerate(boxes):
            color = COLORS[i % len(COLORS)]
            x, y, w, h = ann["bbox"]
            x, y = round(x0 + sx * x), round(y0 + sy * y)
            draw.rectangle((x, y, x + round(w * sx), y + round(h * sy)), outline=color, width=3)
            badge(min(x, left + WIDTH - 38), max(top + 40, y - 23), i + 1, color)
            kx, ky = left + 18 + (i % 2) * (WIDTH // 2), key_y + (i // 2) * 30
            badge(kx, ky, i + 1, color)
            draw.text((kx + 35, ky + 1), names[ann["category_id"]], fill="#253345", font=font)

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output, "JPEG", quality=93, subsampling=0)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", default="train")
    parser.add_argument("--count", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--only", default="", help="Only files whose name contains this text")
    print(preview(**vars(parser.parse_args())))
