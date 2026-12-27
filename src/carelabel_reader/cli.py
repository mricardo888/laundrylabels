import argparse
import json
import sys

from PIL import Image

from . import __version__
from .reader import Reader


def to_json(result, encoding):
    """Escape non-ASCII text only when the output cannot show it, as on some Windows terminals."""
    text = json.dumps(result, ensure_ascii=False, indent=2)
    try:
        text.encode(encoding or "utf-8")
    except UnicodeEncodeError:
        return json.dumps(result, indent=2)
    return text


def main():
    parser = argparse.ArgumentParser(
        prog="carelabel", description="Read a garment care label photo offline and print JSON"
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("image", help="Path to a close-up photo of one label")
    models = parser.add_mutually_exclusive_group()
    models.add_argument(
        "--ocr-only", action="store_true", help="Read text and composition without symbols"
    )
    models.add_argument("--model-dir", help="Directory containing symbols.onnx and symbols.json")
    parser.add_argument("--threshold", type=float, help="Minimum symbol score, above 0 up to 1")
    args = parser.parse_args()
    try:
        reader = Reader(args.model_dir, ocr_only=args.ocr_only, threshold=args.threshold)
        print(to_json(reader.read(args.image).to_dict(), sys.stdout.encoding))
    except (ValueError, OSError, Image.DecompressionBombError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
