import argparse
import json
import sys

from PIL import Image

from . import __version__
from .reader import Reader


def to_json(
    result: dict[str, object], encoding: str | None, indent: int | None = 2
) -> str:
    """Escape non-ASCII text only when the output cannot show it, as on some Windows terminals."""
    text = json.dumps(result, ensure_ascii=False, indent=indent)
    try:
        text.encode(encoding or "utf-8")
    except UnicodeEncodeError:
        return json.dumps(result, indent=indent)
    return text


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="carelabel", description="Read a garment care label photo offline and print JSON"
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("images", metavar="image", nargs="+", help="Path to one or more close-up label photos")
    models = parser.add_mutually_exclusive_group()
    models.add_argument(
        "--ocr-only", action="store_true", help="Read text and composition without symbols"
    )
    models.add_argument("--model-dir", help="Directory containing symbols.onnx and symbols.json")
    parser.add_argument("--threshold", type=float, help="Minimum symbol score, above 0 up to 1")
    parser.add_argument(
        "--jsonl",
        action="store_true",
        help="Print one JSON object per line with path (automatic for multiple images)",
    )
    args = parser.parse_args(argv)
    try:
        reader = Reader(args.model_dir, ocr_only=args.ocr_only, threshold=args.threshold)
    except (ValueError, OSError) as error:
        parser.error(str(error))

    if not args.jsonl and len(args.images) == 1:
        try:
            print(to_json(reader.read(args.images[0]).to_dict(), sys.stdout.encoding))
        except (ValueError, OSError, Image.DecompressionBombError) as error:
            parser.error(str(error))
        return

    failed = False
    for path in args.images:
        try:
            record: dict[str, object] = {"path": path, **reader.read(path).to_dict()}
        except (ValueError, OSError, Image.DecompressionBombError) as error:
            record = {"path": path, "error": str(error)}
            failed = True
        print(to_json(record, sys.stdout.encoding, indent=None), flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
