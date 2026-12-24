import argparse
import json

from .reader import Reader


def main():
    parser = argparse.ArgumentParser(description="Read a local care label offline")
    parser.add_argument("image")
    models = parser.add_mutually_exclusive_group()
    models.add_argument(
        "--ocr-only", action="store_true", help="Read text and composition without symbols"
    )
    models.add_argument("--model-dir", help="Directory containing symbols.onnx and symbols.json")
    parser.add_argument("--threshold", type=float)
    args = parser.parse_args()
    try:
        reader = Reader(args.model_dir, ocr_only=args.ocr_only, threshold=args.threshold)
        print(json.dumps(reader.read(args.image).to_dict(), ensure_ascii=False, indent=2))
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
