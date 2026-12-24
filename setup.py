"""Refuse to build a package without the bundled model. All other settings are in pyproject.toml.

Git does not hold the weights, so a fresh clone would otherwise build a wheel that installs but fails.
"""

import hashlib
import re
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py
from setuptools.command.sdist import sdist

ASSETS = Path(__file__).resolve().parent / "src/carelabel_reader/assets"


def check_model(assets=ASSETS):
    model = assets / "symbols.onnx"
    if not model.is_file():
        raise SystemExit(
            f"Missing {model}. Download the bundled model first: see docs/development.md in the repository."
        )
    card = (assets / "MODEL_CARD.md").read_text(encoding="utf-8")
    expected = re.search(r"`symbols\.onnx` SHA-256 `([0-9a-f]{64})`", card)
    if not expected or hashlib.sha256(model.read_bytes()).hexdigest() != expected[1]:
        raise SystemExit(
            "symbols.onnx does not match the SHA-256 in MODEL_CARD.md. Update both together."
        )


class BuildPy(build_py):
    def run(self):
        if not self.editable_mode:  # development installs work without the model
            check_model()
        super().run()


class Sdist(sdist):
    def run(self):
        check_model()
        super().run()


if __name__ == "__main__":
    setup(cmdclass={"build_py": BuildPy, "sdist": Sdist})
