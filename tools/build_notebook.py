"""Generate the single-file Colab notebook directly from the tested scripts."""

import inspect
from pathlib import Path
from textwrap import dedent

import nbformat as nb

ROOT = Path(__file__).resolve().parents[1]
FILES = [
    "training/prepare.py",
    "training/synthetic.py",
    "training/preview.py",
    "training/fetch.py",
    "training/train.py",
    "training/export.py",
    "training/evaluate.py",
    "training/pipeline.py",
    "tools/shrink_model.py",
    "training/requirements.txt",
    "training/label_fixes.json",
]


def detect_tpu():
    """Return the TPU type on a Colab TPU runtime, or an empty string."""
    import glob
    import os

    tpu = any(
        (k.startswith("TPU_") or k == "COLAB_TPU_ADDR") and v.strip() for k, v in os.environ.items()
    )
    if tpu or glob.glob("/dev/accel*") or glob.glob("/dev/vfio/[0-9]*"):
        return "TPU " + os.environ.get("TPU_ACCELERATOR_TYPE", "").strip()
    return ""


def stream(command, cwd, log=None):
    """Run a command, show its output here and append it to a log. Return the exit code.

    Progress bars redraw many times a second, so only one update every 20 seconds is kept.
    """
    import os
    import subprocess
    import time

    process = subprocess.Popen(
        [str(part) for part in command],
        cwd=cwd,
        text=True,
        bufsize=1,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
    )
    shown = 0.0
    for line in process.stdout:
        if "%|" in line:
            if time.monotonic() - shown < 20:
                continue
            shown = time.monotonic()
        print(line, end="", flush=True)
        if log:
            with open(log, "a", encoding="utf-8") as file:
                file.write(line)
    return process.wait()


def make():
    book = nb.v4.new_notebook(
        metadata={
            "accelerator": "GPU",
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "colab": {"name": "CareLabel_Colab.ipynb", "provenance": [], "gpuType": "A100"},
        }
    )

    def md(s):
        book.cells.append(nb.v4.new_markdown_cell(dedent(s).strip()))

    def code(s, hidden=False):
        cell = nb.v4.new_code_cell(dedent(s).strip())
        if hidden:
            cell.metadata.update({"cellView": "form", "jupyter": {"source_hidden": True}})
        book.cells.append(cell)

    md("""
    # Care label reader  /  Retrain the symbol detector
    One **Run all** does everything: prepares the photos, trains, exports, compares and packages the best model.

    | Run | What it trains |
    |---|---|
    | **A** | RF-DETR Nano with augmentation: varied size, angle, light and sharpness. No flips, because they mirror the numbers. |
    | **B** | The same, plus drawn labels for weak spots: dots instead of numbers, filled triangles, tumble-dry dots, older Japanese and Korean symbols, and labels without symbols. |
    | **C** | The better recipe on the larger RF-DETR Small. Runs only if B gains less than 0.01 mAP@50-95 over A. |

    **Before you start**
    1. Runtime > Change runtime type > **A100 GPU** (L4 works, more slowly; TPUs do not).
    2. Add `ROBOFLOW_API_KEY` in Colab Secrets and enable notebook access. Never put a key in a code cell.
    3. Optional: put `web-photos.zip` in `My Drive/CareLabel` to score the web photos as well.
    4. Optional: add your own labeled photos with `OWN_PROJECT` below. See `docs/own-photos.md` in the repository.
    5. Runtime > **Run all**. Approve Google Drive and the secret in the first minute. The rest needs no input, but keep the tab open.

    **If Colab disconnects**, choose Run all again with the same settings. Finished runs are skipped and an interrupted one continues from its last saved epoch. When everything is done, the notebook releases the GPU so it stops using compute units.

    Training data: [LaundryMate WashingSymbols](https://universe.roboflow.com/laundrymate/washingsymbols) (CC BY 4.0), through an unaugmented fork.
    """)
    code("""
    #@title 1 · Settings (the defaults run the whole plan)
    ACTION = "auto" #@param ["auto","preview"]
    PLAN_NAME = "retrain-2" #@param {type:"string"}
    RUN_C = "auto" #@param ["auto","always","never"]
    MAX_GPU_HOURS = 4 #@param {type:"number"}
    RELEASE_GPU_WHEN_DONE = True #@param {type:"boolean"}
    SOURCE = "roboflow" #@param ["roboflow","drive_zip"]
    ROBOFLOW_WORKSPACE = "ric-development" #@param {type:"string"}
    ROBOFLOW_PROJECT = "washingsymbols-7l6gp" #@param {type:"string"}
    ROBOFLOW_VERSION = 1 #@param {type:"integer"}
    DRIVE_ZIP = "/content/drive/MyDrive/WashingSymbols.zip" #@param {type:"string"}
    #@markdown Your own photos: the Roboflow project name from its URL, or leave it empty and put `own-photos.zip` in My Drive/CareLabel.
    OWN_PROJECT = "" #@param {type:"string"}
    OWN_VERSION = 1 #@param {type:"integer"}
    CURRENT_MODEL_RUN = "retrain-1" #@param {type:"string"}
    BATCH = "auto" #@param ["auto","16","8","4","2","1"]
    TARGETED_LABELS = 360 #@param {type:"integer"}
    """)
    code("""
    #@title 2 · Check the GPU, Drive and key (approve the prompts here)
    import json
    import os
    import re
    import runpy
    import shutil
    import subprocess
    import sys
    from pathlib import Path

    from IPython.display import Image as DisplayImage
    from IPython.display import display

    DETECT_FUNCTION


    STREAM_FUNCTION


    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,48}", PLAN_NAME):
        raise ValueError("Choose a short plan name with letters, digits, dashes or underscores")
    if PLAN_NAME == CURRENT_MODEL_RUN:
        raise ValueError("That plan holds the current model. Choose a new PLAN_NAME.")
    auto = ACTION == "auto"
    device = ""
    if auto:
        if detect_tpu():
            raise RuntimeError("RF-DETR cannot train on Colab TPUs. Choose an A100 GPU in Runtime > Change runtime type.")
        device = subprocess.check_output([
            sys.executable, "-c",
            "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
        ], text=True).strip()
        if not device:
            raise RuntimeError("Choose an A100 GPU in Runtime > Change runtime type, or set ACTION to preview.")
        print("GPU:", device)
    if auto or SOURCE == "drive_zip" or not OWN_PROJECT:
        from google.colab import drive
        drive.mount("/content/drive")
    storage = Path("/content/drive/MyDrive/CareLabel")
    folder = storage / PLAN_NAME
    web_photos = storage / "web-photos.zip"
    own_zip = storage / "own-photos.zip"
    if auto:
        folder.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(storage).free / 1e9
        print(f"Free Drive space: {free:.0f} GB")
        if free < 6:
            raise RuntimeError("The three runs can need about 6 GB in Google Drive. Free some space first.")
        current = storage / CURRENT_MODEL_RUN / "carelabel-model.zip"
        print("Current model to beat:", current if current.is_file() else f"NOT FOUND at {current}")
        print("Web photos:", web_photos if web_photos.is_file() else "not found, so only the test split is scored")
    has_own = bool(OWN_PROJECT) or own_zip.is_file()
    print("Your own photos:", OWN_PROJECT or (own_zip if has_own else "none, so this repeats the earlier training data"))
    key = None
    if SOURCE == "roboflow" or OWN_PROJECT:
        from google.colab import userdata
        key = userdata.get("ROBOFLOW_API_KEY")
    root = Path("/content/carelabel")
    scripts = root / "training"
    work = root / "work"
    scripts.mkdir(parents=True, exist_ok=True)
    work.mkdir(exist_ok=True)

    def call(script, *args):
        if stream([sys.executable, scripts / script, *args], root):
            raise RuntimeError(f"{script} failed. The reason is in the output above.")

    print("Results folder:", folder if auto else "none, preview only")
    """)
    setup = book.cells[-1]
    setup.source = setup.source.replace("DETECT_FUNCTION", inspect.getsource(detect_tpu).rstrip())
    setup.source = setup.source.replace("STREAM_FUNCTION", inspect.getsource(stream).rstrip())
    sources = {Path(name).name: (ROOT / name).read_text(encoding="utf-8") for name in FILES}
    code(
        "#@title 3 · Embedded Python sources  /  expand to inspect\n"
        + "\n".join(
            f'(scripts / {name!r}).write_text({content!r}, encoding="utf-8")'
            for name, content in sources.items()
        )
        + f'\nprint("Prepared", {len(sources)}, "training files")',
        True,
    )
    code("""
    #@title 4 · Install, download and prepare the photos
    packages = ["-r", scripts / "requirements.txt"] if auto else ["Pillow>=11"]
    if stream([sys.executable, "-m", "pip", "install", "-q", *packages], root):
        raise RuntimeError("Installing the training packages failed. The reason is in the output above.")
    archive = root / "source.zip"
    if not archive.is_file():
        if SOURCE == "roboflow":
            fetch = runpy.run_path(str(scripts / "fetch.py"))["fetch"]
            fetch(key, archive, ROBOFLOW_WORKSPACE, ROBOFLOW_PROJECT, int(ROBOFLOW_VERSION))
        else:
            shutil.copyfile(DRIVE_ZIP, archive)
    own = []
    if has_own:
        own_archive = root / "own.zip"
        if not own_archive.is_file():
            if OWN_PROJECT:
                fetch = runpy.run_path(str(scripts / "fetch.py"))["fetch"]
                fetch(key, own_archive, ROBOFLOW_WORKSPACE, OWN_PROJECT, int(OWN_VERSION))
            else:
                shutil.copyfile(own_zip, own_archive)
        own = ["--own", own_archive]
    key = None
    # Both datasets share the same validation photos. The drawn labels are only used for training.
    for name, targeted in (("data", 0), ("data-targeted", TARGETED_LABELS)):
        if not (work / name).exists():
            call("prepare.py", "--output", work / name, "--archive", archive, "--targeted", targeted, *own)
        call("train.py", "--data", work / name, "--check-only")
    """)
    code("""
    #@title 5 · Look at a few photos and drawn labels
    sheets = [("Training photos", "data", ""), ("Drawn labels for run B", "data-targeted", "t.jpg")]
    if has_own:
        sheets.insert(0, ("Your own photos: check that the boxes and names are right", "data", "own.jpg"))
    for number, (title, name, only) in enumerate(sheets, 1):
        sheet = root / f"sheet-{number}.jpg"
        call("preview.py", "--data", work / name, "--output", sheet, "--count", 4, "--only", only)
        print(title)
        display(DisplayImage(filename=str(sheet), width=960))
    """)
    code("""
    #@title 6 · Train, export and compare everything
    # Takes a few hours. The full output is also saved as log.txt in the results folder.
    failed = False
    if auto:
        failed = bool(stream([
            sys.executable, scripts / "pipeline.py", "--archive", archive, "--storage", storage, "--work", work,
            "--name", PLAN_NAME, "--device", device, "--batch", BATCH, "--workers", min(8, os.cpu_count() or 2),
            "--targeted", TARGETED_LABELS, "--run-c", RUN_C, "--max-hours", MAX_GPU_HOURS,
            "--current", CURRENT_MODEL_RUN, "--web", web_photos, *own,
        ], root, folder / "log.txt"))
        if failed:
            print("\\nStopped early. The reason is in the output above and in", folder / "log.txt")
            print("Finished work is saved. After fixing the cause, choose Run all again with the same settings.")
    else:
        print("Preview only. Set ACTION to auto to train.")
    """)
    code("""
    #@title 7 · Results
    if auto and not failed:
        import pandas as pd
        summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        results = json.loads((folder / "comparison.json").read_text(encoding="utf-8"))["results"]
        rows = {}
        for name, r in results.items():
            rows[name] = {"test mAP@50": r["mAP_50"], "test mAP@50-95": r["mAP_50_95"],
                          **{f"test {k}": r["at_threshold"][k] for k in ("correct", "wrong_class", "missed", "extra")},
                          **{f"web {k}": v for k, v in r.get("web", {}).items()},
                          **{f"yours {k}": v for k, v in r.get("own", {}).items()}}
        display(pd.DataFrame(rows).T)
        display(pd.DataFrame({name: r["per_class"] for name, r in results.items()}).rename_axis("AP@50-95"))
        for check, passed in summary["checks"].items():
            print("PASS" if passed else "FAIL", "·", check)
        print("Best run:", summary["winner"], "· training hours:", summary["training_hours"])
        print("Replace the current model:", "YES" if summary["replace_current_model"] else "NOT YET")
        print("Download:", summary["model"])
    """)
    code("""
    #@title 8 · Save to Drive and release the GPU
    if auto:
        drive.flush_and_unmount()
        print("Everything is saved in My Drive/CareLabel/" + PLAN_NAME)
        if RELEASE_GPU_WHEN_DONE:
            from google.colab import runtime
            print("Releasing the GPU. Colab will show this session as disconnected.")
            runtime.unassign()
    """)
    md("""
    ## Back on your computer
    Download `carelabel-model.zip` from `My Drive/CareLabel/<plan name>` and extract it into a new folder in the project, such as `model-v5`. Try it from the project directory:

    ```sh
    carelabel --model-dir model-v5 photo.jpg
    ```

    Keep `symbols.onnx` and `symbols.json` together. Replace the bundled model only if the results above say YES. To start over with other settings, choose a new `PLAN_NAME`.
    """)
    for i, cell in enumerate(book.cells):
        cell.id = f"carelabel-{i:02}"
    nb.validate(book)
    return book


if __name__ == "__main__":
    nb.write(make(), ROOT / "notebooks/CareLabel_Colab.ipynb")
