"""Run the whole retraining plan unattended: train A, B and maybe C, compare them, package the best.

    A  RF-DETR Nano with augmentation
    B  the same, plus drawn labels for styles the photos cover poorly
    C  the better recipe on RF-DETR Small, only if B gains little over A

The validation split chooses the winner. The test split and the web photos are only read at the end,
to compare the winner with the current model. With --own, your photos join every run, and the tags
reserved for testing decide whether to replace the current model. Everything is saved in one Drive folder, and running
the same command again continues from the last finished step or saved epoch.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
CURRENT = "retrain-1"
MIN_GAIN = 0.01  # B must beat A by this much validation mAP@50-95, or C is tried
WEB_GAIN = 0.10  # a new model must read this share of the web symbols more than the current one
MIN_OWN = 20  # fewer test photos of your own are reported but do not decide


def call(script, *args):
    """Run one of the training scripts and stream its output."""
    print(f"\n$ {script} {' '.join(map(str, args))}", flush=True)
    subprocess.run([sys.executable, str(HERE / script), *map(str, args)], check=True)


def batch_settings(device, setting, folder):
    """Return (batch, accumulation) for an effective batch of 16. A resumed run keeps its batch."""
    previous = Path(folder) / "run.json"
    if previous.is_file():
        size = json.loads(previous.read_text(encoding="utf-8"))["batch"]
    elif setting == "auto":
        name = device.upper()
        size = 16 if any(gpu in name for gpu in ("A100", "H100")) else 8 if "L4" in name else 4
    else:
        size = int(setting)
    if size not in (1, 2, 4, 8, 16):
        raise ValueError("Choose a batch size of 1, 2, 4, 8 or 16")
    return size, 16 // size


def hours_used(folder: Path) -> float:
    reports = folder.glob("run-*/timing-*.json")
    return sum(json.loads(p.read_text(encoding="utf-8")).get("total_s", 0) for p in reports) / 3600


def bundle(source: Path, target: Path):
    """Zip the two reader files and verify the copy, because Drive writes can fail quietly."""
    local = source / "carelabel-model.zip"
    with zipfile.ZipFile(local, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name in ("symbols.json", "symbols.onnx"):
            z.write(source / name, arcname=name)
    partial = target.with_suffix(".partial")
    shutil.copyfile(local, partial)
    digests = {hashlib.sha256(p.read_bytes()).hexdigest() for p in (local, partial)}
    if len(digests) != 1:
        raise OSError(f"Copy check failed for {target}. Run the notebook again.")
    partial.replace(target)
    return digests.pop()


class Plan:
    def __init__(self, args, call=call):
        self.args, self.call = args, call
        if args.name == args.current:
            raise SystemExit(f"{args.name} holds the current model. Choose a new plan name.")
        self.own = ["--own", args.own] if args.own else []
        self.folder = args.storage / args.name
        self.folder.mkdir(parents=True, exist_ok=True)
        args.work.mkdir(parents=True, exist_ok=True)

    def data(self, targeted):
        folder = self.args.work / ("data-targeted" if targeted else "data")
        if not folder.exists():
            self.call(
                "prepare.py", "--output", folder, "--archive", self.args.archive,
                "--targeted", targeted, *self.own,
            )  # fmt: skip
        return folder

    def train(self, run, data, *, model="nano", epochs, patience):
        """Train or resume until finished.json exists, then export to carelabel-model.zip."""
        if (run / "carelabel-model.zip").is_file():
            print(f"{run.name}: already finished", flush=True)
            return
        if not (run / "finished.json").is_file():
            if (run / "run.json").is_file() and not (run / "last.ckpt").is_file():
                # Interrupted before the first saved epoch: nothing to resume. Keep it, start again.
                run.rename(run.with_name(f"stopped-{run.name}-{int(time.time())}"))
            batch, accumulation = batch_settings(self.args.device, self.args.batch, run)
            self.call(
                "train.py", "--data", data, "--output", run, "--model", model, "--augment",
                "--epochs", epochs, "--patience", patience, "--batch", batch, "--accum", accumulation,
                "--workers", self.args.workers, "--resume", "auto",
            )  # fmt: skip
        export = self.args.work / f"export-{run.name}"
        photos = sorted((data / "valid").glob("*.jpg"))[:24]
        self.call("export.py", "--run", run, "--output", export, "--image", *photos)
        for name in ("manifest.json", "report.json"):
            shutil.copyfile(data / name, run / name)
        print(f"{run.name}: saved, SHA-256 {bundle(export, run / 'carelabel-model.zip')}", flush=True)

    def smoke(self):
        """One short epoch on drawn labels, so a broken setup fails in minutes instead of hours."""
        marker = self.folder / "setup-checked.json"
        if marker.is_file():
            return
        root = self.args.work / f"smoke-{int(time.time())}"
        self.call("prepare.py", "--output", root / "data", "--synthetic", 64)
        self.train(root / "run-smoke", root / "data", epochs=1, patience=1)
        marker.write_text(json.dumps({"device": self.args.device}) + "\n")

    def evaluate(self, output, models, *source):
        args = [part for name, path in models.items() for part in ("--model", f"{name}={path}")]
        self.call("evaluate.py", *source, *args, "--output", output)
        return json.loads(Path(output).read_text(encoding="utf-8"))["results"]

    def zip_of(self, letter):
        return self.folder / f"run-{letter}" / "carelabel-model.zip"

    def validate(self, letters):
        models = {letter: self.zip_of(letter) for letter in letters}
        results = self.evaluate(self.folder / "validation.json", models, "--data", self.data(0))
        return {letter: results[letter]["mAP_50_95"] for letter in letters}

    def within_budget(self, label):
        used = hours_used(self.folder)
        print(f"\nTraining time so far: {used:.2f} h of {self.args.max_hours} h", flush=True)
        if used >= self.args.max_hours:
            print(
                f"Time limit reached, so {label} is skipped. Raise MAX_GPU_HOURS to run it.", flush=True
            )
            return False
        return True

    def run(self):
        a = self.args
        long = {"epochs": a.epochs, "patience": a.patience}
        recipes = {"a": 0, "b": a.targeted}
        self.smoke()
        print("\n=== Run A: augmentation ===", flush=True)
        self.train(self.folder / "run-a", self.data(0), **long)
        done = ["a"]
        if self.zip_of("b").is_file() or self.within_budget("run B"):
            print("\n=== Run B: augmentation and targeted examples ===", flush=True)
            self.train(self.folder / "run-b", self.data(a.targeted), **long)
            done.append("b")
        scores = self.validate(done)
        best = max(done, key=scores.get)
        stalled = "b" in done and scores["b"] - scores["a"] < MIN_GAIN
        want_c = a.run_c == "always" or (a.run_c == "auto" and stalled)
        if self.zip_of("c").is_file() or (want_c and self.within_budget("run C")):
            print(f"\n=== Run C: larger model with the recipe of run {best.upper()} ===", flush=True)
            # A resumed run C keeps its first recipe, even if the scores are recomputed.
            choice = self.folder / "run-c-recipe.json"
            if not choice.is_file():
                choice.write_text(json.dumps({"recipe": best}) + "\n")
            recipe = json.loads(choice.read_text(encoding="utf-8"))["recipe"]
            try:
                self.train(self.folder / "run-c", self.data(recipes[recipe]), model="small", **long)
                done.append("c")
            except subprocess.CalledProcessError as error:
                print(f"Run C failed ({error}). Continuing with the finished runs.", flush=True)
            else:
                scores = self.validate(done)
                best = max(done, key=scores.get)
        elif not want_c:
            print("\nRun C is not needed.", flush=True)
        return self.finish(best, scores)

    def finish(self, best, scores):
        a = self.args
        small = a.work / "winner"
        shutil.rmtree(small, ignore_errors=True)
        with zipfile.ZipFile(self.zip_of(best)) as z:
            z.extractall(small / "float32")
        self.call("shrink_model.py", small / "float32/symbols.onnx", small / "symbols.onnx")
        shutil.copyfile(small / "float32/symbols.json", small / "symbols.json")
        target = self.folder / "carelabel-model.zip"
        digest = bundle(small, target)
        models = {f"run-{x}": self.zip_of(x) for x in scores} | {"winner": target}
        current = a.storage / a.current / "carelabel-model.zip"
        if current.is_file():
            models = {"current": current} | models
        web = ["--web", a.web] if a.web and a.web.is_file() else []
        results = self.evaluate(
            self.folder / "comparison.json", models, "--archive", a.archive, *web, *self.own
        )
        checks = verdict(results)
        summary = {
            "winner": f"run-{best}",
            "validation_mAP_50_95": scores,
            "checks": checks,
            "replace_current_model": bool(checks) and all(checks.values()),
            "web_photos_scored": bool(web),
            "own_photos_scored": results["winner"].get("own", {}).get("photos", 0),
            "training_hours": round(hours_used(self.folder), 2),
            "model": str(target),
            "sha256": digest,
        }
        (self.folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print("\n=== Result ===")
        print(f"Best run: {best.upper()} · validation mAP@50-95 {scores}")
        for text, passed in checks.items():
            print(f"  {'PASS' if passed else 'FAIL'}  {text}")
        if not current.is_file():
            print(f"  No current model at {current}, so nothing was compared.")
        if not web:
            print("  Web photos not found, so those checks were not made.")
        mine = summary["own_photos_scored"]
        if a.own and mine < MIN_OWN:
            print(
                f"  Only {mine} of your photos are test photos, so they did not decide ({MIN_OWN} needed)."
            )
        print("Replace the current model:", "YES" if summary["replace_current_model"] else "NOT YET")
        print("Saved", target)
        return summary


def verdict(results):
    """Pass/fail for each target. Empty without a current model to compare with."""
    if "current" not in results:
        return {}
    old, new = results["current"], results["winner"]
    checks = {
        f"test mAP@50 {new['mAP_50']} above {old['mAP_50']}": new["mAP_50"] > old["mAP_50"],
        f"test symbols missed {new['at_threshold']['missed']} below {old['at_threshold']['missed']}": (
            new["at_threshold"]["missed"] < old["at_threshold"]["missed"]
        ),
    }
    own = "own" in new and "own" in old and new["own"]["photos"] >= MIN_OWN
    if own:
        n, o = new["own"], old["own"]
        false = [r["wrong_class"] + r["extra"] for r in (n, o)]
        checks |= {
            f"your photos: {n['correct']} of {n['symbols']} correct, above {o['correct']}": (
                n["correct"] > o["correct"]
            ),
            f"your photos: {false[0]} wrong or false, at most {false[1]}": false[0] <= false[1],
            f"your photos: {n['wrong_temperature']} wrong temperatures, at most {o['wrong_temperature']}": (
                n["wrong_temperature"] <= o["wrong_temperature"]
            ),
        }
    if "web" in new and "web" in old:
        n, o = new["web"], old["web"]
        # The web photos have guided earlier decisions. With a test of your own they only guard
        # against getting worse.
        goal = o["correct"] + (0 if own else math.ceil(WEB_GAIN * n["symbols"]))
        limit = o["wrong_temperature"] - (0 if own else 1)
        checks |= {
            f"web photos: {n['correct']} of {n['symbols']} correct, goal {goal}": n["correct"] >= goal,
            f"web photos: {n['wrong_or_false']} wrong or false, at most {o['wrong_or_false']}": (
                n["wrong_or_false"] <= o["wrong_or_false"]
            ),
            f"web photos: {n['wrong_temperature']} wrong temperatures, at most {limit}": (
                n["wrong_temperature"] <= limit
            ),
        }
    return checks


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--storage", type=Path, required=True, help="Drive folder holding all runs")
    p.add_argument("--work", type=Path, required=True, help="Fast temporary folder")
    p.add_argument("--name", required=True)
    p.add_argument("--device", default="")
    p.add_argument("--batch", default="auto")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--targeted", type=int, default=360)
    p.add_argument("--run-c", choices=("auto", "always", "never"), default="auto")
    p.add_argument("--max-hours", type=float, default=4)
    p.add_argument("--current", default=CURRENT)
    p.add_argument("--web", type=Path)
    p.add_argument("--own", type=Path, help="COCO ZIP of your own labeled photos")
    return p.parse_args(argv)


if __name__ == "__main__":
    Plan(arguments()).run()
