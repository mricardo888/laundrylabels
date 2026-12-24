import json
import zipfile
from itertools import pairwise
from pathlib import Path

import pytest

from training.pipeline import Plan, arguments, batch_settings, verdict


class Scripts:
    """Stand-ins for the training scripts that write the files the real ones would."""

    def __init__(self, scores, fail_model=None):
        self.scores, self.fail_model, self.calls = scores, fail_model, []

    def __call__(self, script, *args):
        import subprocess

        args = [str(a) for a in args]
        if script != "shrink_model.py":
            output = Path(args[args.index("--output") + 1])
        if script == "prepare.py":
            (output / "valid").mkdir(parents=True)
            (output / "valid/a.jpg").touch()
            for name in ("manifest.json", "report.json"):
                (output / name).write_text("{}")
        elif script == "train.py":
            model = args[args.index("--model") + 1]
            self.calls.append((output.name, model, Path(args[args.index("--data") + 1]).name))
            if model == self.fail_model:
                raise subprocess.CalledProcessError(1, "train.py")
            output.mkdir(parents=True, exist_ok=True)
            (output / "finished.json").write_text("{}")
            (output / "timing-1.json").write_text(json.dumps({"total_s": 1800}))
        elif script == "export.py":
            output.mkdir(parents=True)
            for name in ("symbols.json", "symbols.onnx"):
                (output / name).write_text(args[args.index("--run") + 1])
        elif script == "shrink_model.py":
            Path(args[1]).write_text(Path(args[0]).read_text())
        elif script == "evaluate.py":
            names = [a.partition("=")[0] for flag, a in pairwise(args) if flag == "--model"]
            results = {
                n: {
                    "mAP_50": self.scores.get(n, 0.6),
                    "mAP_50_95": self.scores.get(n, 0.6),
                    "at_threshold": {"missed": 200 if n != "current" else 240},
                }
                for n in names
            }
            output.write_text(json.dumps({"results": results}))


def plan(tmp_path, scripts, *extra):
    args = ["--archive", "source.zip", "--storage", str(tmp_path / "drive"), "--name", "plan"]
    return Plan(arguments([*args, "--work", str(tmp_path / "work"), *extra]), call=scripts)


def add_current(tmp_path):
    folder = tmp_path / "drive/retrain-1"
    folder.mkdir(parents=True)
    (folder / "carelabel-model.zip").touch()


def test_c_is_skipped_when_b_improves(tmp_path):
    add_current(tmp_path)
    scripts = Scripts({"a": 0.45, "b": 0.50, "current": 0.57})
    summary = plan(tmp_path, scripts).run()
    assert scripts.calls == [
        ("run-smoke", "nano", "data"),
        ("run-a", "nano", "data"),
        ("run-b", "nano", "data-targeted"),
    ]
    assert summary["winner"] == "run-b" and summary["replace_current_model"]
    assert summary["training_hours"] == 1.0
    with zipfile.ZipFile(summary["model"]) as z:
        assert sorted(z.namelist()) == ["symbols.json", "symbols.onnx"]
    # A second run finds everything finished and trains nothing.
    again = Scripts({"a": 0.45, "b": 0.50, "current": 0.57})
    plan(tmp_path, again).run()
    assert again.calls == []


def test_c_uses_the_better_recipe_when_b_stalls(tmp_path):
    scripts = Scripts({"a": 0.50, "b": 0.49, "c": 0.53})
    summary = plan(tmp_path, scripts).run()
    assert scripts.calls[-1] == ("run-c", "small", "data")
    assert summary["winner"] == "run-c"
    assert not summary["replace_current_model"]  # there was no current model to compare with


def test_failed_c_keeps_the_finished_runs(tmp_path):
    summary = plan(tmp_path, Scripts({"a": 0.5, "b": 0.5}, fail_model="small")).run()
    assert summary["winner"] in ("run-a", "run-b")


def test_time_limit_and_never(tmp_path):
    scripts = Scripts({"a": 0.5})
    assert plan(tmp_path, scripts, "--max-hours", "0.4").run()["winner"] == "run-a"
    assert len(scripts.calls) == 2
    scripts = Scripts({"a": 0.5, "b": 0.5})
    plan(tmp_path / "other", scripts, "--run-c", "never").run()
    assert "run-c" not in [name for name, *_ in scripts.calls]


def test_run_stopped_before_its_first_epoch_restarts(tmp_path):
    p = plan(tmp_path, Scripts({"a": 0.5, "b": 0.6}))
    run = p.folder / "run-a"
    run.mkdir()
    (run / "run.json").write_text(json.dumps({"batch": 4}))
    p.run()
    assert (run / "carelabel-model.zip").is_file()
    assert len(list(p.folder.glob("stopped-run-a-*"))) == 1  # kept, not deleted


def test_batch_settings(tmp_path):
    assert batch_settings("NVIDIA A100-SXM4-40GB", "auto", tmp_path) == (16, 1)
    assert batch_settings("NVIDIA L4", "auto", tmp_path) == (8, 2)
    assert batch_settings("Tesla T4", "auto", tmp_path) == (4, 4)
    assert batch_settings("NVIDIA A100", "8", tmp_path) == (8, 2)
    (tmp_path / "run.json").write_text(json.dumps({"batch": 4}))
    assert batch_settings("NVIDIA A100", "8", tmp_path) == (4, 4)  # a resumed run keeps its batch
    with pytest.raises(ValueError, match="batch"):
        batch_settings("", "3", tmp_path / "new")


def test_verdict():
    old = {"mAP_50": 0.578, "at_threshold": {"missed": 240}}
    new = {"mAP_50": 0.65, "at_threshold": {"missed": 180}}
    assert all(verdict({"current": old, "winner": new}).values())
    old["web"] = {"symbols": 128, "correct": 68, "wrong_or_false": 18, "wrong_temperature": 4}
    new["web"] = {"symbols": 128, "correct": 81, "wrong_or_false": 18, "wrong_temperature": 4}
    checks = list(verdict({"current": old, "winner": new}).values())
    assert checks == [True, True, True, True, False]
    assert verdict({"winner": new}) == {}


def test_own_photos_reach_every_step(tmp_path):
    seen = []

    class Spy(Scripts):
        def __call__(self, script, *args):
            if "--own" in args:
                seen.append(script)
            super().__call__(script, *args)

    plan(tmp_path, Spy({"a": 0.45, "b": 0.50}), "--own", "own.zip").run()
    assert seen == ["prepare.py", "prepare.py", "evaluate.py"]  # both datasets, then the comparison


def test_plan_cannot_overwrite_the_current_model(tmp_path):
    with pytest.raises(SystemExit, match="new plan name"):
        plan(tmp_path, Scripts({}), "--current", "plan")
