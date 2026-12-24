from pathlib import Path

import nbformat

from tools.build_notebook import make


def test_standalone_training_notebook():
    book = nbformat.read(
        Path(__file__).resolve().parents[1] / "notebooks/CareLabel_Colab.ipynb", as_version=4
    )
    nbformat.validate(book)
    assert book == make(), "Rebuild Colab with python tools/build_notebook.py"
    for cell in book.cells:
        if cell.cell_type == "code":
            compile(cell.source, cell.id, "exec")
            assert not cell.outputs


def test_output_is_streamed_and_logged(tmp_path, capsys):
    import sys

    from tools.build_notebook import stream

    script = "print('start'); [print(f'{i}%|bar') for i in range(5)]; print('end'); raise SystemExit(3)"
    log = tmp_path / "log.txt"
    assert stream([sys.executable, "-c", script], tmp_path, log) == 3
    # Only the first progress update within 20 seconds is kept.
    assert log.read_text() == capsys.readouterr().out == "start\n0%|bar\nend\n"


def test_tpu_detection(monkeypatch):
    from tools.build_notebook import detect_tpu

    for key in [k for k in __import__("os").environ if k.startswith("TPU_") or k == "COLAB_TPU_ADDR"]:
        monkeypatch.delenv(key)
    monkeypatch.setattr("glob.glob", lambda pattern: [])
    assert detect_tpu() == ""
    monkeypatch.setenv("COLAB_TPU_ADDR", "")
    assert detect_tpu() == ""
    monkeypatch.setenv("TPU_ACCELERATOR_TYPE", "v6e-1")
    assert detect_tpu() == "TPU v6e-1"
