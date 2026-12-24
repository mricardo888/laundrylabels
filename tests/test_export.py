import numpy as np
import pytest

pytest.importorskip("scipy", reason="Export checks run in the Colab training environment")

from training.export import compare


def outputs(*rows):
    """Each row is a box center and its (class 0, class 1) logits."""
    boxes = np.array([[[c, c, 0.1, 0.1] for c, *_ in rows]], np.float32)
    return boxes, np.array([[[a, b, 0] for _, a, b in rows]], np.float32)


BASE = [(0.2, 4, -5), (0.6, -5, 3), (0.9, -8, -8)]


def test_order_and_background_proposals_do_not_matter():
    moved = [BASE[1], (0.1, -7, -8), BASE[0]]
    assert compare(outputs(*BASE), outputs(*moved), 2) == (0, 0)


def test_no_detections_is_valid():
    background = outputs((0.5, -8, -8))
    assert compare(background, background, 2) == (0, 0)


@pytest.mark.parametrize(
    "changed",
    [
        [(0.21, 4, -5), *BASE[1:]],
        [(0.2, -5, 4), *BASE[1:]],
        [(0.2, -8, -8), *BASE[1:]],
    ],
)
def test_changed_detections_fail(changed):
    with pytest.raises(ValueError, match="parity failed"):
        compare(outputs(*BASE), outputs(*changed), 2)


def logit(p):
    return float(np.log(p / (1 - p)))


def faint_rows(n):
    return [(0.01 * i, logit(0.06 + 0.001 * i), -8) for i in range(n)]


@pytest.mark.parametrize("cutoff", [0.05, 0.5])
def test_scores_on_either_side_of_a_cutoff_match(cutoff):
    below, above = (0.4, logit(cutoff - 0.0004), -8), (0.4, logit(cutoff + 0.0004), -8)
    for a, b in ((below, above), (above, below)):
        worst, faint = compare(outputs(*BASE, a), outputs(*BASE, b), 2)
        assert 0 < worst < 0.001 and faint == 0


def test_one_extra_faint_detection_is_reported_not_fatal():
    """The Colab setup check of 2026-12-24 found 74 and 75 detections above 5%."""
    rows = [*BASE, *faint_rows(72)]
    extra, background = (0.95, logit(0.08), -8), (0.95, -8, -8)
    for a, b in ((background, extra), (extra, background)):
        assert compare(outputs(*rows, a), outputs(*rows, b), 2) == (0, 1)


def test_many_faint_differences_fail():
    rows = faint_rows(72)
    shifted = [(c + 0.3, a, b) for c, a, b in rows[:20]] + rows[20:]
    with pytest.raises(ValueError, match="above 5% differ"):
        compare(outputs(*rows), outputs(*shifted), 2)


def test_extra_final_detection_fails():
    rows = [*BASE, (0.4, -8, -8)]
    more = [*BASE, (0.4, logit(0.6), -8)]
    for a, b in ((rows, more), (more, rows)):
        with pytest.raises(ValueError, match="final detections"):
            compare(outputs(*a), outputs(*b), 2)
