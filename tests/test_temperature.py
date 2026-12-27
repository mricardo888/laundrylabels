import pytest

from carelabel_reader.temperature import check_wash_temperature
from carelabel_reader.types import Line, Symbol

TUB = (135, 222, 221, 300)
INSIDE = (154, 238, 200, 274)


def check(text, box=INSIDE, name="wash_40"):
    symbols, warnings = check_wash_temperature([Symbol(name, 0.59, TUB)], [Line(text, 0.96, box)])
    return symbols[0], warnings


@pytest.mark.parametrize("text", ["30", "30°C", "30°", "30C"])
def test_conflict_withholds_temperature_and_keeps_evidence(text):
    symbol, warnings = check(text)
    assert symbol.id == "wash_unknown" and "conflicting" in symbol.meaning
    assert (symbol.score, symbol.box_xyxy) == (0.59, TUB)
    assert warnings == ["wash_temperature_conflict:40:30"]


@pytest.mark.parametrize("text", ["40", "40°C", "104°F", "104F 40C", "86F", "", "P", "4281", "06"])
def test_agreement_or_no_celsius_number_is_unchanged(text):
    symbol, warnings = check(text)
    assert symbol.id == "wash_40" and not warnings


def test_only_text_inside_a_temperature_tub_counts():
    assert check("30", (300, 238, 346, 274))[0].id == "wash_40"
    assert check("30% WOOL 70% SILK", (20, 238, 600, 274))[0].id == "wash_40"
    assert check("30", name="hand_wash")[0].id == "hand_wash"


def test_input_is_not_modified():
    original = Symbol("wash_40", 0.59, TUB)
    check_wash_temperature([original], [Line("30", 0.96, INSIDE)])
    assert original.id == "wash_40"


def look(reads, name="wash_90", lines=()):
    calls = []

    def read_crop(box):
        calls.append(box)
        return reads

    symbols, warnings = check_wash_temperature([Symbol(name, 0.67, TUB)], list(lines), read_crop)
    return symbols[0].id, warnings, calls


def test_number_read_inside_the_tub_withholds_a_wrong_temperature():
    name, warnings, calls = look([("50C", 0.93)])
    assert name == "wash_unknown" and warnings == ["wash_temperature_conflict:90:50"]
    x1, y1, x2, y2 = TUB
    assert calls and all(x1 <= a < c <= x2 and y1 <= b < d <= y2 for a, b, c, d in calls)


@pytest.mark.parametrize(
    "reads", [[], [("90", 0.9)], [("50", 0.4)], [("406", 0.9)], [("86", 0.9)], [("50F", 0.9)]]
)
def test_agreeing_unsure_or_unlikely_reads_change_nothing(reads):
    assert look(reads)[:2] == ("wash_90", [])


def test_tub_is_only_read_when_needed():
    assert look([("50", 0.9)], lines=[Line("90", 0.96, INSIDE)]) == ("wash_90", [], [])
    assert look([("50", 0.9)], name="hand_wash") == ("hand_wash", [], [])


@pytest.mark.parametrize("text", ["95", "95°C"])
def test_printed_95_agrees_with_wash_90(text):
    symbol, warnings = check(text, name="wash_90")
    assert symbol.id == "wash_90" and not warnings
    assert "95" in symbol.meaning
    assert look([(text, 0.92)])[:2] == ("wash_90", [])


def test_printed_95_still_conflicts_with_other_temperatures():
    symbol, warnings = check("95", name="wash_60")
    assert symbol.id == "wash_unknown" and warnings == ["wash_temperature_conflict:60:95"]
    symbol, warnings = check("95 60", name="wash_90")
    assert symbol.id == "wash_unknown" and warnings == ["wash_temperature_conflict:90:60"]


def test_unicode_degree_units_and_fullwidth_digits():
    assert check("４０℃", name="wash_40") == (Symbol("wash_40", 0.59, TUB), [])
    assert check("70℉", name="wash_40") == (Symbol("wash_40", 0.59, TUB), [])
    symbol, warnings = check("３０℃", name="wash_40")
    assert symbol.id == "wash_unknown" and warnings == ["wash_temperature_conflict:40:30"]
    assert look([("３０℃", 0.92)], name="wash_40")[:2] == (
        "wash_unknown",
        ["wash_temperature_conflict:40:30"],
    )
