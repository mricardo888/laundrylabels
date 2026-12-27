"""Exercise the public output format and parser without any model files."""

import json
import unittest

from carelabel_reader.parser import parse_composition
from carelabel_reader.types import Fiber, Line, Result, Symbol


def lines(*texts):
    return [Line(text, 0.9, (1, y, 20, y + 1)) for y, text in enumerate(texts)]


class CompositionTests(unittest.TestCase):
    def test_sections_and_reading_order(self):
        fibers, warnings = parse_composition(
            lines(
                "SHELL: 80% COTTON 20% POLYESTER",
                "Lining: polyester 100%",
                "Made in China",
            )
        )
        self.assertEqual(
            fibers,
            [
                Fiber("shell", "cotton", 80, [1]),
                Fiber("shell", "polyester", 20, [1]),
                Fiber("lining", "polyester", 100, [2]),
            ],
        )
        self.assertEqual(warnings, [])

    def test_wrapped_and_decimal(self):
        fibers, warnings = parse_composition(
            lines(
                "Outer shell",
                "98,5 %",
                "organic cotton",
                "Spandex",
                "1.5%",
            )
        )
        self.assertEqual(
            fibers,
            [
                Fiber("shell", "cotton", 98.5, [2, 3]),
                Fiber("shell", "elastane", 1.5, [4, 5]),
            ],
        )
        self.assertEqual(warnings, [])

    def test_compact_and_fullwidth(self):
        for text in (
            "COTTON８０％ POLYESTER２０％",
            "80%COTTON20%POLYESTER",
            "80% cotton,20% recycled polyester",
        ):
            with self.subTest(text=text):
                self.assertEqual(
                    parse_composition(lines(text)),
                    (
                        [
                            Fiber("main", "cotton", 80, [1]),
                            Fiber("main", "polyester", 20, [1]),
                        ],
                        [],
                    ),
                )

    def test_aliases_and_repeated_translations(self):
        self.assertEqual(
            parse_composition(lines("60% cotton / coton 40% polyester", "40% poliéster 60% algodón")),
            (
                [
                    Fiber("main", "cotton", 60, [1]),
                    Fiber("main", "polyester", 40, [1]),
                ],
                [],
            ),
        )

    def test_different_blends_require_review(self):
        result, warnings = parse_composition(
            lines("60% cotton 40% polyester", "70% cotton 30% polyester")
        )
        self.assertEqual(len(result), 4)
        self.assertIn("composition_total:main", warnings)
        self.assertIn("composition_repeated_fiber:main", warnings)

    def test_no_automatic_balance_or_rounding(self):
        result, warnings = parse_composition(lines("Shell 88% Polyester", "Cotton"))
        self.assertEqual(result, [Fiber("shell", "polyester", 88, [1])])
        self.assertIn("composition_total:shell", warnings)
        self.assertIn("composition_ambiguous:shell", warnings)

    def test_never_join_across_headings_or_other_text(self):
        for case in [
            ("SHELL 100%", "LINING COTTON"),
            ("COTTON", "WASH AT 30 C", "100%"),
            ("80%", "", "Cotton"),
            ("100% unknown cotton",),
            ("COTTON 60% POLYESTER",),
            ("100 COTTON",),
        ]:
            with self.subTest(case=case):
                result, warnings = parse_composition(lines(*case))
                self.assertEqual(result, [])
                self.assertIn("composition_not_found", warnings)

    def test_bad_numbers_do_not_become_real_percentages(self):
        for number in ("0", "-15", "−30", "101", "1O0", "2O", "2500", "1.2.3", "2,3.5"):
            with self.subTest(number=number):
                result, warnings = parse_composition(lines(f"{number}% cotton"))
                self.assertEqual(result, [])
                self.assertIn("composition_invalid_percentage:1", warnings)

    def test_no_text(self):
        self.assertEqual(parse_composition([]), ([], ["composition_not_found"]))

    def test_json_detached_and_ids(self):
        source = lines("Cotton:", "100%")
        fibers, warnings = parse_composition(source)
        result = Result([Symbol("do_not_bleach", 0.92, (3, 4, 5, 6))], source, fibers, warnings)
        data = result.to_dict()
        self.assertEqual(data, json.loads(json.dumps(data)))
        self.assertEqual(data["raw_text"], "Cotton:\n100%")
        self.assertEqual(data["lines"][1]["id"], 2)
        self.assertEqual(data["symbols"][0]["box_xyxy"], [3, 4, 5, 6])
        data["composition"][0]["line_ids"].clear()
        self.assertEqual(result.composition[0].line_ids, [1, 2])


def test_compact_ocr_headings():
    fibers, warnings = parse_composition(
        lines("OUTERFABRIC", "95%COTTON5%ELASTANE", "INNERLINING", "100%POLYESTER")
    )
    assert [(item.section, item.fiber) for item in fibers] == [
        ("shell", "cotton"),
        ("shell", "elastane"),
        ("lining", "polyester"),
    ]
    assert not warnings


def test_cjk_fibers_sections_and_modifiers():
    fibers, warnings = parse_composition(
        lines(
            "表地 ポリエステル 80% 綿 20%",
            "裏地 キュプラ 100%",
            "中綿 ダウン 90% フェザー 10%",
        )
    )
    assert [(f.section, f.fiber, f.percent) for f in fibers] == [
        ("shell", "polyester", 80.0),
        ("shell", "cotton", 20.0),
        ("lining", "cupro", 100.0),
        ("filling", "down", 90.0),
        ("filling", "feather", 10.0),
    ]
    assert not warnings

    assert parse_composition(lines("再生ポリエステル100%")) == (
        [Fiber("main", "polyester", 100.0, [1])],
        [],
    )

    fibers, warnings = parse_composition(lines("面料：95%棉，5%氨纶", "里料 100%聚酯纤维"))
    assert [(f.section, f.fiber, f.percent) for f in fibers] == [
        ("shell", "cotton", 95.0),
        ("shell", "elastane", 5.0),
        ("lining", "polyester", 100.0),
    ]
    assert not warnings

    fibers, warnings = parse_composition(lines("겉감 면 100%", "안감 폴리에스터 100%"))
    assert [(f.section, f.fiber, f.percent) for f in fibers] == [
        ("shell", "cotton", 100.0),
        ("lining", "polyester", 100.0),
    ]
    assert not warnings


def test_exclusive_of_trim_and_prose_do_not_warn():
    assert parse_composition(lines("EXCLUSIVE OF TRIM", "100% COTTON")) == (
        [Fiber("main", "cotton", 100.0, [2])],
        [],
    )
    fibers, warnings = parse_composition(
        lines("100% COTTON", "WASH COLD, IRON FACE DOWN", "毛羽立ちに注意")
    )
    assert fibers == [Fiber("main", "cotton", 100.0, [1])]
    assert not warnings

    # Real stranded tokens without prose words still trigger ambiguity warnings.
    assert parse_composition(lines("100 COTTON")) == (
        [],
        ["composition_ambiguous:main", "composition_not_found"],
    )
