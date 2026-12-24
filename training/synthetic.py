"""Generate original, deterministic care-symbol fixtures for the Colab smoke test."""

import math
import random
from functools import lru_cache

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont, ImageOps

GROUPS = (
    ("wash_30", "wash_40", "wash_50", "wash_60", "wash_90", "hand_wash", "do_not_wash"),
    ("bleach", "do_not_bleach"),
    ("tumble_dry", "do_not_tumble_dry"),
    ("iron_low", "iron_medium", "iron_high", "do_not_iron"),
    ("dry_clean", "do_not_dry_clean"),
)


@lru_cache(maxsize=128)
def font(n):
    return ImageFont.load_default(size=n)


def icon(name, stroke, rng):
    image = Image.new("L", (120, 120))
    draw = ImageDraw.Draw(image)

    def line(*points):
        draw.line(points, fill=255, width=stroke, joint="curve")

    if "wash" in name:
        line((7, 23), (21, 95), (99, 95), (113, 23))
        line(*[(x, 38 + 4 * math.sin(x / 5)) for x in range(11, 110)])
        if name.startswith("wash_"):
            draw.text((60, 65), name[-2:], anchor="mm", font=font(rng.randint(39, 48)), fill=255)
            for k in range(rng.choice([0, 0, 0, 1, 2])):
                line((18, 103 + 10 * k), (102, 103 + 10 * k))
        elif name == "hand_wash":
            draw.polygon([(66, 11), (92, 16), (73, 58), (52, 76), (28, 61), (49, 32)], fill=255)
            for i in range(4):
                line((34 + 8 * i, 52 + 4 * i), (22 + 9 * i, 70 + 4 * i))
    elif "bleach" in name:
        line((60, 11), (111, 101), (9, 101), (60, 11))
    elif "iron" in name:
        line((6, 91), (109, 91), (94, 30), (38, 30))
        line((100, 51), (49, 51), (26, 58), (6, 91))
        dots = {"iron_low": 1, "iron_medium": 2, "iron_high": 3}.get(name, 0)
        for k in range(dots):
            x = 62 + 20 * (k - (dots - 1) / 2)
            draw.ellipse((x - 5, 66, x + 5, 76), fill=255)
    else:
        draw.ellipse((13, 13, 107, 107), outline=255, width=stroke)
        if "tumble" in name:
            draw.rectangle((7, 7, 113, 113), outline=255, width=stroke)
            if not name.startswith("do_not"):
                for x in rng.choice([[60], [47, 73]]):
                    draw.ellipse((x - 7, 53, x + 7, 67), fill=255)
        elif name == "dry_clean":
            draw.text((60, 57), rng.choice("PF"), font=font(57), anchor="mm", fill=255)
    if name.startswith("do_not"):
        line((9, 9), (111, 111))
        line((9, 111), (111, 9))
    return image


def generate(count=48, seed=42):
    """Yield PIL images and lists of (class, x, y, w, h) in pixel coordinates."""
    rng = random.Random(seed)
    for i in range(count):
        paper, ink = rng.randint(192, 255), rng.randint(4, 75)
        frame = Image.new("L", (720, 540), rng.randint(20, 170))
        draw = ImageDraw.Draw(frame)
        left, top = rng.randint(12, 56), rng.randint(10, 60)
        draw.rectangle((left, top, 720 - left, 540 - top), fill=paper)
        y = rng.randint(205, 295)
        step = rng.randint(82, 117)
        start = (720 - step * 5) // 2
        boxes = []
        for j, group in enumerate(GROUPS):
            if i % 17 == 16:
                break
            name = group[i % len(group)] if i < 9 else rng.choice(group)
            symbol = icon(name, rng.randint(4, 8), rng)
            size = step - rng.randint(8, 21)
            symbol = symbol.resize((size, size), Image.Resampling.LANCZOS)
            x, yy = start + j * step, y + rng.randint(-5, 5)
            frame.paste(ink, (x, yy, x + size, yy + size), symbol)
            l, t, r, b = symbol.point(lambda v: 255 if v > 70 else 0).getbbox()
            boxes.append((name, x + l, yy + t, r - l, b - t))
        for xy, text, pixels in [
            ((360, 101), rng.choice(["SHELL", "OUTER FABRIC", "MADE IN ITALY", "SIZE M"]), 32),
            (
                (360, 157),
                rng.choice(["100% COTTON", "70% WOOL  30% SILK", "95% COTTON  5% ELASTANE"]),
                rng.randint(23, 36),
            ),
            (
                (360, 455),
                rng.choice(["WASH WITH LIKE COLORS", "STYLE 4281    RN 02321", "EXCLUSIVE OF TRIM"]),
                rng.randint(19, 29),
            ),
        ]:
            draw.text(xy, text, font=font(pixels), fill=ink, anchor="mm")
        if rng.random() < 0.25:
            frame = ImageOps.invert(frame)
        frame = frame.filter(ImageFilter.GaussianBlur(rng.uniform(0, 1.2)))
        yield frame.convert("RGB"), boxes


# --- Targeted training examples -------------------------------------------------------------------
# Drawn labels for symbol styles the real training photos cover poorly: dots instead of numbers,
# filled or striped triangles, older Japanese and Korean drawings, and labels without any symbols.

STYLES = ("number", "dots", "both", "japanese", "korean")
_SIDE = 240
_TUB_DOTS = {"wash_30": 1, "wash_40": 2, "wash_50": 3, "wash_60": 4, "wash_90": 6}
_IRON_DOTS = {"iron_low": 1, "iron_medium": 2, "iron_high": 3}
_TARGET_GROUPS = (
    (("wash_30", 4), ("wash_40", 6), ("wash_50", 2), ("wash_60", 2), ("wash_90", 1), ("do_not_wash", 2)),
    (("do_not_bleach", 5), ("bleach", 3)),
    (("tumble_dry", 5), ("do_not_tumble_dry", 2), ("dry_method", 3)),
    (("iron_low", 4), ("iron_medium", 4), ("iron_high", 2), ("do_not_iron", 3)),
    (("dry_clean", 5), ("do_not_dry_clean", 3)),
)


def _dots(draw, count, cx, cy, r, gap):
    rows = [3, 3] if count == 6 else [2, 2] if count == 4 else [count]
    for j, n in enumerate(rows):
        y = cy + (j - (len(rows) - 1) / 2) * gap
        for i in range(n):
            x = cx + (i - (n - 1) / 2) * gap
            draw.ellipse((x - r, y - r, x + r, y + r), fill=255)


def _scribble(draw, box, rng, width):
    """Small strokes standing in for Japanese or Korean characters inside a symbol."""
    x1, y1, x2, y2 = box
    cells = 3
    step = (x2 - x1) / cells
    for i in range(cells):
        for _ in range(3):
            a = (x1 + step * (i + rng.uniform(0.1, 0.9)), rng.uniform(y1, y2))
            b = (x1 + step * (i + rng.uniform(0.1, 0.9)), rng.uniform(y1, y2))
            draw.line((a, b), fill=255, width=width)


def targeted_icon(name, style, rng):
    """Return (symbol mask, cross mask). They are separate because some labels print the cross in red."""
    s = _SIDE
    body, cross = Image.new("L", (s, s + 50)), Image.new("L", (s, s + 50))
    draw, over = ImageDraw.Draw(body), ImageDraw.Draw(cross)
    w = rng.randint(8, 16)
    asian = style in ("japanese", "korean")
    filled = name == "do_not_bleach" and not asian and rng.random() < 0.4

    def line(*points, width=w):
        draw.line(points, fill=255, width=width, joint="curve")

    if name.startswith("wash_") or name == "do_not_wash":
        digits = name[-2:]
        if asian and name != "do_not_wash":  # washing machine drawing
            draw.rectangle((42, 14, 198, 226), outline=255, width=w)
            line((42, 62), (198, 62))
            draw.ellipse((150, 28, 170, 48), outline=255, width=max(4, w // 2))
            draw.text((120, 146), digits, anchor="mm", font=font(rng.randint(72, 92)), fill=255)
        else:
            line((14, 40), (42, 200), (198, 200), (226, 40))
            waves = rng.choice([2, 3])
            line(
                *[
                    (x, 66 + 10 * math.sin((x - 20) / 200 * waves * 2 * math.pi))
                    for x in range(20, 221, 4)
                ]
            )
            if name != "do_not_wash":
                number, dots = style != "dots", style in ("dots", "both")
                if number:
                    text = digits + rng.choice(["", "°", "°C", "C"])
                    size = rng.randint(64, 84) - (12 if len(text) > 3 else 0) - (12 if dots else 0)
                    draw.text((120, 118 if dots else 134), text, anchor="mm", font=font(size), fill=255)
                if dots:
                    few = _TUB_DOTS[name] <= 3
                    r = rng.randint(8, 11) if number else rng.randint(11, 15)
                    if not number or few:
                        _dots(draw, _TUB_DOTS[name], 120, 170 if number else 134, r, 3 * r)
                for k in range(rng.choice([0, 0, 0, 1, 1, 2])):
                    line((38, 222 + 22 * k), (202, 222 + 22 * k), width=max(6, w - 3))
    elif name.endswith("bleach"):
        if asian:  # flask
            line((96, 20), (96, 62), (22, 214), (218, 214), (144, 62), (144, 20))
            _scribble(draw, (72, 128, 168, 196), rng, max(4, w // 3))
        else:
            corners = [(120, 24), (222, 212), (18, 212)]
            line(*corners, corners[0], corners[1])
            if filled:
                draw.polygon(corners, fill=255)
            elif name == "bleach" and rng.random() < 0.6:
                line((120, 212), (164, 118))
                line((74, 212), (142, 78))
            elif rng.random() < 0.15:
                draw.text((120, 160), "Cl", anchor="mm", font=font(64), fill=255)
    elif "iron" in name:
        line((12, 196), (222, 196), (190, 62), (80, 62))
        line((204, 110), (100, 110), (48, 132), (12, 196))
        level = _IRON_DOTS.get(name)
        if level and style == "japanese" and name == "iron_medium":
            draw.rectangle((104, 134, 156, 164), outline=255, width=6)  # the character for "medium"
            line((130, 122), (130, 186), width=6)
        elif level and style == "korean":
            draw.text((130, 154), str(level), anchor="mm", font=font(58), fill=255)
        elif level:
            _dots(draw, level, 128, 154, rng.randint(9, 13), 36)
        if asian and rng.random() < 0.5:
            line(*[(x, 216 + 6 * math.sin(x / 14)) for x in range(20, 216, 4)], width=max(5, w // 2))
    elif "tumble" in name or name == "dry_method":
        draw.rectangle((14, 14, 226, 226), outline=255, width=w)
        if "tumble" in name:
            pad = rng.choice([22, 32])
            draw.ellipse((pad, pad, 240 - pad, 240 - pad), outline=255, width=w)
            if name == "tumble_dry":
                _dots(draw, rng.choice([0, 1, 1, 2, 2, 3]), 120, 120, rng.randint(11, 16), 42)
                for k in range(rng.choice([0, 0, 0, 1, 2])):
                    line((24, 244 + 18 * k), (216, 244 + 18 * k), width=max(6, w - 3))
        else:
            kind = rng.choice(["drip", "line", "flat", "hang"])
            if kind == "drip":
                for x in (76, 120, 164):
                    line((x, 60), (x, 180))
            elif kind == "line":
                draw.arc((14, -50, 226, 90), 0, 180, fill=255, width=w)
            elif kind == "flat":
                line((60, 120), (180, 120))
            else:
                line((120, 50), (120, 190))
    else:  # professional care
        draw.ellipse((16, 16, 224, 224), outline=255, width=w)
        if asian:
            line(*[(x, 146 + 9 * math.sin(x / 13)) for x in range(24, 218, 4)], width=max(6, w - 3))
            _scribble(draw, (66, 66, 174, 122), rng, max(5, w // 2))
        elif name == "dry_clean":
            draw.text((120, 116), rng.choice("PPPFFAW"), anchor="mm", font=font(120), fill=255)
            if rng.random() < 0.25:
                line((44, 244), (196, 244), width=max(6, w - 3))
    if name.startswith("do_not"):
        reach = 4 if filled else rng.choice([4, 4, 26])  # a filled shape hides a short cross
        thick = max(7, w - rng.randint(0, 4))
        over.line((reach, reach + 6, s - reach, s - reach), fill=255, width=thick)
        over.line((reach, s - reach, s - reach, reach + 6), fill=255, width=thick)
    return body, cross


def _fabric(size, rng):
    """A plain woven-looking background in a random color."""
    base = [rng.randint(15, 235) for _ in range(3)]
    noise = random.Random(rng.random())
    tile = Image.new("RGB", (48, 48))
    tile.putdata(
        [
            tuple(max(0, min(255, c + d + (12 if (x + y) % 4 < 2 else -12))) for c in base)
            for y in range(48)
            for x in range(48)
            for d in [noise.randint(-16, 16)]
        ]
    )
    out = Image.new("RGB", size)
    for x in range(0, size[0], 48):
        for y in range(0, size[1], 48):
            out.paste(tile, (x, y))
    return out


_TEXT = (
    "100% COTTON", "65% POLYESTER 35% COTTON", "MADE IN PORTUGAL", "WASH INSIDE OUT", "SIZE M",
    "MACHINE WASH COLD", "DO NOT BLEACH", "WARM IRON IF NEEDED", "TUMBLE DRY LOW", "RN 41381",
    "100% BAUMWOLLE", "LAVER A 30 AVEC COULEURS", "KEEP AWAY FROM FIRE", "EXCLUSIVE OF TRIM",
)  # fmt: skip
_MARKS = ("S", "M", "L", "XL", "38", "40", "3", "R", "NOVA", "ALBA", "KRONE", "UK 12")


def generate_targeted(count=300, seed=42):
    """Yield (RGB image, boxes) like generate(), covering the styles listed above.

    One label in four has no symbols, only text and brand marks, and so yields no boxes.
    """
    rng = random.Random(seed)
    for i in range(count):
        width, height = rng.choice([(720, 540), (540, 720), (640, 640), (800, 600)])
        frame = _fabric((width, height), rng)
        draw = ImageDraw.Draw(frame)
        left, top = rng.randint(10, 90), rng.randint(10, 90)
        dark = rng.random() < 0.3
        paper = tuple(rng.randint(5, 80) if dark else rng.randint(205, 255) for _ in range(3))
        ink = tuple(rng.randint(205, 255) if dark else rng.randint(0, 90) for _ in range(3))
        draw.rectangle((left, top, width - left, height - top), fill=paper)
        inner = width - 2 * left - 24
        y = top + rng.randint(14, 40)

        def text_lines(n, y):
            for _ in range(n):
                size = rng.randint(15, 30)
                line = rng.choice(_TEXT)
                if y + size > height - top - 6 or draw.textlength(line, font=font(size)) > inner:  # noqa: B023
                    continue
                draw.text((width / 2, y), line, anchor="ma", font=font(size), fill=ink)  # noqa: B023
                y += round(size * 1.3)
            return y

        boxes = []
        if i % 4 == 3:
            y = text_lines(rng.randint(0, 5), y)
            for _ in range(rng.randint(1, 3)):
                mark, size = rng.choice(_MARKS), rng.randint(30, 90)
                span = draw.textlength(mark, font=font(size))
                if y + size * 1.5 > height - top or span + size > inner:
                    continue
                x = rng.uniform(left + 12 + size / 2, width - left - 12 - size / 2 - span)
                draw.text((x, y + size * 0.2), mark, font=font(size), fill=ink)
                frame_kind = rng.choice(["none", "none", "circle", "box"])
                area = (x - size * 0.3, y, x + span + size * 0.3, y + size * 1.4)
                if frame_kind == "circle" and len(mark) == 2:  # a lone P or F would be a real symbol
                    draw.ellipse(area, outline=ink, width=3)
                elif frame_kind == "box":
                    draw.rectangle(area, outline=ink, width=3)
                y += round(size * 1.6)
            y = text_lines(3, y)
        else:
            y = text_lines(rng.randint(0, 3), y)
            for _ in range(rng.choice([1, 1, 1, 2])):
                style = rng.choices(STYLES, (3, 4, 2, 2, 2))[0]
                groups = rng.sample(_TARGET_GROUPS, rng.choice([3, 4, 5, 5, 5]))
                if rng.random() < 0.7:
                    groups.sort(key=_TARGET_GROUPS.index)
                pitch = inner / len(groups)
                side = round(min(math.exp(rng.uniform(math.log(26), math.log(150))), pitch / 1.12))
                if y + side * 1.3 > height - top - 6:
                    break
                pitch = min(pitch, side * rng.uniform(1.12, 1.6))
                x = left + 12 + rng.uniform(0, inner - pitch * len(groups))
                red = rng.random() < 0.12 and not dark
                for group in groups:
                    name = rng.choices([n for n, _ in group], [k for _, k in group])[0]
                    scale = (side, round(side * (_SIDE + 50) / _SIDE))
                    body, cross = (
                        m.resize(scale, Image.Resampling.LANCZOS)
                        for m in targeted_icon(name, style, rng)
                    )
                    at = (round(x), round(y + rng.uniform(0, side * 0.05)))
                    frame.paste(Image.new("RGB", scale, ink), at, body)
                    frame.paste(Image.new("RGB", scale, (205, 25, 35) if red else ink), at, cross)
                    l, t, r, b = (
                        ImageChops.lighter(body, cross).point(lambda v: 255 * (v > 70)).getbbox()
                    )
                    boxes.append((name, at[0] + l, at[1] + t, r - l, b - t))
                    x += pitch
                y = round(y + side * 1.35)
            y = text_lines(rng.randint(0, 4), y + 6)
        if rng.random() < 0.7:  # cut most of the empty label below the last line
            frame = frame.crop((0, 0, width, min(height, max(width * 2 // 3, y + rng.randint(12, 140)))))
        yield frame.filter(ImageFilter.GaussianBlur(rng.uniform(0, 1.1))), boxes
