"""Explain only what each supported detector class distinguishes."""

MEANINGS = {
    **{
        f"wash_{n}": f"Maximum wash temperature {n} °C. Check the bars for the cycle."
        for n in (30, 40, 50, 60)
    },
    "wash_90": "Maximum wash temperature 90 or 95 °C. Check the printed number and bars.",
    # Not a detector class. The reader substitutes it when the tub and printed number disagree.
    "wash_unknown": "Wash symbol with conflicting temperature readings. Check the original label.",
    "hand_wash": "Hand wash. Check the printed temperature.",
    "do_not_wash": "Do not wash.",
    "bleach": "Bleaching symbol. Check which agents are allowed.",
    "do_not_bleach": "Do not bleach.",
    "tumble_dry": "Tumble drying symbol. Check the heat setting.",
    "do_not_tumble_dry": "Do not tumble dry.",
    "dry_method": "Drying symbol. Check the label for the method.",
    "iron_low": "Iron at low heat.",
    "iron_medium": "Iron at medium heat.",
    "iron_high": "Iron at high heat.",
    "do_not_iron": "Do not iron.",
    "dry_clean": "Professional cleaning symbol. Check the letter and bars.",
    "do_not_dry_clean": "Do not dry clean.",
}


# The five ISO 3758 care categories, in the order a label prints them.
CATEGORIES = ("washing", "bleaching", "drying", "ironing", "professional_care")


def category(symbol_id: str) -> str | None:
    """Return the care category of a detector class, or None for an unknown class."""
    if symbol_id.startswith("wash_") or symbol_id in ("hand_wash", "do_not_wash"):
        return "washing"
    if symbol_id.endswith("bleach"):
        return "bleaching"
    if symbol_id in ("tumble_dry", "do_not_tumble_dry", "dry_method"):
        return "drying"
    if "iron" in symbol_id:
        return "ironing"
    if symbol_id.endswith("dry_clean"):
        return "professional_care"
    return None


def prohibits(symbol_id: str) -> bool:
    return symbol_id.startswith("do_not_")
