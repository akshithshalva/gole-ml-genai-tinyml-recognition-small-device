"""Official Gole package integration boundary.

Do not add an independently invented Gole glyph/decimal mapping here.
Replace this adapter only after verifying the official package name, version,
licence, and documented function signatures.
"""

def decimal_to_gole(value: str) -> str:
    raise NotImplementedError(
        "Official decimal_to_gole package/API is not verified. "
        "Install the official eSetu package and wire its documented API here."
    )

def gole_to_decimal(gole_text: str) -> str:
    raise NotImplementedError(
        "Official gole_to_decimal package/API is not verified. "
        "Do not substitute a hand-written mapping."
    )

def render_gole(value: str, font_path: str):
    raise NotImplementedError(
        "Use the unmodified official GoleStandard font and documented package "
        "rendering API once verified."
    )
