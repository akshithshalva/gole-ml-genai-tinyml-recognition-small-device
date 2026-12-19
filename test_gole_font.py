from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
FONT_PATH = Path(
    "node_modules/@esetu-solutions/gole-number-system-fonts/"
    "fonts/PUA/GoleStandard_PUA.ttf"
)
if not FONT_PATH.exists():
    raise FileNotFoundError(FONT_PATH)
# Official PUA conversion rule from the eSetu font README.
GOLE_PUA_BASE = 0xE441
def to_gole_pua(value):
    digits = str(value)
    if len(digits) % 2:
        digits = "0" + digits
    return "".join(
        chr(GOLE_PUA_BASE + int(digits[i:i+2]))
        for i in range(0, len(digits), 2)
    )
font = ImageFont.truetype(str(FONT_PATH), 100)
samples = ["00", "34", "44", "87", "99"]
image = Image.new("RGB", (900, 220), "white")
draw = ImageDraw.Draw(image)
for i, value in enumerate(samples):
    x = 30 + i * 175
    draw.text((x, 20), to_gole_pua(value), font=font, fill="black")
    draw.text((x, 155), value, fill="blue")
Path("results").mkdir(exist_ok=True)
output = "results/gole_font_smoke_test.png"
image.save(output)
print("Font:", FONT_PATH)
print("Rendered samples:", samples)
print("Saved:", output)
