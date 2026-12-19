from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
font_path = Path(
    "node_modules/@esetu-solutions/gole-number-system-fonts/"
    "fonts/PUA/GoleStandard_PUA.ttf"
)
if not font_path.exists():
    raise FileNotFoundError(font_path)
base = 0xE441
cell_w, cell_h = 110, 90
cols, rows = 10, 10
image = Image.new("RGB", (cols * cell_w, rows * cell_h), "white")
draw = ImageDraw.Draw(image)
glyph_font = ImageFont.truetype(str(font_path), 48)
label_font = ImageFont.truetype("arial.ttf", 16)
for number in range(100):
    row, col = divmod(number, cols)
    x, y = col * cell_w, row * cell_h
    glyph = chr(base + number)
    draw.text((x + 30, y + 5), glyph, font=glyph_font, fill="black")
    draw.text((x + 42, y + 65), f"{number:02d}", font=label_font, fill="blue")
output = Path("results/gole_100_glyph_contact_sheet.png")
output.parent.mkdir(exist_ok=True)
image.save(output)
print("Generated all 100 official PUA glyph samples.")
print("Saved:", output)
