from pathlib import Path
from PIL import Image, ImageDraw
import csv
root = Path("data/synthetic_gole/train")
manifest = root / "synthetic_labels.csv"
with manifest.open(encoding="utf-8") as f:
    records = list(csv.DictReader(f))
selected = records[:10] + records[50:60]
cell_w, cell_h = 500, 125
preview = Image.new("RGB", (cell_w * 2, cell_h * 10), "white")
draw = ImageDraw.Draw(preview)
for i, record in enumerate(selected):
    image_path = root / record["file"]
    image = Image.open(image_path).convert("RGB")
    image.thumbnail((470, 85))
    x = (i % 2) * cell_w + 10
    y = (i // 2) * cell_h
    preview.paste(image, (x, y + 25))
    draw.text(
        (x, y + 5),
        f"Target: {record['target_glyph']} | {record['gole_glyphs']}",
        fill="blue"
    )
output = Path("results/synthetic_gole_preview.png")
output.parent.mkdir(exist_ok=True)
preview.save(output)
print("Preview saved:", output)
print("Preview samples:", len(selected))
