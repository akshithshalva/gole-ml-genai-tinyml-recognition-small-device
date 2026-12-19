from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import random
import csv
random.seed(42)
FONT_PATH = Path(
    "node_modules/@esetu-solutions/gole-number-system-fonts/"
    "fonts/PUA/GoleStandard_PUA.ttf"
)
OUTPUT = Path("data/synthetic_gole/train")
IMAGE_DIR = OUTPUT / "images"
IMAGE_DIR.mkdir(parents=True, exist_ok=True)
if not FONT_PATH.exists():
    raise FileNotFoundError(FONT_PATH)
font = ImageFont.truetype(str(FONT_PATH), 72)
BASE = 0xE441
records = []
for target in ["44", "87"]:
    for index in range(50):
        count = random.randint(2, 6)
        tokens = [f"{random.randint(0, 99):02d}" for _ in range(count)]
        tokens[random.randrange(count)] = target
        text = "".join(chr(BASE + int(token)) for token in tokens)
        image = Image.new("RGB", (967, 202), "white")
        draw = ImageDraw.Draw(image)
        draw.text(
            (random.randint(20, 80), random.randint(25, 65)),
            text,
            font=font,
            fill="black"
        )
        filename = f"{target}_{index + 1:03d}.png"
        image.save(IMAGE_DIR / filename)
        records.append({
            "file": f"images/{filename}",
            "target_glyph": target,
            "gole_glyphs": " ".join(tokens),
            "split": "train",
            "source": "synthetic_official_font"
        })
manifest = OUTPUT / "synthetic_labels.csv"
with manifest.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=records[0].keys())
    writer.writeheader()
    writer.writerows(records)
print("Synthetic examples generated:", len(records))
print("Glyph 44:", sum(r["target_glyph"] == "44" for r in records))
print("Glyph 87:", sum(r["target_glyph"] == "87" for r in records))
print("Manifest:", manifest)
