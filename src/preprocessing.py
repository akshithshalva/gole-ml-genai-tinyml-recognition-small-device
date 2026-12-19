"""Conservative text-region crop and fixed-shape preprocessing."""
from __future__ import annotations
import numpy as np
from PIL import Image, ImageOps

IMAGE_H, IMAGE_W = 64, 512

def load_gray(path):
    return Image.open(path).convert("L")

def crop_ink(image: Image.Image, threshold: int = 245, margin: int = 12):
    """Crop to dark ink while retaining a safety margin; never changes glyph artwork."""
    im = ImageOps.autocontrast(image.convert("L"))
    arr = np.asarray(im)
    mask = arr < threshold
    if not mask.any():
        return im
    ys, xs = np.where(mask)
    x0, x1 = max(0, int(xs.min())-margin), min(im.width, int(xs.max())+margin+1)
    y0, y1 = max(0, int(ys.min())-margin), min(im.height, int(ys.max())+margin+1)
    return im.crop((x0, y0, x1, y1))

def preprocess_path(path, height=IMAGE_H, width=IMAGE_W):
    im = crop_ink(load_gray(path))
    # Preserve aspect ratio and center on white canvas.
    scale = min((width-8)/im.width, (height-8)/im.height)
    nw, nh = max(1, round(im.width*scale)), max(1, round(im.height*scale))
    im = im.resize((nw, nh), Image.Resampling.LANCZOS)
    canvas = Image.new("L", (width, height), 255)
    canvas.paste(im, ((width-nw)//2, (height-nh)//2))
    x = np.asarray(canvas, dtype=np.float32) / 255.0
    # Ink is represented as positive activation.
    return (1.0 - x)[..., None]
