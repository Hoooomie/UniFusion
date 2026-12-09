"""Check low-frequency background tone on six already selected M3FD scenes."""
import ast
import csv
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter

from screen import ANNOTATIONS, OUTPUT, SOURCES, region

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def load(path):
    with Image.open(path) as source:
        return source.convert("RGB")


def protection(scene, shape):
    """Smooth the union of dilated object boxes to protect known objects."""
    mask = np.zeros(shape, dtype=np.float32)
    h, w = shape
    for obj in ET.parse(ANNOTATIONS / f"{scene}.xml").findall("object"):
        x0, y0, x1, y1 = (int(obj.findtext("bndbox/" + name))
                          for name in ("xmin", "ymin", "xmax", "ymax"))
        margin = 8
        mask[max(0, y0 - margin):min(h, y1 + margin),
             max(0, x0 - margin):min(w, x1 + margin)] = 1
    return gaussian_filter(mask, 12)


def measure(image, torso, flank):
    gray = np.asarray(image.convert("L"))
    foreground = float(np.median(region(gray, torso)))
    background = float(np.median(region(gray, flank)))
    return foreground, background, foreground - background


def main():
    with (OUTPUT / "selected-scenes.csv").open(newline="") as stream:
        selected = list(csv.DictReader(stream))
    names = ("Original 4:1", "Tone change everywhere", "Tone change with boxes protected")
    board = Image.new("RGB", (1176, 76 + len(selected) * 300), "#f3f6f9")
    brush = ImageDraw.Draw(board)
    regular = ImageFont.truetype(FONT, size=16)
    bold = ImageFont.truetype(FONT, size=21)
    brush.text((14, 8), "M3FD | Low-frequency tone intervention (no retraining)", font=bold, fill="#1a2835")
    for j, name in enumerate(names):
        brush.text((14 + 386*j, 44), name, font=regular, fill="#1a2835")

    output = []
    for i, row in enumerate(selected):
        key = row["id"]
        box, torso, flank = (ast.literal_eval(row[name]) for name in ("box", "torso", "background"))
        x0,y0,x1,y1 = box
        vis,fused = (load(SOURCES[name] / f"{key}.png") for name in ("vis", "fusion"))
        yf,yv = (np.asarray(im.convert("L"), dtype=np.float32) for im in (fused, vis))
        assert yf.shape == yv.shape
        fused_rgb = np.asarray(fused, dtype=np.float32)
        # Fixed settings for all scenes. Changing every RGB channel by the same
        # amount preserves channel differences except where values are clipped.
        correction = np.clip(.25 * (gaussian_filter(yf, 12) - gaussian_filter(yv, 12)), 0, 35)
        protected = correction * (1 - protection(key, yf.shape))
        assert np.isfinite(protected).all()
        versions = [fused, *(Image.fromarray(np.rint(np.clip(fused_rgb - delta[..., None], 0, 255)).astype("uint8"))
                             for delta in (correction, protected))]
        w,h = fused.size
        bw,bh = x1-x0,y1-y0
        crop = (max(0, round(x0-1.05*bw)), max(0, round(y0-.14*bh)),
                min(w, round(x1+1.05*bw)), min(h, round(y1+.14*bh)))
        y = 75 + i*300
        brush.text((14,y), f"{key}  |  pedestrian {row['person']}  |  {row['flank']} flank", font=regular, fill="#1a2835")
        for j,(mode,im) in enumerate(zip(("original","unmasked","protected"), versions)):
            rgb = im.crop(crop)
            scale = min(360 / rgb.width, 245 / rgb.height)
            rgb = rgb.resize((round(rgb.width*scale),round(rgb.height*scale)), Image.Resampling.LANCZOS)
            x = 14 + 386*j
            board.paste(rgb, (x + (360-rgb.width)//2,y+25+(245-rgb.height)//2))
            fg,bg,gap = measure(im,torso,flank)
            brush.text((x,y+274), f"Torso {fg:g}  |  Flank {bg:g}  |  Signed gap {gap:+g}",
                       font=regular, fill="#1a2835")
            output.append(dict(id=key, person=row["person"], flank=row["flank"], variant=mode,
                               torso_luma=fg, flank_luma=bg, signed_gap=gap, absolute_gap=abs(gap)))
    board.save(OUTPUT / "tone-intervention.jpg", quality=92, optimize=True)
    with (OUTPUT / "tone-intervention.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    assert len(output) == 18


if __name__ == "__main__":
    main()
