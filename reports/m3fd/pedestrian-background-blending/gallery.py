"""Render aligned per-person crops and inspect the luminance screening rule."""
import argparse
import ast
import csv

from PIL import Image, ImageDraw, ImageFont

from screen import OUTPUT, SOURCES

LABELS = ("Infrared", "Visible", "Original 4:1 fusion")
FIELDS = ("ir_bg", "vis_bg", "fusion_bg", "source_gap", "bg_lift", "ir_pull",
          "fusion_contrast", "ir_contrast", "vis_contrast", "bg_ir_detail_corr", "bg_vis_detail_corr")
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def read_rows():
    with (OUTPUT / "all-pedestrian-flanks.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            for name in FIELDS:
                row[name] = float(row[name])
            for name in ("box", "torso", "background"):
                row[name] = ast.literal_eval(row[name])
            yield row


def choose(rows):
    """Keep brightened, IR-like backgrounds with weak neighboring torso contrast."""
    eligible = [row | {"score": min(row["bg_lift"], 150) / 150 + (24 - row["fusion_contrast"]) / 24}
                for row in rows
                if row["source_gap"] >= 40 and row["bg_lift"] >= 30
                and .55 <= row["ir_pull"] <= 1.5 and row["fusion_contrast"] <= 24]
    per_scene = {}
    for row in sorted(eligible, key=lambda r: (-r["score"], r["id"], r["person"], r["flank"])):
        per_scene.setdefault(row["id"], row)
    return list(per_scene.values())


def paint(rows, path, *, tile=(360, 255), overview=False):
    tw, th = tile
    space = 12
    width = 3 * tw + 4 * space
    header, row_height = (102 if overview else 78), th + 58
    board = Image.new("RGB", (width, header + len(rows) * row_height + 12), "#f2f5f8")
    brush = ImageDraw.Draw(board)
    bold, regular, small = (ImageFont.truetype(FONT, size) for size in (22, 16, 14))
    brush.text((space, 7), "M3FD pedestrian / background separation", fill="#182534", font=bold)
    for j, name in enumerate(LABELS):
        brush.text((space + j * (tw + space), 45), name, fill="#32475d", font=regular)
    if overview:
        brush.text((space, 70), "Cyan: pedestrian box   Red: torso sampling window   Yellow: background sampling window",
                   fill="#32475d", font=small)
    for i, row in enumerate(rows):
        key, person, flank = row["id"], row["person"], row["flank"]
        x0, y0, x1, y1 = row["box"]
        bw, bh = x1 - x0, y1 - y0
        y = header + i * row_height
        brush.text((space, y), f"{key}   person {person}   {flank} flank", font=regular, fill="#182534")
        for j, (mode, folder) in enumerate(SOURCES.items()):
            dx = space + j * (tw + space)
            with Image.open(folder / f"{key}.png") as im:
                rgb = im.convert("RGB")
            if not overview:
                crop = (max(0, round(x0 - .85*bw)), max(0, round(y0 - .12*bh)),
                        min(rgb.width, round(x1 + .85*bw)), min(rgb.height, round(y1 + .12*bh)))
                rgb = rgb.crop(crop)
            scale = min(tw / rgb.width, th / rgb.height)
            rgb = rgb.resize((round(scale*rgb.width),round(scale*rgb.height)), Image.Resampling.LANCZOS)
            px, py = dx + (tw-rgb.width)//2, y + 23 + (th-rgb.height)//2
            board.paste(rgb, (px, py))
            if overview:
                for name,color in (("box","#1ae6ff"),("torso","#ff5656"),("background","#ffdc4d")):
                    xa,ya,xb,yb = row[name]
                    brush.rectangle((px+xa*scale,py+ya*scale,px+xb*scale,py+yb*scale),outline=color,width=2)
            score = f"Torso contrast {row[f'{mode}_contrast']:.1f}  |  Flank L {row[f'{mode}_bg']:.1f}"
            brush.text((dx, y + th + 28), score, font=small, fill="#32475d")
        brush.line((space, y + row_height - 7, width - space, y + row_height - 7), fill="#dbe3ec")
    board.save(path, quality=90, optimize=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", nargs="+", help="Specific candidates retained after visual review")
    args = parser.parse_args()
    rows = list(read_rows())
    anchor = next(row for row in rows if (row["id"], row["person"], row["flank"]) == ("04026", "2", "left"))
    ranked = choose(rows)
    print(f"{len(ranked)} matched scenes, including anchor={any(r['id']=='04026' for r in ranked)}")
    ranked = [row for row in ranked if row["id"]!="04026"]
    if not args.scenes:
        for j in range(min(3, (len(ranked)+5)//6)):
            paint(ranked[j*6:j*6+6], OUTPUT / f"review-{j+1}.jpg", tile=(300,200))
        for row in ranked[:18]:
            print(row["id"],row["person"],row["flank"],"contrast",row["ir_contrast"],row["vis_contrast"],
                  row["fusion_contrast"],"bg",row["ir_bg"],row["vis_bg"],row["fusion_bg"],"score",round(row["score"],2))
        return
    by_scene = {r["id"]:r for r in ranked}
    selection = [anchor | {"score": ""}, *(by_scene[key] for key in args.scenes)]
    paint([anchor], OUTPUT / "04026-full-scene.jpg", tile=(470,350), overview=True)
    paint(selection, OUTPUT / "pedestrian-background-comparison.jpg")
    with (OUTPUT/"selected-scenes.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=selection[0])
        writer.writeheader()
        writer.writerows(selection)


if __name__ == "__main__":
    main()
