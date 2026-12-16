"""Run a blinded infrared-visible fusion pilot against a local Qwen endpoint."""

import base64
from concurrent.futures import ThreadPoolExecutor
import io
import json
import random
import re
from time import perf_counter
from urllib.request import Request, ProxyHandler, build_opener

if __package__:
    from .project import paths as assets
else:
    from project import paths as assets

from PIL import Image, ImageFilter

ROOT = assets.ROOT
MODEL = "Qwen/Qwen3.8-Flash-Next-FP8"
SOURCE = assets.M3FD / "test"
FIXED = ROOT / "runs/vif_m3fd/original-inner-lr-10000-seed0/inner-8e-4/fused"
MOT = ROOT / "runs/vif_m3fd/mot-inner-8e-4-10000-seed0/fused"
PROMPT = """You are judging infrared-visible image fusion. Image 1 is source infrared, image 2 source visible, image 3 candidate A, image 4 candidate B.
Prefer the candidate that preserves infrared targets and visible details while avoiding halos, ghosting, or blur. If neither has a clear advantage, choose TIE. Compare only evidence visible in the supplied images. Return one JSON object with winner (A, B, or TIE) and reason (one short sentence)."""


def load(path):
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        rgb.thumbnail((640, 640), Image.Resampling.LANCZOS)
        return rgb


def image_message(image):
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    uri = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
    return {"type": "image_url", "image_url": {"url": uri}}


def judge(spec):
    name, kind, order = spec
    original = load(FIXED / name)
    candidates = [original, load(MOT / name) if kind == "actual" else original]
    if kind == "blur":
        candidates[1] = original.filter(ImageFilter.GaussianBlur(7))
    images = [load(SOURCE / "ir" / name), load(SOURCE / "vi" / name), *(candidates[i] for i in order)]
    content = [*(image_message(image) for image in images), {"type": "text", "text": PROMPT}]
    body = dict(model=MODEL, messages=[dict(role="user", content=content)],
                temperature=0, max_tokens=120, chat_template_kwargs={"enable_thinking": False})
    request = Request("http://127.0.0.1:8000/v1/chat/completions", json.dumps(body).encode(),
                      {"Content-Type": "application/json"})
    start = perf_counter()
    with build_opener(ProxyHandler({})).open(request, timeout=300) as response:
        data = json.load(response)
    message = data["choices"][0]["message"]["content"] or ""
    match = re.search(r'"winner"\s*:\s*"(A|B|TIE)"', message)
    choice = match.group(1) if match else "invalid"
    winner = order["AB".index(choice)] if choice in ("A", "B") else choice
    return dict(id=name, kind=kind, order=order, winner=winner, raw=message,
                seconds=perf_counter()-start, usage=data.get("usage"))


def main():
    names = sorted({p.name for p in FIXED.glob("*.png")} & {p.name for p in MOT.glob("*.png")})
    sample = random.Random(0).sample(names, 20)
    cases = [(name, "actual") for name in sample] + [(name, kind) for name in sample[:3] for kind in ("blur", "identical")]
    specs = [(name, kind, order) for name, kind in cases for order in ((0, 1), (1, 0))]
    random.Random(1).shuffle(specs)
    with ThreadPoolExecutor(max_workers=2) as pool:
        for row in pool.map(judge, specs):
            print(json.dumps(row, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
