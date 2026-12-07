"""Run a balanced, zero-shot four-image comparison on M3FD."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from functools import lru_cache
from itertools import combinations
import json
from pathlib import Path
import random
import re
from time import perf_counter
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener

from PIL import ImageFilter

from judge_pilot import FIXED, MODEL, MOT, ROOT, SOURCE, image_message, load


DIMENSIONS = ("thermal", "texture", "artifacts", "sharpness")
IMAGE_ROLES = ("Infrared reference", "Visible reference", "Candidate A", "Candidate B")
VERDICT = {
    "type": "object",
    "properties": {"evidence": {"type": "string"}, "winner": {"type": "string", "enum": ["A", "B", "TIE"]}},
    "required": ["evidence", "winner"],
    "additionalProperties": False,
}
RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "fusion_with_evidence",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": dict.fromkeys(DIMENSIONS, VERDICT),
            "required": list(DIMENSIONS),
            "additionalProperties": False,
        },
    },
}
PROMPT = (
    "Compare the two fusion candidates only on: thermal: retention of infrared targets and their contrast; "
    "texture: preservation of real textures from the visible reference; "
    "artifacts: avoiding halos, ghosting, and invented structures; "
    "sharpness: clear source edges without blur or unnatural oversharpening. "
    "For each criterion, describe the specific visible difference in at most 12 words, then choose its winner. "
    "Choose TIE whenever the two candidates have no discernible difference for that criterion. "
    "Use only the visible image content. The descriptions precede the decisions."
)


def images(folder):
    files = [path for path in folder.iterdir() if path.suffix.lower() in {".bmp", ".jpg", ".jpeg", ".png"}]
    by_id = {path.stem: path for path in files}
    if len(by_id) != len(files):
        raise ValueError(f"Duplicate image IDs in {folder}")
    return by_id


def load_inputs(reward_dir):
    external = ROOT / "runs/p0-two-day"
    refusion = {}
    for directory in ("ReFusion-cuda", "ReFusion-cuda-from-175"):
        folder = external / directory
        with (folder / "metrics.csv").open(newline="") as handle:
            for row in csv.DictReader(handle):
                key = row["id"]
                if key in refusion:
                    raise ValueError(f"Duplicate ReFusion result for {key}")
                refusion[key] = folder / "fused" / f"{key}.png"
    run = ROOT / "runs/vif_m3fd"
    sources = {modality: images(SOURCE / modality) for modality in ("ir", "vi")}
    candidates = {
        "author": images(external / "audit-data/test results/M3FD"),
        "tdfusion": images(external / "TDFusion-cuda/fused"),
        "refusion": refusion,
        "original_4to1": images(FIXED),
        "reward_4to1": images(reward_dir),
        "mot_4to1": images(MOT),
        "vitb16_4to1": images(run / "vitb16-original-4to1-10000/eval-10000/fused"),
    }
    ids = sources["ir"].keys()
    for name, files in (sources | candidates).items():
        if len(ids) != 300 or files.keys() != ids or not all(p.is_file() for p in files.values()):
            raise ValueError(f"{name} does not have all 300 M3FD test images")
    return sources, candidates


@lru_cache(maxsize=512)
def encoded(path, blur=False):
    image = load(path)
    if blur:
        image = image.filter(ImageFilter.GaussianBlur(7))
    return image_message(image)


def judge(args, sources, candidates, case, reverse):
    key, kind, left, right = case
    names = (left, right)[::-1] if reverse else (left, right)
    images = [encoded(sources[modality][key]) for modality in ("ir", "vi")]
    for name in names:
        if name in ("same_copy", "blurred_copy"):
            images.append(encoded(candidates[left][key], blur=name == "blurred_copy"))
        else:
            images.append(encoded(candidates[name][key]))
    content = []
    for role, img in zip(IMAGE_ROLES, images):
        content.extend([{"type": "text", "text": role}, img])
    content.append({"type": "text", "text": PROMPT})
    body = dict(model=args.model, messages=[dict(role="user", content=content)], temperature=0,
                max_tokens=350, response_format=RESPONSE_FORMAT,
                chat_template_kwargs={"enable_thinking": False})
    request = Request(args.url.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(),
                      {"Content-Type": "application/json"})
    started = perf_counter()
    raw, error = "", None
    try:
        with build_opener(ProxyHandler({})).open(request, timeout=300) as response:
            reply = json.load(response)
        raw = reply["choices"][0]["message"]["content"]
        fenced = re.fullmatch(r"\s*```(?:json)?\s*(.*?)\s*```\s*", raw, flags=re.DOTALL)
        answer = json.loads(fenced.group(1) if fenced else raw)
        if (not isinstance(answer, dict) or answer.keys() != set(DIMENSIONS)
                or not all(isinstance(result, dict) and result.keys() == {"evidence", "winner"}
                           and isinstance(result["evidence"], str)
                           and result["winner"] in ("A", "B", "TIE") for result in answer.values())):
            raise ValueError("Response does not match the four requested decisions")
        translation = {"A": names[0], "B": names[1], "TIE": "TIE"}
        decisions = {key: translation[verdict["winner"]] for key, verdict in answer.items()}
    except (URLError, TimeoutError, KeyError, IndexError, TypeError, ValueError) as exc:
        decisions, error = None, str(exc)
    return dict(case=case, reverse=reverse, shown=names, decisions=decisions, raw=raw,
                error=error, seconds=perf_counter() - started)


def summarize(cases, records):
    totals = defaultdict(lambda: {dimension: Counter() for dimension in DIMENSIONS})
    for case in cases:
        _, kind, left, right = case
        forward, backward = (records.get((case, order), {}).get("decisions") for order in (False, True))
        for dimension in DIMENSIONS:
            if forward is None or backward is None:
                result = "missing_or_invalid"
            elif forward[dimension] == backward[dimension]:
                result = forward[dimension]
            else:
                result = "order_disagreement"
            totals[f"{left} vs {right}" if kind == "actual" else kind][dimension][result] += 1
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reward-dir", type=Path, required=True)
    parser.add_argument("--samples", type=int, choices=range(1, 301), metavar="1..300", default=20)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    sources, candidates = load_inputs(args.reward_dir)
    sample = random.Random(0).sample(sorted(sources["ir"]), args.samples)
    cases = [(key, "actual", a, b) for key in sample for a, b in combinations(candidates, 2)]
    cases.extend((key, kind, "original_4to1", other) for key in sample[:3]
                 for kind, other in (("blur", "blurred_copy"), ("identical", "same_copy")))
    requests = [(case, reverse) for case in cases for reverse in (False, True)]
    random.Random(1).shuffle(requests)

    args.output.mkdir(parents=True, exist_ok=True)
    protocol = args.output / "protocol.json"
    spec = json.dumps(dict(model=args.model, url=args.url, ids=sample, prompt=PROMPT,
                           image_roles=IMAGE_ROLES, longest_side=640,
                           paths={name: {key: str(files[key]) for key in sample}
                                  for name, files in (sources | candidates).items()},
                           temperature=0, max_tokens=350, response_format=RESPONSE_FORMAT,
                           request_count=len(requests)), indent=2) + "\n"
    if protocol.exists() and protocol.read_text() != spec:
        parser.error("Output already contains a different protocol")
    protocol.write_text(spec)
    journal = args.output / "responses.jsonl"
    records = {}
    if journal.exists():
        for line in journal.read_text().splitlines():
            row = json.loads(line)
            if row["decisions"] is not None:
                records[tuple(row["case"]), row["reverse"]] = row
    pending = [key for key in requests if key not in records]
    errors = 0
    print(f"{len(pending)} pending requests across {len(sample)} test IDs", flush=True)
    with journal.open("a") as handle, ThreadPoolExecutor(max_workers=args.workers) as pool:
        if pending and not records:
            key = pending.pop(0)
            row = judge(args, sources, candidates, *key)
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            if row["error"]:
                raise SystemExit(f"T1 four-image probe failed: {row['error']}")
            records[key] = row
        futures = [pool.submit(judge, args, sources, candidates, *key) for key in pending]
        for completed, future in enumerate(as_completed(futures), start=1):
            row = future.result()
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            records[tuple(row["case"]), row["reverse"]] = row
            if row["error"]:
                errors += 1
                if errors <= 3:
                    print(row["error"], flush=True)
            if completed % 25 == 0 or completed == len(pending):
                print(f"{completed}/{len(pending)} requests completed; {errors} invalid", flush=True)
    summary = summarize(cases, records)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if errors:
        raise SystemExit(f"{errors} requests need retry; rerun with the same output directory")


if __name__ == "__main__":
    main()
