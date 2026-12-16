"""Frozen spatial and semantic diagnostics. Never feed test annotations to the fusion network."""

import argparse
import hashlib
import time
from pathlib import Path

import compare
import numpy as np
import torch
import torch.nn.functional as F
from conflict_map import _luminance
from gate_stats import bootstrap
from PIL import Image
from r3_common import MSRS, OUT, VIT, check, read, rows, save, sha, utc
from r3_loss import Adapter


def fixed(k):
    return int(hashlib.sha256(("r3|" + k).encode()).hexdigest()[:15], 16)


def patch_labels(mask):
    h, w = mask.shape
    t = (
        mask[: h // 16 * 16, : w // 16 * 16]
        .reshape(h // 16, 16, w // 16, 16)
        .transpose(0, 2, 1, 3)
        .reshape(-1, 256)
    )
    counts = np.stack([(t == 2).sum(1), (t == 1).sum(1), ((t != 1) & (t != 2) & (t != 255)).sum(1)], 1)
    valid = counts.sum(1)
    labels = np.where((valid >= 128) & (counts.max(1) >= 0.6 * valid), counts.argmax(1), -1)
    return labels, counts[:, 0]


def patch_sample(labels, key):
    rng = np.random.default_rng(fixed(key))
    return np.concatenate([rng.permutation(np.flatnonzero(labels == c))[:32] for c in range(3)])


def native(im, mode):
    if im.size(1) == 1:
        im = im.expand(-1, 3, -1, -1)
    x = F.pad(im, (0, -im.size(-1) % 16, 0, -im.size(-2) % 16), "reflect")
    if mode == "imagenet":
        return (x - x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]) / x.new_tensor(
            [0.229, 0.224, 0.225]
        )[None, :, None, None]
    return x - x.new_tensor([0.4488, 0.4371, 0.4040])[None, :, None, None]


def read_pair(root, k, device):
    return tuple(
        torch.tensor(
            np.asarray(Image.open(root / b / (k + ".png")).convert("RGB")), device=device, dtype=torch.float32
        ).permute(2, 0, 1)[None]
        / 255
        for b in ("ir", "vi")
    )


def setup(mode, run, device):
    torch.manual_seed(0)
    model = compare.gates.random_vit(0) if mode == "random" else compare.load_dino_backbone(VIT)
    model.requires_grad_(False).eval()
    digest = compare.gates.digest(model.state_dict().items())
    expected = read(OUT / ("A1R" if mode == "random" else "A11") / "protocol.json")["vit_sha256"]
    check(digest == expected, ("backbone", digest, expected))
    model.to(device)
    adapter = None
    if mode in ("matched", "scrambled"):
        adapter = Adapter()
        adapter.load_state_dict(
            torch.load(run / "extensions" / mode / "adapter.pt", map_location="cpu", weights_only=True)
        )
        adapter.requires_grad_(False).eval().to(device)
    layers = [11] if adapter else [2, 5, 8, 11]

    @torch.no_grad()
    def features(image, ir=False):
        h, w = image.shape[-2:]
        with torch.autocast(device, dtype=torch.bfloat16):
            reps = model.get_intermediate_layers(native(image, mode), n=layers, norm=True, reshape=True)
            z = torch.stack([rep[0, :, : h // 16, : w // 16].flatten(1).T for rep in reps])
            if ir and adapter is not None:
                z = adapter(z)
        return z.float()

    return [l + 1 for l in layers], features, digest


def semantic(run, out, mode, device="cpu"):
    layers, features, digest = setup(mode, run, device)
    split = read(run / "inputs/development.json")
    X = []
    Y = []
    for k in split["fit"]:
        root = run / "inputs/dev"
        a, b = read_pair(root, k, device)
        y, _ = patch_labels(np.asarray(Image.open(root / "Segmentation_labels" / (k + ".png"))))
        ix = patch_sample(y, k)
        X.append(torch.stack([features(a, True)[:, ix], features(b)[:, ix], features(_luminance(b))[:, ix]]))
        Y.append(y[ix])
    x = F.normalize(torch.cat(X, 2), dim=-1)
    y = torch.tensor(np.concatenate(Y), device=device)
    freq = y.bincount(minlength=3)
    check((freq > 0).all(), "empty probe class")
    weight = 1 / freq.float()
    heads = []
    for domain in x:
        for z in domain:
            torch.manual_seed(0)
            head = torch.nn.Linear(384, 3).to(device)
            opt = torch.optim.AdamW(head.parameters(), lr=0.003, weight_decay=0.01)
            for _ in range(20):
                for idx in torch.randperm(len(y), device=device).split(512):
                    opt.zero_grad()
                    loss = F.cross_entropy(head(z[idx]), y[idx], weight=weight / weight.mean())
                    loss.backward()
                    opt.step()
            heads.append(head.eval().requires_grad_(False))
    print("fitted", mode, freq.tolist(), flush=True)
    pred = {}
    sizes = []
    table = rows(run / "inputs/msrs.csv")
    names = ["IR", "VIS", "gray"]
    for k in split["check"] + [r["id"] for r in table]:
        root = run / "inputs/dev" if k in split["check"] else MSRS / "inputs"
        a, b = read_pair(root, k, device)
        label, people = patch_labels(np.asarray(Image.open(root / "Segmentation_labels" / (k + ".png"))))
        valid = label >= 0
        sizes.append(
            dict(
                id=k,
                blocks=len(label),
                eligible=valid.sum(),
                person_blocks=(people > 0).sum(),
                person_dropped=((people > 0) & (label != 0)).sum(),
                person_pixels=people.sum(),
                dropped_pixels=people[label != 0].sum(),
            )
        )
        zs = [features(a, True), features(b), features(_luminance(b))]
        for j, head in enumerate(heads):
            li = j % len(layers)
            for t, z in enumerate(zs):
                src = names[j // len(layers)]
                f = head(F.normalize(z[li, valid], dim=-1)).argmax(1).cpu().numpy()
                pred.setdefault((layers[li], src, names[t]), {})[k] = np.bincount(
                    3 * label[valid] + f, minlength=9
                )
    results = []
    details = []
    for (l, s, t), d in pred.items():
        details.extend(
            dict(
                id=k,
                layer=l,
                source=s,
                target=t,
                **{f"c{a}{b}": int(v[3 * a + b]) for a in range(3) for b in range(3)},
            )
            for k, v in d.items()
        )
    save(out / "confusion.csv", details)
    save(out / "coverage.csv", sizes)
    for subset, ids in [
        ("development", split["check"]),
        ("MSRS361", [r["id"] for r in table]),
        ("MSRS159", [r["id"] for r in table if int(r["gap"]) > 5]),
    ]:
        weights = bootstrap(ids)
        scores = {}
        for (l, s, t), d in pred.items():
            mat = (weights @ np.stack([d[k] for k in ids])).reshape(-1, 3, 3)
            tp = mat.diagonal(axis1=1, axis2=2)
            with np.errstate(invalid="ignore"):
                rec = tp / mat.sum(2)
                f1 = (2 * tp / (mat.sum(1) + mat.sum(2))).mean(1)
            for metric, val in zip(("macro_F1", "recall_person", "recall_car", "recall_other"), (f1, *rec.T)):
                scores[l, s, t, metric] = val
        for (l, s, t, m), val in list(scores.items()):
            if s != t:
                scores[l, t + " minus " + s, t, m] = scores[l, t, t, m] - val
        for (l, s, t, m), v in scores.items():
            low, high = np.nanquantile(v[1:], [0.025, 0.975])
            results.append(
                dict(
                    mode=mode,
                    subset=subset,
                    layer=l,
                    source=s,
                    target=t,
                    metric=m,
                    estimate=v[0],
                    low=low,
                    high=high,
                    valid=np.isfinite(v[1:]).sum(),
                    n=len(ids),
                )
            )
    save(out / "summary.csv", results)
    return digest


def spatial(run, out, mode, device="cpu"):
    layers, features, digest = setup(mode, run, device)
    src = read(run / "inputs/sources.json")
    result = []
    for dataset, root, ids in [
        ("MSRS", MSRS / "inputs", [r["id"] for r in rows(run / "inputs/msrs.csv")]),
        ("M3FD", compare.DATA / "test", sorted(src["boxes"])),
    ]:
        sizes = {}
        for k in ids:
            with Image.open(root / "ir" / (k + ".png")) as im:
                sizes[k] = im.size
        for ix, k in enumerate(ids):
            a, b = read_pair(root, k, device)
            h, w = a.size(-2) // 16, a.size(-1) // 16
            if dataset == "MSRS":
                mask = np.asarray(Image.open(root / "Segmentation_labels" / (k + ".png"))) == 2
            else:
                mask = np.zeros(a.shape[-2:], dtype=bool)
                for name, (x1, y1, x2, y2) in src["boxes"][k]:
                    if name == "People":
                        mask[max(y1, 0) : y2, max(x1, 0) : x2] = True
            _, p = patch_labels(mask.astype("uint8") * 2)
            rng = np.random.default_rng(fixed(k))
            q = torch.tensor(rng.permutation(h * w)[:128], device=device)
            coords = torch.arange(h * w, device=device)
            perm = torch.tensor(rng.permutation(h * w), device=device)

            def xy(v):
                return torch.stack([v % w, v // w], -1)

            ir, vis = features(a, True), features(b)
            gray = features(_luminance(b))

            def compare_maps(left, right, label, shift=0, shuffle=False):
                qq = q
                if shift:
                    qq = qq[((q % w) >= 3) & ((q % w) < w - 3)]
                if not len(qq):
                    return
                ref = qq + shift
                a1 = F.normalize(left[:, qq], dim=-1)
                z = F.normalize(right, dim=-1)
                scores = a1 @ z.transpose(1, 2)
                idx = scores.argmax(2)
                if shuffle:
                    idx = perm[idx]
                err = (xy(idx) - xy(ref)).float()
                d = err.abs().amax(2)
                far = (xy(coords)[None] - xy(ref)[:, None]).abs().amax(2) > 3
                if shuffle:
                    scores = scores[:, :, perm.argsort()]
                gap = scores[:, torch.arange(len(ref)), ref] - scores.masked_fill(~far, -torch.inf).amax(2)
                data = (
                    torch.stack(
                        [
                            (d == 0).float(),
                            (d <= 1).float(),
                            err.norm(dim=2) * 16,
                            gap,
                            (idx == qq).float(),
                            left[:, qq].norm(dim=2),
                            (a1 * a1.roll(1, 1)).sum(2),
                        ],
                        2,
                    )
                    .cpu()
                    .numpy()
                )
                pq = p[qq.cpu().numpy()]
                for region, valid in [
                    ("all", pq >= 0),
                    ("inside", pq == 256),
                    ("contour", (pq > 0) & (pq < 256)),
                    ("background", pq == 0),
                ]:
                    if not valid.any():
                        continue
                    for layer, vals in zip(layers, data):
                        u = vals[valid]
                        result.append(
                            dict(
                                mode=mode,
                                dataset=dataset,
                                id=k,
                                layer=layer,
                                comparison=label,
                                region=region,
                                n=len(u),
                                top1=u[:, 0].mean(),
                                near=u[:, 1].mean(),
                                median_px=np.median(u[:, 2]),
                                gap=u[:, 3].mean(),
                                original_top1=u[:, 4].mean(),
                                norm=u[:, 5].mean(),
                                pair_cos=u[:, 6].mean(),
                            )
                        )

            for label, l, r in [
                ("IR_VIS", ir, vis),
                ("IR_gray", ir, gray),
                ("VIS_gray", vis, gray),
                ("IR_light", ir, features((a + 0.03).clamp(0, 1), True)),
            ]:
                compare_maps(l, r, label)
                compare_maps(r, l, "reverse_" + label)
            for name, l, r in [("IR_VIS", ir, vis), ("VIS_IR", vis, ir)]:
                compare_maps(l, r, "perm_" + name, shuffle=True)
            shifted = features(F.pad(b[..., :-32], (32, 0)))
            compare_maps(ir, shifted, "shift_forward", 2)
            compare_maps(shifted, ir, "shift_reverse", -2)
            group = lambda x: int(x.rstrip("DN")) // 20
            pool = [
                i
                for i in ids
                if sizes[i] == sizes[k]
                and group(i) != group(k)
                and abs(int(i.rstrip("DN")) - int(k.rstrip("DN"))) > 5
            ]
            if pool:
                other = pool[fixed(k) % len(pool)]
                x, y = read_pair(root, other, device)
                compare_maps(ir, features(y), "mismatch_IR_VIS")
                compare_maps(vis, features(x, True), "mismatch_VIS_IR")
            if ix % 25 == 0:
                print(utc(), mode, dataset, ix, flush=True)
    save(out / "per_image.csv", result)
    from collections import defaultdict

    grouped = defaultdict(list)
    fields = ("mode", "dataset", "layer", "comparison", "region")
    for r in result:
        grouped[tuple(r[k] for k in fields)].append(r)
    save(
        out / "summary.csv",
        [
            dict(
                zip(fields, keys),
                images=len(rr),
                queries=sum(r["n"] for r in rr),
                **{
                    k: np.mean([r[k] for r in rr])
                    for k in ("top1", "near", "median_px", "gap", "original_top1", "norm", "pair_cos")
                },
            )
            for keys, rr in grouped.items()
        ],
    )
    return digest


def run_probe(run, kind, mode, device):
    out = run / "probes" / mode / kind
    out.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    digest = globals()[kind](run, out, mode, device)
    save(
        out / (kind + ".done.json"),
        dict(
            mode=mode,
            device=device,
            sha256=digest,
            script=sha(__file__),
            seconds=time.monotonic() - start,
            completed=utc(),
        ),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("kind", choices=("semantic", "spatial"))
    ap.add_argument("mode")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    run_probe(args.run, args.kind, args.mode, args.device)
