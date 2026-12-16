"""Run one frozen, isolated evaluation. All downstream models see the saved RGB PNGs."""

import time
from pathlib import Path
from types import SimpleNamespace

import compare
import gate_windows as gw
import numpy as np
import torch
import torch.nn.functional as F
from conflict_map import edge_weight
from PIL import Image
from polarity import Prediction, difference, edges, midpoint, smooth
from polarity_eval import diagnostics
from r3_common import (
    DET,
    FCOS,
    FCOS_HASH,
    MSRS,
    OUT,
    POL,
    SEG,
    check,
    parent,
    read,
    rows,
    save,
    sha,
    utc,
)
from r3_design import BASES, INJECT
from r3_loss import interventions, target
from r3_parallel import solo_profile
from report_msrs_grid import regions


def read_pair(root, k, device):
    # Match compare.evaluate. Scalar division on CUDA may use a rounded reciprocal.
    # Keep the legacy RGB decode and CPU FP32 normalization before the device copy.
    sample = compare.load_external_pair((root / "ir" / (k + ".png"), root / "vi" / (k + ".png")))
    return tuple(sample[branch][None].to(device) for branch in ("A", "B"))


def detector(run, second):
    import torchvision.models.detection as tv
    from torchvision.ops.misc import FrozenBatchNorm2d

    if second:
        f = run / "inputs" / FCOS
        check(sha(f) == FCOS_HASH, "FCOS weights")
        n = len(tv.FCOS_ResNet50_FPN_Weights.COCO_V1.meta["categories"])
        model = tv.fcos_resnet50_fpn(weights=None, weights_backbone=None, num_classes=n, score_thresh=0.001)

        # torchvision chooses normal BN for weights=None. Match the official pretrained backbone.
        def freeze(m):
            for k, v in m.named_children():
                if isinstance(v, torch.nn.BatchNorm2d):
                    setattr(m, k, FrozenBatchNorm2d(v.num_features))
                else:
                    freeze(v)

        freeze(model.backbone)
        model.load_state_dict(torch.load(f, map_location="cpu", weights_only=True), strict=True)
    else:
        check(
            sha(DET) == "907ea3f91ff92242bc1baea8049276a3e76bca48ce7560bd268cc029f37977b5",
            "detector integrity",
        )
        weights = tv.FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.COCO_V1
        check(
            Path(torch.hub.get_dir()) / "checkpoints" / DET.name == DET.resolve()
            or (Path(torch.hub.get_dir()) / "checkpoints" / DET.name).resolve() == DET.resolve(),
            "TORCH_HOME",
        )
        model = tv.fasterrcnn_mobilenet_v3_large_320_fpn(weights=weights, box_score_thresh=0.001)
    return model.requires_grad_(False).eval()


def detect(run, path, second=False, device="cuda"):
    from torchvision.transforms.functional import to_tensor

    m = detector(run, second).to(device)
    out = {}
    for k in gw.IDS:
        with Image.open(path / "fused" / (k + ".png")) as im:
            pred = m([to_tensor(im.convert("RGB")).to(device)])[0]
            out[k] = {n: x.cpu().tolist() for n, x in pred.items()}
    save(path / ("predictions-fcos.json" if second else "predictions.json"), out)


def segment(path, ids, device="cuda"):
    from torchvision.models.segmentation import LRASPP_MobileNet_V3_Large_Weights as W
    from torchvision.models.segmentation import lraspp_mobilenet_v3_large
    from torchvision.transforms.functional import pil_to_tensor

    weights = W.COCO_WITH_VOC_LABELS_V1
    transform = weights.transforms()
    names = weights.meta["categories"]
    model = lraspp_mobilenet_v3_large(weights=None, weights_backbone=None, num_classes=len(names))
    model.load_state_dict(torch.load(SEG, map_location="cpu", weights_only=True), strict=True)
    model.requires_grad_(False).eval().to(device)
    data = []
    (path / "masks").mkdir(exist_ok=True)
    for i in range(0, len(ids), 12):
        batch = ids[i : i + 12]
        x = torch.stack(
            [pil_to_tensor(Image.open(path / "fused" / (k + ".png")).convert("RGB")) for k in batch]
        ).to(device)
        pred = (
            F.interpolate(model(transform(x))["out"], size=(480, 640), mode="bilinear", align_corners=False)
            .argmax(1)
            .cpu()
            .numpy()
        )
        for k, m in zip(batch, pred):
            Image.fromarray(m.astype("uint8")).save(path / "masks" / (k + ".png"))
            gt = np.asarray(Image.open(MSRS / "inputs/Segmentation_labels" / (k + ".png")))
            r = dict(id=k)
            for label, c in [("person", 2), ("car", 1)]:
                det = (m == names.index(label)) & (gt != 255)
                truth = gt == c
                r.update(
                    {
                        label + "_tp": int((det & truth).sum()),
                        label + "_union": int((det | truth).sum()),
                        label + "_actual": int(truth.sum()),
                    }
                )
            data.append(r)
    save(path / "segmentation.csv", data)


def load(run, j):
    name = j.get("source", j["name"])
    if "legacy" in j:
        arch = j["legacy"]
        g = (OUT if arch == "A11" else POL) / arch / "2000_G.pth"
        expected = (
            read(OUT / "A11/analysis.json")["sha256"]
            if arch == "A11"
            else read(POL / "jobs.json")["done"][arch]
        )
        check(sha(g) == expected, "legacy G")
        opts = SimpleNamespace(experiment=arch, seed=0, variant="original", rec_depth=4, checkpoint=g)
    else:
        root = (
            run
            / ("cells" if name.startswith("s0__") or name.startswith(("s1__", "s2__")) else "extensions")
            / name
            / "train"
        )
        g = root / "2000_G.pth"
        pro = read(root / "protocol.json")
        info = pro["r3"]
        check(
            pro["init_checkpoint_sha256"] == sha(parent(run, pro["seed"])) and pro["steps"] == 2000, "parent"
        )
        check(pro == read(g.with_suffix(".json"))["protocol"], "sidecar")
        opts = SimpleNamespace(
            experiment=pro["experiment"],
            seed=pro["seed"],
            variant="original",
            rec_depth=4,
            checkpoint=g,
            r3_loss=info["loss"],
            r3_token_mode=info["token_mode"],
            r3_extra=info["extra"],
        )
    model = compare.load_evaluation_model(opts, 0)
    state = torch.load(g.parent / "final.pt", map_location="cpu", weights_only=True)
    check(
        state["step"] == 2000
        and state["stats"]["frozen_verified"]
        and compare.gates.digest(state["model"].items()) == compare.gates.digest(model.state_dict().items()),
        "standalone G",
    )
    return model.eval(), sha(g)


def picture(f):
    check(torch.isfinite(f).all().item(), "nonfinite image before quantization")
    check(torch.isfinite(f).all().item(), "non-finite output")
    return Image.fromarray(f[0].float().clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).cpu().numpy())


def diagnostic(a, b, parts, background, ref=None, mode=None, switch=False):
    row, _ = diagnostics(a, b, parts, background, ref)
    if mode or switch or ref == "Auto":
        quant = parts.fused.clamp(0, 1).mul(255).round() / 255
        y = smooth(a, b, parts.base, parts.fused, quant)
        sums = y.new_zeros(16)
        for axis, r in edges(y):
            i, v, f, z, q = difference(y, axis, r).chunk(5, 1)
            w = edge_weight(i * 255, v * 255)
            sums[0] += w.sum()
            if mode:
                t = target(i, v, mode if mode != "F0" else "V-mean")
                for n, x in enumerate([z, q]):
                    for j, u in enumerate([t * x > 0, x.abs() * 255, (x - t).abs() * 255, x * f < 0]):
                        sums[1 + 4 * n + j] += (w * u).sum()
            if switch or ref == "Auto":
                b0 = midpoint(y[:, 1:2], axis, r) * 255
                pick = (
                    ((b0 < 32) | (b0 > 223)) & (i.abs() > v.abs())
                    if switch
                    else midpoint(parts.logits, axis, r) > 0
                )
                sums[9] += (w * pick).sum()
                for n, mask in enumerate((i.abs() > v.abs(), i.abs() <= v.abs())):
                    sums[10 + n * 2] += (w * mask).sum()
                    sums[11 + n * 2] += (w * mask * pick).sum()
        keys = (
            ["weight"]
            + [a + "_" + b for a in ("raw", "png") for b in ("match", "magnitude", "error", "flip")]
            + ["ir_weight", "strong_ir", "strong_ir_pick", "other", "other_pick"]
        )
        row.update(dict(zip(keys, sums.tolist())))
    return row


def population(dataset, k, src, shape):
    if dataset == "m3fd":
        return ~gw.excluded(shape, src["boxes"][k])
    mask = np.asarray(Image.open(MSRS / "inputs/Segmentation_labels" / (k + ".png")))
    return (mask != 255) & (mask != 2) & (mask != 1)


def window_values(k, ds, src, image):
    if ds == "m3fd":
        mask = gw.excluded(image.shape, src["boxes"][k])
        for r in src["windows"]:
            if r["id"] == k:
                yield (
                    dict(r, mask="flank", region=str(r["person"]) + r["flank"]),
                    gw.contrast(image, r["torso"], r["background"], mask),
                )
    else:
        label = np.asarray(Image.open(MSRS / "inputs/Segmentation_labels" / (k + ".png")))
        for ix, scope, box, inside, bg in regions(label):
            yield (
                dict(id=k, mask=scope, region=ix),
                float(np.median(image[box][inside]) - np.median(image[box][bg])),
            )


def msrs_regions(path, ids):
    records = []
    for k in ids:
        ir, vis, fus = [
            gw.gray(root / (k + ".png")) for root in (MSRS / "inputs/ir", MSRS / "inputs/vi", path / "fused")
        ]
        mask = np.asarray(Image.open(MSRS / "inputs/Segmentation_labels" / (k + ".png")))
        for ix, scope, box, inside, bg in regions(mask):
            i, v, f = [float(np.median(im[box][inside]) - np.median(im[box][bg])) for im in (ir, vis, fus)]
            records.append(
                dict(
                    id=k,
                    mask=scope,
                    region=ix,
                    ir=i,
                    vis=v,
                    fusion=f,
                    sign="opp" if i * v < 0 else "same" if i * v > 0 else "zero",
                    strength=min(abs(i), abs(v)),
                    deficit=max(0, min(abs(i), abs(v)) - abs(f)),
                )
            )
    save(path / "regions.csv", records)


def setup_inputs(run, ds):
    root = gw.DATA / "test" if ds == "m3fd" else MSRS / "inputs"
    ids = gw.IDS if ds == "m3fd" else [r["id"] for r in rows(run / "inputs/msrs.csv")]
    return root, ids, read(run / "inputs/sources.json")


@torch.inference_mode()
def inject(run, j):
    from conflict_map import _luminance

    ds = j["dataset"]
    root, ids, src = setup_inputs(run, ds)
    model, digest = load(run, j)
    model.cuda()
    diag = {k: [] for k in INJECT}
    windows = {k: [] for k in INJECT}
    paths = {k: run / "interventions" / k / ds for k in INJECT}
    for p in paths.values():
        (p / "fused").mkdir(exist_ok=True, parents=True)
    for k in ids:
        a, b = read_pair(root, k, "cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            base = model.predict(a, b).float()
        bg = torch.tensor(population(ds, k, src, a.shape[-2:]), device="cuda")
        for name, z in dict(F0=base, **interventions(a, b, base)).items():
            pic = picture(z)
            pic.save(paths[name] / "fused" / (k + ".png"))
            parts = Prediction(z, base, z[:, :1] - base[:, :1], None, None)
            d = diagnostic(a, b, parts, bg, mode=name)
            diag[name].append(dict(id=k, **d))
            raw = (_luminance(z)[0, 0] * 255).cpu().numpy()
            for r, value in window_values(k, ds, src, raw):
                windows[name].append(dict(id=k, mask=r["mask"], region=r["region"], raw=value))
    for name, p in paths.items():
        save(p / "diagnostics.csv", diag[name])
        save(p / "raw-windows.csv", windows[name])
    return dict(sha256=digest, images=len(ids))


def cpu_quality(a, b, f):
    from Metric_torch import Qabf_function

    mi = float(compare.mutual_information(a, f) + compare.mutual_information(b, f))
    qabf = float(Qabf_function(*(x.astype(np.float64) for x in (a, b, f))))
    return mi, qabf


def quality(a, b, f, device, *, qy="corrected", cpu_scores=None):
    from Metric_torch import Qy_function

    tensors = [torch.tensor(x, device=device, dtype=torch.float32) for x in (a, b, f)]
    check(qy in ("corrected", "legacy", "both"), qy)
    mi, qabf = cpu_quality(a, b, f) if cpu_scores is None else cpu_scores
    results = dict(
        MI=mi,
        VIF=compare.vif_score(tensors, True),
        Qabf=qabf,
        Qy=float(Qy_function(*tensors, legacy=qy == "legacy")),
    )
    if qy == "both":
        results["Qy_legacy"] = float(Qy_function(*tensors, legacy=True))
    return results


def profile(model, root, ids, control):
    x = [read_pair(root, k, "cuda") for k in ids[:10]]
    timings = []
    torch.cuda.reset_peak_memory_stats()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(120):
            torch.cuda.synchronize()
            start = time.perf_counter()
            model.predict(*x[i % 10], control=control)
            torch.cuda.synchronize()
            if i >= 20:
                timings.append(1000 * (time.perf_counter() - start))
    return dict(
        median_ms=float(np.median(timings)),
        p90_ms=float(np.percentile(timings, 90)),
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        parameters=sum(t.numel() for t in model.parameters()),
        trainable=sum(t.numel() for t in model.parameters() if t.requires_grad),
    )


@torch.inference_mode()
def evaluate(run, j, *, render_sample=0):
    ds = j["stage"]
    path = Path(j["path"])
    root, ids, src = setup_inputs(run, ds)
    if render_sample:
        ids = ids[:render_sample]
    fused = path / "fused"
    fused.mkdir(exist_ok=True)
    diag = []
    measures = []
    meta = {}
    ctl = j.get("control", "normal")
    model = None
    with solo_profile():
        if not j.get("injected") and ctl not in BASES:
            model, meta["sha256"] = load(run, j)
            model.cuda()
            meta.update(profile(model, root, ids, ctl))
    capture = {}
    if model is not None and hasattr(model, "gate") and hasattr(model.gate, "r3_gain"):

        def record(m, args, y):
            capture["h"] = y[2][0] - 1

        model.gate.register_forward_hook(record)
    start = time.perf_counter()
    for ix, k in enumerate(ids):
        if ix % 25 == 0:
            print(utc(), ds, ix, flush=True)
        f = fused / (k + ".png")
        source = [gw.gray(root / b / (k + ".png")) for b in ("ir", "vi")]
        if not j.get("injected"):
            a, b = read_pair(root, k, "cuda")
            bg = torch.tensor(population(ds, k, src, a.shape[-2:]), device="cuda")
            ref = None
            if model is None:
                z = {
                    "IR": a,
                    "VIS": b,
                    "mean": ((a * 255).round() + (b * 255).round()) / 510,
                    "max": torch.maximum(a, b),
                }[ctl]
            else:
                old = j.get("legacy", "").startswith("A11-")
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pred = model.predict(a, b, control=ctl, return_parts=old)
                z = pred.fused if old else pred.float()
                if old and ctl == "normal":
                    ref = "Auto" if "Auto" in j["legacy"] else "VIS"
            parts = pred if model is not None and old else Prediction(z, z, z[:, :1] * 0, None, None)
            val = diagnostic(a, b, parts, bg, ref, switch=j.get("extra") == "switch")
            if capture:
                h = capture["h"]
                val.update(h_mean=h.mean().item(), h_std=h.std().item())
            diag.append(dict(id=k, **val))
            picture(z).save(f)
        with Image.open(f) as img:
            check(img.mode == "RGB" and img.size == source[0].shape[::-1], k)
            scores = quality(*source, np.asarray(img.convert("L")), "cuda")
            check(np.isfinite(list(scores.values())).all(), (k, scores))
            measures.append(dict(id=k, height=img.height, width=img.width, **scores))
    if diag:
        save(path / "diagnostics.csv", diag)
    save(path / "metrics-rank0.csv", measures)
    check(sorted(p.stem for p in fused.glob("*.png")) == ids, "image ids")
    meta["render_seconds"] = time.perf_counter() - start
    if render_sample:
        return dict(meta, images=len(ids), render_start=start, render_end=time.perf_counter())
    start = time.perf_counter()
    if ds == "m3fd":
        gw.evaluate_images(path, sources=src)
        detect(run, path)
        meta["primary_seconds"] = time.perf_counter() - start
        start = time.perf_counter()
        if (run / "inputs" / FCOS).exists():
            detect(run, path, True)
            meta["fcos_seconds"] = time.perf_counter() - start
    else:
        segment(path, ids)
        msrs_regions(path, ids)
        meta["segmentation_seconds"] = time.perf_counter() - start
    return dict(meta, images=len(ids), device=torch.cuda.get_device_name())
