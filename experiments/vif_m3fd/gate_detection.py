"""Frozen RGB detector and paired, image-clustered AP/recall statistics."""

import json
from collections import defaultdict

import numpy as np
from gate_windows import IDS
from PIL import Image

CLASSES = {"People": 1, "Car": 3, "Bus": 6, "Motorcycle": 4, "Truck": 8}
IOUS = np.linspace(0.5, 0.95, 10)


def detect(folder):
    import torch
    from torchvision.models.detection import (
        FasterRCNN_MobileNet_V3_Large_320_FPN_Weights,
        fasterrcnn_mobilenet_v3_large_320_fpn,
    )
    from torchvision.transforms.functional import to_tensor

    detector = (
        fasterrcnn_mobilenet_v3_large_320_fpn(
            weights=FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.COCO_V1, box_score_thresh=0.001
        )
        .cuda()
        .eval()
    )
    predictions = {}
    with torch.inference_mode():
        for scene in IDS:
            with Image.open(folder / "fused" / (scene + ".png")) as image:
                p = detector([to_tensor(image.convert("RGB")).cuda()])[0]
            predictions[scene] = {key: val.cpu().tolist() for key, val in p.items()}
    (folder / "predictions.json").write_text(json.dumps(predictions))
    return predictions


def overlap(pred, target):
    a, b = np.asarray(pred).reshape(-1, 1, 4), np.asarray(target).reshape(1, -1, 4)
    area_a = (a[..., 2:] - a[..., :2]).prod(axis=2)
    area_b = (b[..., 2:] - b[..., :2]).prod(axis=2)
    inter = np.maximum(np.minimum(a[..., 2:], b[..., 2:]) - np.maximum(a[..., :2], b[..., :2]), 0).prod(
        axis=2
    )
    return inter / np.maximum(area_a + area_b - inter, 1e-12)


def match(pred, gt, cls):
    keep = [i for i, lab in enumerate(pred["labels"]) if lab == CLASSES[cls]]
    keep.sort(key=lambda i: -pred["scores"][i])
    scores = np.asarray([pred["scores"][i] for i in keep])
    targets = [box for name, box in gt if name == cls]
    iou = overlap([pred["boxes"][i] for i in keep], targets)
    tp = np.zeros((len(scores), len(IOUS)), dtype=bool)
    hit = np.zeros((len(targets), len(IOUS)))
    for p in np.flatnonzero((iou >= 0.5).any(axis=1)):
        # One-to-one, highest unmatched IoU at each threshold.
        for j in np.argsort(-iou[p], kind="stable"):
            if iou[p, j] < 0.5:
                break
            take = (iou[p, j] >= IOUS) & ~tp[p] & (hit[j] == 0)
            tp[p, take] = True
            hit[j, take] = scores[p]
    return scores, tp, hit[:, 0]


def matched_by_class(preds, sources, ids):
    results = {}
    for c in CLASSES:
        parts = [match(preds[s], sources["boxes"][s], c) for s in ids]
        scores = np.concatenate([a for a, _, _ in parts])
        order = np.argsort(-scores, kind="stable")
        index = np.repeat(np.arange(len(ids)), [len(a) for a, _, _ in parts])[order]
        tp = np.concatenate([b for _, b, _ in parts])[order]
        results[c] = index, tp, [hit for _, _, hit in parts]
    return results


def ap_samples(index, tp, counts, weights):
    """101-point interpolated AP. Repeated images replicate both detections and GT.

    Only TP ranks can raise interpolated precision. Matrix products give the
    preceding detection counts under every paired resampling of image IDs.
    """
    total = weights @ counts
    result = np.zeros(len(total))
    result[total == 0] = np.nan
    rank = np.flatnonzero(tp)
    if not len(rank):
        return result
    image = index[rank]
    prefix = np.zeros((len(rank), weights.shape[1]), dtype=np.float32)
    starts = np.r_[0, rank[:-1] + 1]
    for j, (lo, hi) in enumerate(zip(starts, rank + 1)):
        prefix[j] = np.bincount(index[lo:hi], minlength=weights.shape[1])
    np.cumsum(prefix, axis=0, out=prefix)
    points = np.arange(101)
    for start in range(0, len(weights), 256):
        w = weights[start : start + 256]
        denom = w @ prefix.T
        positives = w[:, image].cumsum(axis=1)
        prec = positives.astype(np.float64) / np.maximum(denom, 1)
        # A missing TP in a resample cannot increase the precision envelope.
        prec[w[:, image] == 0] = 0
        prec = np.maximum.accumulate(prec[:, ::-1], axis=1)[:, ::-1]
        for j, n in enumerate(total[start : start + len(w)]):
            if n:
                pos = np.searchsorted(positives[j], (points * int(n) + 99) // 100)
                result[start + j] = prec[j, pos[pos < len(rank)]].sum() / 101
    return result


def average_precisions(classes, weights):
    """Per-class arrays indexed by IoU threshold and image resample."""
    aps = {}
    for c, (index, tp, hit) in classes.items():
        counts = np.array([len(h) for h in hit])
        aps[c] = np.stack([ap_samples(index, ok, counts, weights) for ok in tp.T])
    return aps


def detection_metrics(preds, sources, ids, weights):
    classes = matched_by_class(preds, sources, ids)
    aps = average_precisions(classes, weights)
    result = {
        "person_AP50": aps["People"][0],
        "mAP50": np.nanmean([ap[0] for ap in aps.values()], axis=0),
        "mAP50_95": np.nanmean(list(aps.values()), axis=(0, 1)),
    }
    groups = defaultdict(list)
    for r in sources["windows"]:
        if r["sign"] != "zero":
            groups[r["id"], r["person"]].append(r["sign"])
    people = []
    for i, (scene, scores) in enumerate(zip(ids, classes["People"][2])):
        boxes = [box for c, box in sources["boxes"][scene] if c == "People"]
        for person, (score, box) in enumerate(zip(scores, boxes), 1):
            labels = groups[scene, person]
            if len(labels) == 2:
                group = "both_" + labels[0] if labels[0] == labels[1] else "mixed"
            else:
                group = "one_" + labels[0] if labels else "unknown"
            people.append(
                {
                    "id": scene,
                    "person": person,
                    "group": group,
                    "box": box,
                    "score": score,
                    "hit": int(score >= 0.30),
                    "image_index": i,
                }
            )
    for group in ("all", "both_opp", "both_same", "mixed", "one_opp", "one_same", "unknown", "small"):

        def include(p, group=group):
            if group == "small":
                x0, y0, x1, y1 = p["box"]
                return (x1 - x0) * (y1 - y0) < 32**2
            return group == "all" or p["group"] == group

        subset = [p for p in people if include(p)]
        index = [p["image_index"] for p in subset]
        total = weights @ np.bincount(index, minlength=len(ids))
        for cutoff in (0.1, 0.3, 0.5):
            hits = np.bincount([p["image_index"] for p in subset if p["score"] >= cutoff], minlength=len(ids))
            result[f"recall_{group}_{cutoff}"] = (weights @ hits) / np.where(total > 0, total, np.nan)
    return result, people
