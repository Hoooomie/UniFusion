"""Read the published R3/R5 tables only. No model, GPU, data download or file output."""

import csv
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parents[2] / "reports" / "m3fd"
R3 = ROOT / "r3" / "r3-20261216-01"
R5 = ROOT / "r5" / "r5-20261216-01"
SEEDS = range(3)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def ref(seed, loss):
    return f"s{seed}__Aref__{loss}__native"


def r5_check(table):
    """Match the older Aref endpoints, then count signs of within-parent VIS gains."""
    groups = {
        "FRCNN": ("People_AP50", "mAP50", "mAP50_95"),
        "FCOS": ("People_AP50", "mAP50", "mAP50_95"),
        "LRASPP": ("person_IoU", "car_IoU", "person_recall", "car_recall"),
    }
    by_seed = {(r["probe"], r["metric"], r["model"]):
               [float(r[f"seed_{s}"]) for s in SEEDS] for r in rows(R5 / "by_seed.csv")}
    checks = 0
    for probe, metrics in groups.items():
        subset = "MSRS361" if probe == "LRASPP" else "M3FD300"
        for metric in metrics:
            key = ("fcos_" if probe == "FCOS" else "") + metric.replace("People", "person")
            for loss in ("L0", "VIS"):
                for s, val in enumerate(by_seed[probe, metric, f"F4-{loss}"]):
                    assert val == table[ref(s, loss), subset, key]
                    checks += 1
    print(f"R3 Aref vs R5 F4: {checks} identical values")
    for probe, metric in [
        ("FRCNN", "People_AP50"), ("FCOS", "People_AP50"), ("LRASPP", "person_IoU"),
        ("LRASPP", "person_recall"), ("LRASPP", "person_precision"),
        ("FRCNN", "Car_AP50"), ("FCOS", "Car_AP50"),
    ]:
        diffs = {}
        for arch in ("DINO", "F0", "F1", "F5", "FZ", "F2", "F3", "F4"):
            vis, base = (by_seed[probe, metric, arch + "-" + loss] for loss in ("VIS", "L0"))
            diffs[arch] = [100 * (x - y) for x, y in zip(vis, base)]
        all_diffs = [x for values in diffs.values() for x in values]
        print(f"{probe} {metric}: F2 {mean(diffs['F2']):+.3f} pp,"
              f" across 24 pairs {sum(x > 0 for x in all_diffs)} up,"
              f" {sum(x < 0 for x in all_diffs)} down")
    for probe, prefix in [("FRCNN", ""), ("FCOS", "fcos_")]:
        d_person, d_map = [
            100 * (mean(by_seed[probe, m, "F2-VIS"]) - table["VIS", "M3FD300", prefix + k])
            for m, k in [("People_AP50", "person_AP50"), ("mAP50", "mAP50")]
        ]
        print(f"{probe} F2+VIS vs RGB: person {d_person:+.3f} pp, mAP50 {d_map:+.3f} pp,"
              f" other four classes {(5 * d_map - d_person) / 4:+.3f} pp")


def size_split(table):
    # The published table contains recalls, not box counts for this group.
    # An admissible denominator must make every hit count integral.
    for subset in ("M3FD300", "M3FD267"):
        totals = {int(r["n_people"]) for r in rows(R3 / "paired.csv")
                  if r["subset"] == subset and r["probe"] == "FRCNN"}
        assert len(totals) == 1
        total = totals.pop()
        recalls = [v for (_, ds, m), v in table.items() if ds == subset and "recall_small_" in m]
        # The 267 images are a subset of the 300 images.
        limit = total if subset == "M3FD300" else min(total, full_small)
        candidates = [n for n in range(1, limit + 1)
                      if all(abs(n * v - round(n * v)) < 1e-7 for v in recalls)]
        assert len(candidates) == 1, candidates
        small = candidates[0]
        if subset == "M3FD300":
            full_small = small
        print(f"\n{subset}: inferred small boxes {small}/{total} from {len(recalls)} recalls")
        for probe, prefix in [("FCOS", "fcos_"), ("FRCNN", "")]:
            for threshold in ("0.1", "0.3", "0.5"):
                def hits(loss, group, count):
                    metric = f"{prefix}recall_{group}_{threshold}"
                    return [round(count * table[ref(s, loss), subset, metric]) for s in SEEDS]

                a, b = [hits(l, "small", small) for l in ("L0", "VIS")]
                c, d = [hits(l, "all", total) for l in ("L0", "VIS")]
                other = [100 * (mean(y) - mean(x)) / (total - small) for x, y in [(a, c), (b, d)]]
                print(f"{probe} @{threshold}  small {100*mean(a)/small:.2f} -> {100*mean(b)/small:.2f}%,"
                      f" other {other[0]:.2f} -> {other[1]:.2f}%,"
                      f" net hits small/all {sum(b)-sum(a)}/{sum(d)-sum(c)}")


def day_night(table):
    for cls in ("person", "car"):
        def values(name, subset):
            r = table[name, subset, cls + "_recall"]
            j = table[name, subset, cls + "_IoU"]
            return r, r / j  # TP/GT and union/GT

        names = ["VIS", "IR", "mean"] + [ref(s, l) for l in ("L0", "VIS") for s in SEEDS]
        shares = []
        for name in names:
            d, n, t = [values(name, subset)[0] for subset in ("day", "night", "MSRS361")]
            shares.append((t - n) / (d - n))
        assert max(shares) - min(shares) < 1e-10
        w = mean(shares)

        def combine(day, night):
            r, u = [w * x + (1 - w) * y
                    for x, y in zip(values(day, "day"), values(night, "night"))]
            return 100 * r / u

        for name in names:
            assert abs(combine(name, name) / 100 - table[name, "MSRS361", cls + "_IoU"]) < 1e-10
        print(f"\nMSRS {cls}: daylight share of GT pixels {100*w:.4f}%")
        for label, keys in [("raw VIS", ["VIS"]), ("F4-L0", [ref(s, "L0") for s in SEEDS]),
                            ("F4-VIS", [ref(s, "VIS") for s in SEEDS])]:
            scores = [100 * mean(table[k, ds, cls + "_IoU"] for k in keys)
                      for ds in ("day", "night", "MSRS361")]
            print(label, "IoU % day/night/all", " ".join(f"{x:.3f}" for x in scores))
        base = [combine(ref(s, "VIS"), ref(s, "VIS")) for s in SEEDS]
        split = [combine("VIS", ref(s, "VIS")) for s in SEEDS]
        gains = [a - b for a, b in zip(split, base)]
        print(f"Known day/night labels: {mean(base):.3f} -> {mean(split):.3f}%,"
              f" delta {mean(gains):+.3f} pp, seeds", [round(x, 3) for x in gains])


if __name__ == "__main__":
    results = {(r["name"], r["subset"], r["metric"]): float(r["value"])
               for r in rows(R3 / "endpoints.csv")}
    r5_check(results)
    size_split(results)
    day_night(results)
