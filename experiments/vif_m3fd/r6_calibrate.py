"""Fixed seed-0 50 global batches. Never update the parent or use test scores."""

from pathlib import Path
import numpy as np
import torch
from r6_common import P, save, check, parts, sha, init_g, utc
from r6_pairs import load_rel, subsets, adapt
from r6_loss import sparse, dense, world, reduce
from r6_train import Data, collate, make_model, forward, gradient, gpu, fingerprint

ARMS = (*P, "P4R", "P4S")


class Shared(Data):
    def __getitem__(self, index):
        item = self.samples[index]
        k = Path(item["A_path"]).stem
        h, w, m = item["geometry"]
        z = load_rel(self.run, k)
        ids = subsets(z, h, w)
        return item["A"], item["B"], {arm: adapt(z, h, w, m, arm, ids) for arm in ARMS}


def same(batch):
    return {arm: collate([(a, b, d[arm]) for a, b, d in batch]) for arm in ARMS}


def thresholds(records):
    median = {
        k: float(np.median([x["norm"] for x in records if x["arm"] == k]))
        for k in ("B1", *ARMS)
    }
    scales, skip, coverage = {}, {}, {}
    for arm in ARMS:
        values = [r for r in records if r["arm"] == arm]
        active = sum(r["norm"] > 0 for r in values)
        rate = sum(r["kept"] for r in values) / max(
            1, sum(r["eligible"] for r in values)
        )
        coverage[arm] = dict(active=active, retained=rate)
        if active < 26 or arm in ("P3", "P5", "P4R", "P4S") and rate < 0.1:
            skip[arm] = "review coverage or gradient"
        else:
            scales[arm] = median["B1"] / median[arm]
    for main, sub in [("P3", "P4R"), ("P5", "P4S")]:
        if main in skip or sub in skip:
            skip[main] = skip[sub] = "insufficient coverage or gradient in comparison"
    return dict(median=median, scales=scales, skip=skip, coverage=coverage)


def calibrate(run, c, rank):
    arch, _, s = parts(c)
    path = run / "calibration" / arch
    path.mkdir(parents=True, exist_ok=True)
    model = make_model(c).cuda().train()
    data = Shared(run, "P4")
    sampler = torch.utils.data.DistributedSampler(
        data, num_replicas=2, rank=rank, seed=s, drop_last=True
    )
    loader = torch.utils.data.DataLoader(
        data,
        batch_size=8,
        sampler=sampler,
        generator=torch.Generator().manual_seed(s + rank),
        num_workers=3,
        drop_last=True,
        collate_fn=same,
    )
    records = []
    for step, batch in enumerate(loader, 1):
        x, y, _ = batch["P4"]
        fingerprint(c, path, rank, step, x, y)
        a, b = x.cuda(), y.cuda()
        with torch.no_grad():
            f = forward(model, a, b)
        f.requires_grad_()
        for arm in ("B1", *ARMS):
            aux = gpu(batch.get(arm, batch["P4"])[2])
            if arm in ("B1", "P1"):
                v, z, _, _ = dense(a, b, f, arm, aux.get("band"))
            else:
                v, z = sparse(a, b, f, aux["rel"], arm)
            norm = float(
                reduce(gradient(v, [f]).double().square().sum()).sqrt() / world()
            )
            info = (
                reduce(aux["coverage"].sum(0)).tolist()
                if "coverage" in aux
                else [0] * 4
            )
            records.append(
                dict(
                    arm=arm,
                    batch=step,
                    norm=norm,
                    raw=float(reduce(v.detach()) / world()),
                    weight=float(z[0]),
                    positive=int(z[1]),
                    active=int(z[3]),
                    eligible=info[1],
                    kept=info[3],
                )
            )
        if rank == 0 and step % 10 == 0:
            print(utc(), step, flush=True)
        if step == 50:
            break
    if rank == 0:
        check(len(records) == 400, "missing batches")
        result = thresholds(records)
        check("P4" in result["scales"], result)
        save(path / "batches.csv", records)
        save(
            path / "results.json",
            dict(**result, parent=sha(init_g(c)), batches=sha(path / "batches.csv")),
        )
        print(result)
