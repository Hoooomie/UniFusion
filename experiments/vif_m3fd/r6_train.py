"""Independent paired training. The R5 sampler, initialization and optimizer stay unchanged."""

import copy, os, sys, time, math
from pathlib import Path
import cv2
import torch
import numpy as np
from torch import distributed as dist
from torch.utils.data import DataLoader, DistributedSampler, default_collate
from torch.nn.parallel import DistributedDataParallel
import compare
from r3_loss import objective
from r6_common import (
    SPLIT,
    DIAG,
    R5,
    HERE,
    check,
    history,
    init_g,
    read,
    save,
    sha,
    train,
    parts,
    folder,
    utc,
)
from r6_loss import dense, world, reduce, loss, project
from utils.utils_image import augment_img


def make_model(c, ck=None):
    a, l, s = parts(c)
    model = compare.build_model("original", s, False, 4)
    compare.gates.configure(
        model, "Aref", s, None, parent=init_g(c), training=ck is None, fuser=a
    )
    model.r3_token_mode = "native"
    if ck is not None:
        model.load_state_dict(
            torch.load(ck, map_location="cpu", weights_only=True), strict=True
        )
    return model


def needs_p(arm):
    return arm.startswith("P") or arm in ("J1", "J2", "C4", "C5")


class Data:
    def __init__(self, run, arm):
        self.run, self.arm = run, arm
        self.samples = compare.dataset("train", 128, SPLIT)
        self.samples.dataset.opt["return_geometry"] = True
        if arm.startswith("A") or arm == "J2":
            self.mean = read(run / "cache/q/ready.json")["average"]
        if needs_p(arm):
            from r6_pairs import crop

            self.crop = crop

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        item = self.samples[index]
        h, w, m = item.pop("geometry")
        k = Path(item["A_path"]).stem
        arm = self.arm

        def tile(arr):
            return np.ascontiguousarray(
                augment_img(arr[h : h + 128, w : w + 128], m), dtype="f"
            )

        aux = {}
        if hasattr(self, "mean"):
            x = np.load(self.run / "cache/q" / (k + ".npy"), mmap_mode="r")
            if arm == "A1":
                q = np.full((128, 128), self.mean, "f")
            elif arm == "A2":
                q = np.full((128, 128), np.mean(x, dtype="d"), "f")
            elif arm == "A3":
                yy, xx = [
                    (start + np.arange(128) - n // 2) % n
                    for start, n in zip((h, w), x.shape)
                ]
                q = tile_shift(x[np.ix_(yy, xx)], m)
            else:
                q = tile(x)
            aux["q"] = q[None].copy()
        if needs_p(arm):
            aux.update(self.crop(self.run, k, h, w, m, arm))
        if arm in ("C4", "C5"):
            target = np.load(self.run / "cache/proj" / (k + ".npy"), mmap_mode="r")
            aux["target"] = tile(target).transpose(2, 0, 1).copy()
        return item["A"], item["B"], aux


def tile_shift(x, m):
    return np.ascontiguousarray(augment_img(x, m), dtype="f")


def collate(batch):
    a, b, aux = zip(*batch)
    data = {}
    for key in aux[0]:
        vals = [x[key] for x in aux]
        if key in ("rel", "ir"):
            data[key] = [
                torch.from_numpy(
                    np.concatenate(
                        [v + j * 128**2 if t < 2 else v for j, v in enumerate(z)]
                    )
                )
                for t, z in enumerate(zip(*vals))
            ]
        else:
            data[key] = default_collate(vals)
    return torch.stack(a), torch.stack(b), data


def batches(run, arm, s, rank, start):
    dataset = Data(run, arm)
    sampler = DistributedSampler(
        dataset, num_replicas=2, rank=rank, seed=s, drop_last=True
    )
    rng = torch.Generator()
    loader = DataLoader(
        dataset,
        batch_size=8,
        sampler=sampler,
        generator=rng,
        num_workers=3,
        drop_last=True,
        pin_memory=True,
        collate_fn=collate,
    )
    epoch, skip = divmod(start, len(loader))
    while True:
        sampler.set_epoch(epoch)
        rng.manual_seed(s + 1000 * epoch + rank)
        for i, batch in enumerate(loader):
            if i >= skip:
                yield batch
        epoch += 1
        skip = 0


def gpu(aux):
    return {
        k: [v.cuda(non_blocking=True) for v in x]
        if isinstance(x, list)
        else x.cuda(non_blocking=True)
        for k, x in aux.items()
    }


def fingerprint(c, path, rank, step, a, b):
    file = f"batch-{rank}-{step}.sha256"
    h = compare.gates.digest([("ir", a), ("vis", b)])
    if step in (1, 20, 200, 2000):
        for l in ["L0", "VIS"]:
            ref = folder(R5, f"s{parts(c)[2]}-F2-{l}") / file
            check(h == ref.read_text().strip(), (c, ref, h))
    save(path / file, h + "\n")


def params(m):
    return [p for p in m.parameters() if p.requires_grad]


def forward(m, a, b):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return m(a, b, stage="predict").float()


def gradient(term, inputs):
    grads = torch.autograd.grad(term, inputs, retain_graph=True)
    return torch.cat([g.detach().flatten() for g in grads])


def assign(ps, flat):
    for p, g in zip(ps, flat.split([p.numel() for p in ps])):
        p.grad = g.view_as(p).clone()


def gram(x, output):
    g = torch.stack(x).double()
    mat = g @ g.T
    if output:
        mat = reduce(mat) / world() ** 2
    norm = mat.diag().clamp_min(0).sqrt()
    return dict(
        norm=norm.tolist(),
        dot=mat.tolist(),
        cos=[
            [float(v) if torch.isfinite(v) else None for v in row]
            for row in mat / torch.outer(norm, norm)
        ],
    )


def stats_row(z):
    w, n, total, on, gap, penalty, fail = z.tolist()
    return dict(
        weight=w,
        positive=n,
        valid=n / max(total, 1),
        active=on / max(n, 1),
        gap=gap / max(w, 1e-8),
        hinge=penalty / max(w, 1e-8),
        violated=fail / max(w, 1e-8),
    )


def diagnostics(model, opt, fn, a, b, arm, aux, scale, step):
    result = {}
    with torch.random.fork_rng(devices=[a.device.index]):
        m = copy.deepcopy(model)
        ps = params(m)
        adam = torch.optim.Adam(ps, lr=2e-5, fused=True)
        adam.load_state_dict(copy.deepcopy(opt.state_dict()))
        f = forward(m, a, b)
        vals, z, extra, groups = loss(fn, a, b, f, arm, aux, scale, True)
        if step == 1:
            h = objective(a, b, f, "VIS", distributed=True)[0]
            ref = dense(a, b, f)[0]
            for x, y in [
                (ref, h),
                (gradient(ref, [f]), gradient(h, [f])),
                (gradient(ref, ps), gradient(h, ps)),
            ]:
                torch.testing.assert_close(x, y, rtol=1e-5, atol=1e-7)
            for name, img in [
                ("max", torch.maximum(a, b)),
                ("vis", b),
                ("mean", (a + b) / 2),
                ("parent", f.detach()),
            ]:
                _, counts, _, _ = dense(a, b, img)
                result[name] = stats_row(counts)
            check(result["vis"]["hinge"] < 1e-7, result["vis"])
            # One rank and both ranks empty. All ranks participate in both reductions.
            for empty in [False, True]:
                x = torch.zeros_like(a) if empty or dist.get_rank() == 0 else a
                trial = dense(x, b, f)[0]
                check(
                    torch.isfinite(trial)
                    and torch.isfinite(gradient(trial, [f])).all(),
                    "empty rank",
                )
                if empty:
                    check(trial == 0, "empty batch")
        og = [gradient(v, [f]) for v in vals]
        pg = [reduce(gradient(v, ps)) / world() for v in vals]
        result.update(
            output=gram(og, True), parameters=gram(pg, False), relation=stats_row(z)
        )
        result["extra"] = {
            k: (reduce(v.detach().clone()) / world()).tolist() for k, v in extra.items()
        }
        result["groups"] = {}
        for k, (v, row) in groups.items():
            g = gradient(v, [f])
            result["groups"][k] = dict(
                **stats_row(reduce(row)),
                grad=float(reduce(g.square().sum()).sqrt() / (z[0] + 1e-8)),
            )
        assign(ps, project(pg) if arm == "C6" else sum(pg))
        adam.step()
        with torch.no_grad():
            result["before"] = (reduce(torch.stack(vals)) / world()).tolist()
            after = loss(fn, a, b, forward(m, a, b), arm, aux, scale)[0]
            result["after"] = (reduce(torch.stack(after)) / world()).tolist()
    return result


def run_train(run, c, mode, stop):
    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", rank)
    cv2.setNumThreads(0)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision("high")
    dist.init_process_group("nccl", device_id=device)
    check(world() == 2, "DDP")
    arch, arm, s = parts(c)
    path = train(run, c, mode)
    path.mkdir(parents=True, exist_ok=True)
    smoke = mode in ("straight", "resume")
    steps = 20 if smoke else 2000
    if mode == "calibrate":
        from r6_calibrate import calibrate

        return calibrate(run, c, rank)
    model = make_model(c).to(device).train()
    frozen = compare.gates.frozen_hash(model)
    ref = read(folder(R5, history(c)) / "protocol.json")
    check(
        (frozen, compare.gates.common_hash(model), sha(init_g(c)))
        == (ref["frozen_sha256"], ref["shared_sha256"], ref["init_checkpoint_sha256"]),
        c,
    )
    wrapped = DistributedDataParallel(
        model, device_ids=[rank], gradient_as_bucket_view=True
    )
    ps = params(model)
    check(
        sum(p.numel() for p in ps) == (229147 if arch == "F2" else 501451), "trainable"
    )
    opt = torch.optim.Adam(ps, lr=2e-5, fused=True)
    schedule = torch.optim.lr_scheduler.LambdaLR(opt, lambda n: 1.0)
    ema = {
        k: p.detach().clone() for k, p in model.named_parameters() if p.requires_grad
    }
    fn = compare.fusion_loss_vif_rec().cuda()
    scale = 1.0
    files = [HERE / "r6_train.py", HERE / "r6_loss.py", run / "manifest.json"]
    if needs_p(arm):
        cal = run / "calibration" / arch / "results.json"
        files.extend([cal, HERE / "r6_pairs.py", run / "cache/rel/ready.json"])
        scales = read(cal)["scales"]
        scale = scales.get(arm, scales["P4"])
    if arm in ("C4", "C5"):
        files.append(run / "cache/proj/ready.json")
    if arm.startswith("A") or arm == "J2":
        files.append(run / "cache/q/ready.json")
    protocol = dict(
        cell=c,
        steps=steps,
        seed=s,
        architecture=arch,
        arm=arm,
        parent=sha(init_g(c)),
        batch=16,
        world=2,
        patch_size=128,
        workers=3,
        amp="bf16",
        lr=2e-5,
        scale=scale,
        frozen=frozen,
        inputs={str(p.relative_to(compare.ROOT)): sha(p) for p in files},
    )
    latest = path / "latest.pt"
    start = 0
    elapsed = 0.0
    if latest.exists():
        st = torch.load(latest, map_location="cpu", weights_only=True)
        check(st["protocol"] == protocol, latest)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["optimizer"])
        schedule.load_state_dict(st["scheduler"])
        for name, v in ema.items():
            v.copy_(st["ema"][name])
        start = st["step"]
        elapsed = st["seconds"]
    if rank == 0:
        save(path / "protocol.json", protocol)
    if start >= (stop or steps):
        return
    stream = batches(run, arm, s, rank, start)
    t0 = time.monotonic()
    for step in range(start + 1, (stop or steps) + 1):
        x, y, aux = next(stream)
        if smoke or step in (1, 20, 200, 2000):
            fingerprint(c, path, rank, step, x, y)
        a, b = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
        aux = gpu(aux)
        if step in DIAG:
            row = diagnostics(model, opt, fn, a, b, arm, aux, scale, step)
            if rank == 0:
                save(path / f"grad-{step}.json", row)
        opt.zero_grad(set_to_none=True)
        f = forward(model if arm == "C6" else wrapped, a, b)
        terms, stats, extras, _ = loss(fn, a, b, f, arm, aux, scale)
        total = sum(terms)
        if arm == "C6":
            assign(ps, project([reduce(gradient(v, ps)) / world() for v in terms]))
        else:
            total.backward()
        if step in DIAG:
            check(
                all(
                    (p.grad is not None and torch.isfinite(p.grad).all())
                    if p.requires_grad
                    else p.grad is None
                    for p in model.parameters()
                ),
                "gradient",
            )
        opt.step()
        schedule.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.values()), ps, 0.001)
        if step in DIAG or step % 100 == 0 or step == stop:
            z = (
                reduce(torch.stack([total.detach(), *(x.detach() for x in terms)]))
                / world()
            )
            check(torch.isfinite(z).all(), "invalid loss")
            seconds = elapsed + time.monotonic() - t0
            state = dict(
                step=step,
                loss=float(z[0]),
                terms=z.tolist()[1:],
                seconds=seconds,
                remaining_s=(steps - step) * seconds / step,
                peak_mib=torch.cuda.max_memory_allocated() / 2**20,
                lr=opt.param_groups[0]["lr"],
                resumed_from=start,
                **stats_row(stats),
            )
            if rank == 0:
                print("TRAIN", utc(), c, state, flush=True)
            if step % 500 == 0 or step in (steps, stop):
                check(compare.gates.frozen_hash(model) == frozen, "frozen buffers")
                if rank == 0:
                    compare.check_disk()
                    state.update(frozen_verified=True)
                    g = path / f"{step}_G.pth"
                    tmp = g.with_suffix(".partial")
                    torch.save(model.state_dict(), tmp)
                    tmp.replace(g)
                    save(
                        g.with_suffix(".json"),
                        dict(step=step, sha256=sha(g), protocol=protocol),
                    )
                    if step == steps:
                        reloaded = make_model(c, g).cuda().eval()
                        crop = (a[:1, :, :-1, :-3], b[:1, :, :-1, :-3])
                        with torch.no_grad():
                            torch.testing.assert_close(
                                reloaded.predict(*crop),
                                model.eval().predict(*crop),
                                atol=1e-5,
                                rtol=0,
                            )
                        state["reload_verified"] = True
                    tmp = latest.with_suffix(".partial")
                    torch.save(
                        dict(
                            step=step,
                            seconds=seconds,
                            protocol=protocol,
                            model=model.state_dict(),
                            ema=ema,
                            optimizer=opt.state_dict(),
                            scheduler=schedule.state_dict(),
                            stats=state,
                        ),
                        tmp,
                    )
                    tmp.replace(latest)
                    save(path / f"step-{step}.json", state)
                    if step == steps:
                        final = path / "final.pt"
                        if not final.exists():
                            os.link(latest, final)
                        save(
                            path / "verified.json", dict(sha256=sha(g), seconds=seconds)
                        )
                dist.barrier()


if __name__ == "__main__":
    try:
        run_train(Path(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4]))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
