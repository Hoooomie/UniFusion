"""R7 paired DDP, matching the R6 data stream, optimizer and frozen model."""

import copy, os, sys, time
from pathlib import Path
import cv2
import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel
import compare
from r6_common import DIAG, check, read, save, sha, train, utc
from r6_loss import world, reduce
from r6_train import (
    make_model,
    batches,
    params,
    forward,
    gradient,
    assign,
    gram,
    stats_row,
    fingerprint,
)
from r7_common import matrix, protocol
from r7_loss import terms


def means(v):
    return (reduce(torch.stack(v).detach()) / world()).tolist()


def unscaled(fn, a, b, f, h):
    _, g, i, s = fn.fusion_terms(a, b, f.float())
    return i / 20, g / 20, s / 10, h


def diagnostics(model, opt, fn, a, b, x):
    with torch.random.fork_rng(devices=[a.device.index]):
        m = copy.deepcopy(model)
        ps = params(m)
        adam = torch.optim.Adam(ps, lr=2e-5, fused=True)
        adam.load_state_dict(copy.deepcopy(opt.state_dict()))
        f = forward(m, a, b)
        vals, z, c, factor, h = terms(fn, a, b, f, x, True)
        check(
            c.min() >= 0 and c.max() <= 1 and not c.requires_grad, "invalid source map"
        )
        all_c = [torch.empty_like(c) for _ in range(world())]
        dist.all_gather(all_c, c.contiguous())
        flat = torch.cat(all_c).flatten()
        quant = torch.quantile(
            flat, flat.new_tensor([0.05, 0.25, 0.5, 0.75, 0.95])
        ).tolist()
        if factor is None:
            factor = torch.ones_like(c)
        alpha, zero = means([x.intensity * factor.mean(), (factor == 0).float().mean()])
        og = [gradient(v, [f]) for v in vals]
        pg = [reduce(gradient(v, ps)) / world() for v in vals]
        result = dict(
            output=gram(og, True),
            parameters=gram(pg, False),
            relation=stats_row(z),
            c_mean=flat.mean().item(),
            c_saturated=(flat == 1).float().mean().item(),
            effective_alpha=alpha,
            zero_weight=zero,
            **dict(zip(("c05", "c25", "c50", "c75", "c95"), quant)),
            before=means(vals),
            raw_before=means(unscaled(fn, a, b, f, h)),
        )
        assign(ps, reduce(gradient(sum(vals), ps)) / world())
        adam.step()
        with torch.no_grad():
            new = forward(m, a, b)
            after, _, _, _, h2 = terms(fn, a, b, new, x)
            result.update(
                after=means(after), raw_after=means(unscaled(fn, a, b, new, h2))
            )
    return result


def run_train(run, c, mode, stop):
    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", rank)
    cv2.setNumThreads(0)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision("high")
    dist.init_process_group("nccl", device_id=device)
    check(world() == 2, "DDP")
    if mode == "regression":
        from r7_checks import regression

        return regression(run, rank)
    x = matrix(run)[c]
    path = train(run, c, mode)
    path.mkdir(parents=True, exist_ok=True)
    smoke = mode in ("straight", "resume")
    steps = 20 if smoke else 2000
    protocol_data = protocol(run, x, steps)
    model = make_model(x.reference).to(device).train()
    frozen = compare.gates.frozen_hash(model)
    check(
        (frozen, compare.gates.common_hash(model))
        == (protocol_data["frozen"], protocol_data["shared"]),
        c,
    )
    wrapped = DistributedDataParallel(
        model, device_ids=[rank], gradient_as_bucket_view=True
    )
    ps = params(model)
    check(
        sum(p.numel() for p in ps) == (229147 if x.arch == "F2" else 501451),
        "trainable",
    )
    opt = torch.optim.Adam(ps, lr=2e-5, fused=True)
    schedule = torch.optim.lr_scheduler.LambdaLR(opt, lambda n: 1.0)
    ema = {
        k: p.detach().clone() for k, p in model.named_parameters() if p.requires_grad
    }
    fn = compare.fusion_loss_vif_rec().cuda()
    if (path / "protocol.json").exists():
        check(read(path / "protocol.json") == protocol_data, "protocol drift")
    latest = path / "latest.pt"
    start = 0
    elapsed = 0.0
    if latest.exists():
        st = torch.load(latest, map_location="cpu", weights_only=True)
        check(st["protocol"] == protocol_data, latest)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["optimizer"])
        schedule.load_state_dict(st["scheduler"])
        for name, v in ema.items():
            v.copy_(st["ema"][name])
        start = st["step"]
        elapsed = st["seconds"]
    if rank == 0:
        save(path / "protocol.json", protocol_data)
    if start >= (stop or steps):
        return
    stream = batches(run, "B1", x.seed, rank, start)
    t0 = time.monotonic()
    for step in range(start + 1, (stop or steps) + 1):
        ir, y, _ = next(stream)
        if smoke or step in (1, 20, 200, 2000):
            fingerprint(x.reference, path, rank, step, ir, y)
        a, b = ir.cuda(non_blocking=True), y.cuda(non_blocking=True)
        if step in DIAG:
            row = diagnostics(model, opt, fn, a, b, x)
            if rank == 0:
                save(path / f"grad-{step}.json", row)
        opt.zero_grad(set_to_none=True)
        f = forward(wrapped, a, b)
        losses, stats, _, factor, _ = terms(fn, a, b, f, x)
        total = sum(losses)
        valid = torch.isfinite(total)
        if factor is not None:
            valid = valid & (factor.min() >= 0)
        check(reduce(valid.int()).item() == world(), "invalid loss or negative weight")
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
                reduce(torch.stack([total.detach(), *(v.detach() for v in losses)]))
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
                        dict(step=step, sha256=sha(g), protocol=protocol_data),
                    )
                    if step == steps:
                        reloaded = make_model(x.reference, g).cuda().eval()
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
                            protocol=protocol_data,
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
