"""Training-only IR residual projection. A single shared coordinate draw per step."""

import compare
import torch
import torch.nn.functional as F
from r3_common import SPLIT, VIT, check, save, sha
from r3_loss import Adapter
from r3_probe import native
from torch.utils.data import DataLoader


def info(ir, vis):
    n, p, _ = ir.shape
    own = torch.arange(n, device=ir.device).repeat_interleave(p)
    idx = torch.arange(n * p, device=ir.device)
    z = F.normalize(ir.flatten(0, 1), dim=-1) @ F.normalize(vis.flatten(0, 1), dim=-1).T / 0.1
    logits = z.masked_fill((own[:, None] == own[None, :]) & (idx[:, None] != idx[None, :]), -torch.inf)
    return 0.5 * (F.cross_entropy(logits, idx) + F.cross_entropy(logits.T, idx))


def train(path, mode):
    torch.manual_seed(0)
    vit = compare.load_dino_backbone(VIT).requires_grad_(False).eval().cuda()
    adapter = Adapter().cuda()
    start_hash = compare.gates.digest(adapter.state_dict().items())
    opt = torch.optim.AdamW(adapter.parameters(), lr=0.001, weight_decay=0.01)
    rng = torch.Generator().manual_seed(0)
    coords = torch.Generator().manual_seed(1)
    data = compare.dataset("train", 128, SPLIT)
    loader = DataLoader(data, batch_size=16, shuffle=True, num_workers=3, drop_last=True, generator=rng)
    log = []
    it = iter(loader)
    for step in range(1, 1001):
        pair = next(it, None)
        if pair is None:
            it = iter(loader)
            pair = next(it)
        ix = torch.randperm(64, generator=coords)[:16]
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            a, b = [
                vit.get_intermediate_layers(native(pair[k].cuda(), "native"), n=1, norm=True, reshape=False)[
                    0
                ][:, ix].float()
                for k in ("A", "B")
            ]
        if mode == "scrambled":
            b = b.roll(1, 0)
        z = adapter(a)
        opt.zero_grad()
        loss = info(z, b) + 0.1 * (z - a).square().mean()
        loss.backward()
        opt.step()
        check(loss.isfinite().item(), "adapter loss")
        row = dict(
            step=step,
            loss=loss.item(),
            unique=len(set(pair["A_path"])),
            batch=compare.gates.digest([("a", a), ("ix", ix)]),
        )
        if step % 100 == 0 or step == 1:
            centered = z.detach().flatten(0, 1)
            val = torch.linalg.svdvals(centered - centered.mean(0))
            prob = val / val.sum()
            row.update(
                variance=centered.var(0).mean().item(),
                effective_rank=torch.exp(-torch.special.xlogy(prob, prob).sum()).item(),
            )
        log.append(row)
    save(path / "adapter.csv", log)
    torch.save(adapter.state_dict(), path / "adapter.pt")
    return dict(initial=start_hash, sha256=sha(path / "adapter.pt"), mode=mode, steps=1000)
