"""Numerical regression and paired initialization checks."""

from r3_common import check, read, save


def smoke(folder, *, persist=True):
    import torch

    a, b = folder / "straight", folder / "resume"
    left, right = [torch.load(f / "final.pt", map_location="cpu", weights_only=True) for f in (a, b)]
    check(left["protocol"] == right["protocol"] and left["scheduler"] == right["scheduler"], folder)
    for r in (0, 1):
        for i in range(1, 21):
            file = f"batch-{r}-{i}.sha256"
            check((a / file).read_bytes() == (b / file).read_bytes(), file)

    def compare(x, y):
        if isinstance(x, dict):
            check(x.keys() == y.keys(), folder)
            return max((compare(v, y[k]) for k, v in x.items()), default=0)
        if isinstance(x, torch.Tensor):
            torch.testing.assert_close(x, y, atol=1e-5, rtol=0)
            return float((x.float() - y.float()).abs().max()) if x.numel() else 0
        check(x == y, folder)
        return 0

    diff = compare(left["model"], right["model"])
    opt = compare(left["optimizer"], right["optimizer"])
    for state, step in [(left, 0), (right, 10)]:
        check(state["stats"]["resumed_from"] == step and state["stats"]["reload_verified"], folder)
    result = {
        "maximum_absolute_difference": diff,
        "optimizer_max_abs": opt,
        "lr": left["stats"]["lr"],
        "fingerprints": 40,
    }
    if persist:
        save(folder / "verified.json", result)
        print(folder, result, flush=True)
    return result


def initialization(run):
    """Rebuild each parent before training and match both protocol and shared tensors."""
    from copy import deepcopy

    import compare
    import torch
    from r3_common import parent
    from r3_worker import parent_batches
    from r4_data import R3
    from r5_fusion import configure_fuser
    from r5_train import NEW, train_dir

    verified = {}
    for s in range(3):
        f4 = parent(R3, s).parent
        model = compare.build_model("original", s, False, 4)
        compare.gates.configure(model, "E2", s, None)
        tensors = dict(model.named_parameters())
        ref = parent_batches(f4)
        for rank in (0, 1):
            key = f"{rank}-10000"
            if key not in ref:
                ref[key] = (f4 / f"batch-{key}.sha256").read_text().strip()
        for a in ("F4", *NEW):
            variant = deepcopy(model)
            configure_fuser(variant, a, s)
            for k, p in variant.named_parameters():
                check(torch.equal(tensors.setdefault(k, p), p), (s, a, k))
            path = f4 if a == "F4" else train_dir(run, s, a, "parent")
            digest = compare.gates.common_hash(variant)
            check(digest == read(path / "protocol.json")["shared_sha256"], path)
            if a != "F4":
                for key, value in ref.items():
                    check((path / f"batch-{key}.sha256").read_text().strip() == value, (path, key))
            verified[f"s{s}-{a}"] = digest
    return verified
