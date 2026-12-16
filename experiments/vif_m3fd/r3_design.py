"""Predeclared comparisons. No task depends on measured AP, IoU or contrast."""

INJECT = ("F0", "V-mean", "I-mean", "V-min", "I-min", "V-max", "I-max")
BASES = ("IR", "VIS", "mean", "max")
EXTRA = {
    "VecMax": "P1",
    "AxisMax": "P1",
    "matched": "P2",
    "scrambled": "P2",
    "switch": "P3",
    "shared": "P4",
    "opposed": "P4",
}


def populate(run, add, cells, *, pipeline_extensions=False):
    f = run / "smoke"
    add("ddp", "ddp", f / "ddp", 2)

    def evaluate(name, path, deps, block, **kw):
        for data in ("m3fd", "msrs"):
            add(name + "." + data, data, path / data, 1, deps, name=name, block=block, **kw)
        add(name + ".stats", "stats", path, 0, [name + ".m3fd", name + ".msrs"], name=name, block=block, **kw)
        return name + ".stats"

    reg = evaluate("regression", f / "regression", [], "regression", legacy="A11", control="normal")
    for n in BASES:
        evaluate(n, run / "controls" / n, [], "control", control=n)
    for m in ("native", "random", "imagenet"):
        for kind in ("semantic", "spatial"):
            add(kind + "-" + m, kind, run / "probes" / m / kind, 0, mode=m)
    tested = {}

    def tune(key, opts, after, *, smoke_after=None):
        s = opts["seed"]
        sig = "-".join(str(opts[x]) for x in ("model", "loss", "token_mode", "extra"))
        if sig not in tested:
            tests = []
            for tag in ("resume", "straight"):
                label = f"{sig}.{tag}"
                add(
                    label,
                    "smoke",
                    f / sig / tag,
                    2,
                    ["E2-s0", "ddp", *(after if smoke_after is None else smoke_after)],
                    resume_test=tag == "resume",
                    **dict(opts, seed=0),
                )
                tests.append(label)
            tested[sig] = sig + ".verify"
            add(tested[sig], "verify", f / sig, 0, tests, **dict(opts, seed=0))
        folder = run / ("cells" if key in cells else "extensions") / key
        add(key + ".train", "train", folder / "train", 2, [f"E2-s{s}", tested[sig], *after], name=key, **opts)
        return evaluate(key, folder, [key + ".train"], **opts)

    def cell(s, a, l, t="native"):
        return f"s{s}__{a}__{l}__{t}"

    pilot = cell(0, "A11", "VIS")
    first = tune(pilot, cells[pilot], [])
    ir = cell(0, "Aref", "IR")
    second = tune(ir, cells[ir], [])
    core = [first, second]
    for s in range(3):
        for l in ("VIS", "Lconf", "L0", "IR"):
            for a in ("A11", "Aref"):
                k = cell(s, a, l)
                if k not in (pilot, ir):
                    core.append(tune(k, cells[k], [first, second, reg]))
    ref = cell(0, "A11", "L0")
    for data in ("m3fd", "msrs"):
        add(
            "same." + data,
            "inject",
            run / "interventions" / "same" / data,
            1,
            [ref + ".train"],
            name=ref,
            dataset=data,
        )
    for x in INJECT:
        evaluate(x, run / "interventions" / x, ["same.m3fd", "same.msrs"], "intervention", injected=True)
    for old in ("A11-Sign-Auto-Ldir", "A11-Sign-VIS-Ldir"):
        for ctrl in ("normal", "fixed_ir", "fixed_vis", "off"):
            k = old + "__" + ctrl
            evaluate(k, run / "interventions" / k, [], "old", legacy=old, control=ctrl)

    def gate(key):
        for ctrl in ("gate_mean", "identity", "gate_shuffle"):
            k = key + "__" + ctrl
            evaluate(k, run / "interventions" / k, [key + ".train"], "gate", source=key, control=ctrl)

    gate(pilot)
    all_main = list(core)
    for b in ("G0", "S0", "N0", "G12"):
        for k, v in cells.items():
            if v["block"] == b:
                all_main.append(tune(k, v, [*core]))
    gate(cell(0, "A01", "VIS"))
    prev = all_main
    for b in ("P1", "P2", "P3", "P4"):
        ready = []
        for extra, block in EXTRA.items():
            if b != block:
                continue
            opts = dict(
                seed=0,
                model="Aref" if b == "P1" else "A11",
                loss="L0" if b == "P1" else "VIS",
                token_mode="native",
                extra=extra,
                block=b,
            )
            deps = prev[:]
            if b == "P2":
                add(extra + ".adapter", "adapter", run / "extensions" / extra, 1, prev, **opts)
                deps.append(extra + ".adapter")
                for kind in ("semantic", "spatial"):
                    add(
                        kind + "-" + extra,
                        kind,
                        run / "probes" / extra / kind,
                        0,
                        [extra + ".adapter"],
                        mode=extra,
                    )
            # Backfill idle slots with validation runs. P2 must first freeze its own adapter.
            smoke_after = core if pipeline_extensions and b != "P2" else None
            ready.append(tune(extra, opts, deps, smoke_after=smoke_after))
            if b == "P4":
                k = extra + "__h0"
                evaluate(
                    k,
                    run / "interventions" / k,
                    [extra + ".train"],
                    "gain",
                    source=extra,
                    control="no_conflict_value",
                )
        # Keep training packages in order. Scoring the previous package needs no
        # resources from the next package's optimizer or checkpoints.
        prev = [k.removesuffix(".stats") + ".train" for k in ready] if pipeline_extensions else ready
