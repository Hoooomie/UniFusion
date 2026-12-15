"""Render an offline report. Image links stay relative to the local repository."""

import json
import os
from collections import defaultdict
from pathlib import Path

from gate_windows import DATA, IDS
from polarity_plan import MATRIX


def render(dest, root, seed, plan, summary, paired, effects, checks, profile):
    values = defaultdict(lambda: defaultdict(dict))
    for row in summary:
        values[row["subset"]][row["metric"]][row["name"]] = row["value"]
    cells = {}
    for name, cell in MATRIX.items():
        if name in plan and cell.architecture in ("A11", "B12"):
            label = cell.mechanism
            if label not in ("Base", "Mix"):
                label += " · " + cell.reference
            cells[name] = [cell.architecture, label, cell.loss]
    data = {
        "seed": seed,
        "values": values,
        "cells": cells,
        "checks": checks,
        "profile": profile,
        "ids": IDS,
        "eval": os.path.relpath(root, dest),
        "source": os.path.relpath(DATA / "test", dest),
        "names": list(plan),
        "paired": paired,
        "effects": effects,
        "directions": [n for n in plan if (root / n / "M3FD/direction" / (IDS[0] + ".png")).exists()],
        "bases": [n for n in plan if (root / n / "M3FD/base" / (IDS[0] + ".png")).exists()],
    }
    template = Path(__file__).with_name("polarity_dashboard.html").read_text()
    raw = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    (dest / "index.html").write_text(template.replace("{{DATA}}", raw.replace("</", "<\\/")))
