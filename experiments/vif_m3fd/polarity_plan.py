"""Round two. Names are also strict standalone-checkpoint identifiers."""

from dataclasses import asdict, dataclass
from itertools import product

LOSSES = ("L0", "Lall", "Lconf", "Ldir")
RADII = (8, 16, 32)
WARMUP = 100
STEPS = 2000


@dataclass(frozen=True)
class Cell:
    architecture: str
    mechanism: str = "Base"
    reference: str = "None"
    loss: str = "L0"

    @property
    def name(self):
        if self.architecture == "E0":
            return "E0ft"
        if self.mechanism == "Base" and self.loss == "L0":
            return self.architecture
        return "-".join(x for x in asdict(self).values() if x != "None")

    @property
    def parent(self):
        return "E0" if self.architecture == "E0" else "E2"

    def protocol(self):
        return dict(
            **asdict(self),
            version="polarity_v1",
            parent=self.parent,
            lambda_contrast=int(self.loss != "L0"),
            ramp_steps=WARMUP,
            edge_scale=1 / 24,
            smoothing=5,
            radii=list(RADII),
            low=5,
            high=20,
        )


def cells():
    for arch in ("A11", "B12"):
        losses = LOSSES if arch == "A11" else ("Lconf", "Ldir")
        for method, ref, loss in product(("Sign", "Pos", "Pick"), ("Auto", "VIS"), losses):
            if method != "Pick" or arch == "A11":
                yield Cell(arch, method, ref, loss)
        for loss in losses:
            if arch == "A11" or loss == "Lconf":
                yield Cell(arch, "Base", "VIS" if loss == "Ldir" else "None", loss)
            if arch == "A11" and loss != "Ldir":
                yield Cell(arch, "Mix", "None", loss)
    yield Cell("B12")
    yield Cell("E0")


MATRIX = {c.name: c for c in cells()}
REUSE = ("A11", "B12")
TRAIN = {n: c for n, c in MATRIX.items() if n not in REUSE}
FIXED = ("Sharpen", "Stronger")


def interventions(cell):
    if cell.mechanism != "Sign":
        return ()
    # VIS is already fixed in Sign-VIS.
    return ("no_flip", "fixed_ir", "off", "roll") + (("fixed_vis",) if cell.reference == "Auto" else ())
