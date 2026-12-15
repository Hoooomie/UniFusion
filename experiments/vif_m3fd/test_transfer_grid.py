"""CPU regression checks for the benchmark aggregation and scheduling."""

import numpy as np
import pytest
import report_msrs_grid as msrs
import report_transfer_grid as transfer
import run_external_grid as external
from PIL import Image
from run_transfer_grid import PET, select


def test_holdout_only():
    rows = {"1": {"pet_split": "train"}, "2": {"pet_split": "test"}, "3": {"pet_split": ""}}
    assert list(select(rows, PET)) == ["2"]
    assert list(select(rows, "B12")) == list(rows)


def test_psnr_bound(monkeypatch):
    a = np.array([[0, 10], [50, 80]], dtype=np.uint8)
    b = np.array([[255, 10], [100, 100]], dtype=np.uint8)
    monkeypatch.setattr(transfer, "inputs", lambda _: (None, tuple(map(Image.fromarray, (a, b))), None))
    ceiling = transfer.psnr_bounds({"k": {"subset": "MEFB"}})["k"]

    def score(f):
        mse = (np.mean((f - a) ** 2) + np.mean((f - b) ** 2)) / 2
        return 10 * np.log10(255**2 / mse)

    assert score((a.astype(float) + b) / 2) == pytest.approx(ceiling)
    assert score(a.astype(float)) < ceiling


def test_ordered_pairings():
    x = np.array([[5.0], [4.0], [10.0]])
    results = transfer.intervals({"A11": x, "B12": x + 1, PET: x + 3}, "test", ["MI"])
    scores = {(r["left"], r["right"]): r for r in results}
    assert scores["B12", "A11"]["ci_low"] == pytest.approx(1)
    assert scores["B12", PET]["ci_high"] == pytest.approx(-2)
    assert scores["A11", PET]["wins"] == 0
    deficit = transfer.intervals({"A11": x, "B12": x - 1}, "test", ["opposite_D"])[0]
    assert deficit["wins"] == 3 and deficit["delta"] == -1


def test_region_radii_and_labels():
    mask = np.ones((80, 80), dtype=np.uint8)
    mask[25:45, 30:50] = 2
    mask[25:45, 20:22] = 255
    mask[25:45, 52:58] = 0
    found = list(msrs.regions(mask))
    assert len(found) == 2
    for _, scope, box, inside, ring in found:
        assert inside.sum() == 16**2
        assert np.all(mask[box][inside] == 2)
        assert not np.isin(mask[box][ring], (2, 255)).any()
        assert np.any(mask[box][ring] == 0) == (scope == "include_0")


def test_resume_uses_completion_marker(tmp_path, monkeypatch):
    monkeypatch.setattr(external, "idle", lambda: pytest.fail("Should not request a GPU"))
    (tmp_path / "A11").mkdir()
    (tmp_path / "A11" / "complete.json").write_text("{}")
    seen = []
    external.schedule(tmp_path, ["A11"], 6, None, None, seen.append, marker="complete.json")
    assert seen == ["A11"]
    with pytest.raises(ValueError):
        external.schedule(tmp_path, [], 7, None, None, seen.append)
