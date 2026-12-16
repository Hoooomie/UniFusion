"""Fast CPU tests for coverage, matching, pooled metrics and restart semantics."""

from collections import Counter

import numpy as np
import pytest
from gate_detection import CLASSES
from PIL import Image
from r3_common import save
from r4_audit import direct_ap
from r4_data import CELLS, QUALITY, SIZES, history, indexed, split
from r4_eval import classical
from r4_stats import detection, intervals, segmentation
from run_r4 import groups, schedule, tasks


def test_matrix():
    jobs = tasks()
    assert Counter(j["kind"] for j in jobs.values()) == {
        "train": 2,
        "render": 18,
        "costs": 9,
        "classical": 36,
        "iqa": 36,
        "FRCNN": 2,
        "FCOS": 3,
        "segment": 2,
    }
    assert len(CELLS) == 9 and len(QUALITY) == 15
    assert sum(SIZES.values()) * len(CELLS) == 8271
    assert sum(SIZES[j["ds"]] for j in jobs.values() if j["kind"] == "render") == 3128
    for key, j in jobs.items():
        for dep in j["deps"]:
            assert dep in jobs and jobs[dep]["cell"] == j["cell"] and dep != key
        if j["kind"] == "render":
            assert history(j["cell"], j["ds"]) is None
    assert "s0-E0ft.M3FD.FRCNN" not in jobs
    assert jobs["s2-E0ft.MSRS.segment"]["deps"] == ["s2-E0ft.MSRS.render"]
    assert history("s0-Aref-L0", "TNO").name == "external"
    assert split("s2-Aref-VIS") == (2, "Aref-VIS")
    with pytest.raises(ValueError):
        split("s2-A11-VIS")


def test_group_capacity_and_exclusivity():
    jobs = list(tasks().values())
    ready = sorted([j for j in jobs if j["gpus"]], key=lambda j: j["kind"] != "train")
    for limit in range(2, 9):
        pool = list(groups(ready, limit, 2))
        assert sum(group[0]["gpus"] for group in pool) <= limit
        for group in pool:
            assert len(group) <= 2
            if len(group) == 2:
                assert not any(j["kind"] in ("costs", "train") for j in group)
    assert len(list(groups(ready, 8, 2))) < len(ready)
    queue = [{"kind": kind, "gpus": 1} for kind in ("render", "FCOS", "iqa", "segment")]
    assert len(next(iter(groups(queue, 2, 2)))) == 2
    assert all(len(g) == 1 for g in groups(queue, 2, 1))
    queue[0]["retry"] = 1
    assert len(next(iter(groups(queue, 1, 2)))) == 1


def test_five_class_ap_and_repeated_instances():
    boxes = [[0.0, 0.0, 8.0, 8.0] for _ in CLASSES]
    gt = list(zip(CLASSES, boxes)) + [("Lamp", boxes[0])]
    positive = {"boxes": boxes, "labels": list(CLASSES.values()), "scores": [0.9] * 5}
    negative = {"boxes": [boxes[0]], "labels": [1], "scores": [0.99]}
    inputs = {"x": positive, "y": negative}
    source = {"boxes": {"x": gt, "y": []}}
    ids = ["x", "y"]
    w = np.array([[1, 1], [2, 0]], np.float32)
    scores = detection(inputs, source, ids, w)
    assert len(scores) == 7
    np.testing.assert_allclose(scores["People_AP50"], [0.5, 1])
    np.testing.assert_allclose(scores["mAP50"], [0.9, 1])
    np.testing.assert_allclose(scores["mAP50_95"], [0.9, 1])
    for k, value in direct_ap(inputs, source, ids).items():
        assert scores[k][0] == pytest.approx(value)
    with pytest.raises(ValueError):
        detection({"x": positive}, source, ids, w)


def test_pooled_pixel_counts():
    data = [
        {
            f"{label}_{name}": n
            for label in ("person", "car")
            for name, n in zip(("tp", "union", "actual"), counts)
        }
        for counts in [(2, 7, 4), (8, 12, 10), (0, 0, 0)]
    ]
    v = segmentation(data, np.array([[1.0, 1.0, 1.0], [0, 2, 1], [0, 0, 3]]))
    np.testing.assert_allclose(v["person_precision"], [10 / 15, 8 / 10, np.nan])
    np.testing.assert_allclose(v["person_recall"], [10 / 14, 8 / 10, np.nan])
    np.testing.assert_allclose(v["car_IoU"], [10 / 19, 8 / 12, np.nan])
    data[0]["person_tp"] = 9
    with pytest.raises(ValueError):
        segmentation(data, np.ones((1, 3)))


def test_paired_intervals_average_each_draw_before_quantiles():
    data = np.array([[1.0, 1, 3], [2.0, 3, 1], [3.0, 2, 2]])
    mean = list(intervals(data, 100))[-1]
    assert mean["delta"] == mean["ci_low"] == mean["ci_high"] == 200


def test_no_duplicate_extra_or_missing_images(tmp_path):
    target = tmp_path / "values.csv"
    for ids in [["a", "a"], ["a"], ["a", "b", "c"]]:
        save(target, [{"id": k} for k in ids])
        with pytest.raises(ValueError):
            indexed(target, ["a", "b"])
    save(target, [{"id": "a", "MI": "nan"}])
    with pytest.raises(ValueError):
        indexed(target, ["a"], ["MI"])


def test_classical_and_size_guard(tmp_path):
    rng = np.random.default_rng(20)
    pics = []
    for i in range(3):
        p = tmp_path / f"{i}.png"
        Image.fromarray(rng.integers(0, 256, (33, 45, 3), dtype=np.uint8)).save(p)
        pics.append(p)
    row = classical(("id", *pics))
    assert 0 < row["EN"] <= 8 and row["width"] == 45 and row["height"] == 33
    Image.new("RGB", (44, 33)).save(pics[0])
    with pytest.raises(ValueError):
        classical(("id", *pics))


def test_resume_complete_and_changed_output(tmp_path, monkeypatch):
    import run_r4

    j = tasks()["s0-E0ft.M3FD.classical"]
    key = "test"
    marker = tmp_path / "done/test.json"
    save(marker, {"status": "done", "sha256": "abc"})
    monkeypatch.setattr(run_r4, "check_job", lambda *_: "abc")
    schedule(tmp_path, {key: j}, 2, 2, ())
    assert j["status"] == "done"
    monkeypatch.setattr(run_r4, "check_job", lambda *_: "def")
    with pytest.raises(ValueError, match="Changed output"):
        schedule(tmp_path, {key: j}, 2, 2, ())
