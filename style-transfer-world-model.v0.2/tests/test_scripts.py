"""The scripts end to end on synthetic data: stylize.py, evaluate.py, grouping.py (fake BSDS500) and
benchmark.py (fake Sintel), with the smoke checkpoints."""

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from conftest import ROOT, blobs_clip

from stwm_utils.data import write_video
from stwm_utils.testing import SCRIPTS, fake_sintel_zips, texture

ENTITY = ["--entities", "3", "--style-entities", "2", "--min-style-cells", "4", "--window", "4", "--overlap", "1"]


def script(*args: str) -> subprocess.CompletedProcess:
    # the dashboard package as uv installs it; conftest.py only puts it on this process's path
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT.parent / "training-dashboard" / "python"),
                                                         os.environ.get("PYTHONPATH", "")])}
    r = subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return r


@pytest.fixture(scope="module")
def media(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("media")
    (tmp / "videos").mkdir()
    (tmp / "styles").mkdir()
    write_video(tmp / "videos" / "blobs.avi", list(blobs_clip(8, 64, 96)), 12)
    for i in range(2):
        cv2.imwrite(str(tmp / "styles" / f"s{i}.png"), texture(80, 96, seed=10 + i))
    return tmp


def test_stylize(media, smoke_ckpt, affinity_ckpt):
    _, ckpt = smoke_ckpt
    out = media / "out"
    script("scripts/stylize.py", "--video", str(media / "videos" / "blobs.avi"), "--style", str(media / "styles" / "s0.png"),
           "--ckpt", str(ckpt), "--out", str(out), "--size", "64", "--style-size", "64", "--sweep", "0.4", "0.8",
           "--affinity", str(affinity_ckpt[2]), "--colour-mode", "entity", "--max-gain", "1.5", *ENTITY)
    stem = "blobs__s0__k3-2"
    assert (out / f"{stem}__a0.40.avi").exists() and (out / f"{stem}__a0.80__side_by_side.avi").exists()
    sheet = cv2.imread(str(out / f"{stem}__sheet.png"))
    assert sheet is not None and sheet.shape[0] > 3 * 64                       # input, entities, two alphas
    scores = json.loads((out / f"{stem}__scores.json").read_text())
    assert set(scores) == {"0.40", "0.80"}
    s = scores["0.80"]
    assert s["entities"] >= 2 and s["settings"]["colour_mode"] == "entity" and s["settings"]["max_gain"] == 1.5
    assert 0 < s["entity_stability"] <= 1 and np.isfinite(s["flicker_rel_warp"])


def test_evaluate(media, smoke_ckpt):
    tmp, ckpt = smoke_ckpt
    script("scripts/evaluate.py", "--videos", str(media / "videos"), "--styles", str(media / "styles"),
               "--ckpt", str(ckpt), "--config", "configs/smoke.toml", "--set", f"run.logdir={tmp / 'eval-runs'}",
               "--frames", "6", "--size", "64", "--max-gain", "1.5", *ENTITY)
    run = next((tmp / "eval-runs").iterdir())
    meta = json.loads((run / "run.json").read_text())
    assert meta["status"] == "done" and {g["status"] for g in meta["gates"]} <= {"pass", "fail", "warn"}
    assert len(meta["gates"]) == 3                                  # flicker, edges, reference swap (two styles)


def fake_bsds(folder: Path, n: int = 2, h: int = 72, w: int = 96) -> None:
    """BSDS500-shaped files: an image and a .mat with two human segmentations (left/right, top/bottom)."""
    import scipy.io

    folder.mkdir(parents=True)
    for i in range(n):
        img = texture(h, w, seed=20 + i) // 4
        img[:, w // 2:] += 190                                      # a dark left half, a bright right half
        cv2.imwrite(str(folder / f"{100 + i}.jpg"), img)
        a = np.ones((h, w), np.uint16)
        a[:, w // 2:] = 2
        b = np.ones((h, w), np.uint16)
        b[h // 2:] = 2
        gt = np.empty((1, 2), dtype=object)
        for j, seg in enumerate((a, b)):
            gt[0, j] = {"Segmentation": seg, "Boundaries": np.zeros((h, w), np.uint8)}
        scipy.io.savemat(folder / f"{100 + i}.mat", {"groundTruth": gt})


def test_grouping(tmp_path, smoke_ckpt, affinity_ckpt):
    _, ckpt = smoke_ckpt
    fake_bsds(tmp_path / "bsds")
    out = tmp_path / "g.json"
    r = script("scripts/grouping.py", "--bsds", str(tmp_path / "bsds"), "--ckpt", str(ckpt), "--ks", "2", "4",
               "--fine-regions", "20", "--affinity", str(affinity_ckpt[2]), "--betas", "0", "1", "--out", str(out))
    res = json.loads(out.read_text())
    assert set(res["summary"]) == {"0", "1"} and len(res["images"]) == 2
    for sm in res["summary"].values():
        assert 0 < sm["ods"] <= sm["ois"] <= 1 and sm["ois"] <= sm["best_node"] + 1e-9
    assert "ODS" in r.stdout
    script("scripts/grouping.py", "--bsds", str(tmp_path / "bsds"), "--ckpt", str(ckpt), "--features", "lab",
           "--ks", "2", "--out", str(tmp_path / "lab.json"))
    lab = json.loads((tmp_path / "lab.json").read_text())["summary"]["0"]
    # Lab finds the halves: covering 1 for the left/right annotator, 1/3 (the IoU of a half with a quarter) for the other
    assert lab["ods"] == pytest.approx(2 / 3, abs=1e-6)


def test_benchmark(tmp_path, smoke_ckpt):
    _, ckpt = smoke_ckpt
    fake_sintel_zips(tmp_path / "cache")
    script(str(SCRIPTS / "get_sintel.py"), "--sequences", "all", "--cache", str(tmp_path / "cache"), "--out",
           str(tmp_path / "sintel"))
    (tmp_path / "styles").mkdir()
    cv2.imwrite(str(tmp_path / "styles" / "s0.png"), texture(96, 128, seed=10))
    out = tmp_path / "out"
    script("scripts/benchmark.py", "--sintel", str(tmp_path / "sintel"), "--styles", str(tmp_path / "styles"),
           "--ckpt", str(ckpt), "--config", "configs/smoke.toml", "--set", f"run.logdir={tmp_path / 'runs'}",
           "--frames", "6", "--scale", "1", "--every", "2", "--long-gap", "3", "--bootstrap", "20",
           "--judge-weights", "random", "--style-size", "80", "--alphas", "0.6", "--out", str(out), *ENTITY)
    rows = list(csv.DictReader(open(out / "results.csv")))
    assert {r["method"] for r in rows} >= {"input", "stwm@0.6"} and len(rows) >= 2
