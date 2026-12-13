"""The Track A benchmark script end to end: fake Sintel clips through get_sintel.py, a smoke STWM
checkpoint, every method scored with random judge weights (no downloads)."""

import csv
import os
import subprocess
import sys
from pathlib import Path

import cv2
import pytest

from stwm_utils.config import load_config
from stwm_utils.testing import SCRIPTS, fake_sintel_zips, texture
from stwm_utils.training import train_decoder

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def bench_data(tmp_path_factory):
    """Two fake Sintel clips through get_sintel.py, two style images, a smoke STWM checkpoint."""
    tmp = tmp_path_factory.mktemp("bench")
    fake_sintel_zips(tmp / "cache")
    r = subprocess.run([sys.executable, str(SCRIPTS / "get_sintel.py"), "--sequences", "all", "--cache",
                        str(tmp / "cache"), "--out", str(tmp / "sintel")], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    (tmp / "styles").mkdir()
    for i in range(2):
        cv2.imwrite(str(tmp / "styles" / f"s{i}.png"), texture(96, 128, seed=10 + i))
    over = [f"run.logdir={tmp / 'runs'}", f"run.ckpt_dir={tmp / 'ck'}", f"data.cache_dir={tmp / 'cache-stwm'}",
            "decoder.steps=4", "decoder.eval_every=2", "decoder.sample_every=2", "decoder.ckpt_every=2"]
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        ckpt = train_decoder(load_config("configs/smoke.toml", over))
    finally:
        os.chdir(cwd)
    return tmp, ckpt


def bench(tmp: Path, ckpt: Path, *extra: str) -> subprocess.CompletedProcess:
    cmd = [sys.executable, "scripts/benchmark.py", "--sintel", str(tmp / "sintel"), "--styles", str(tmp / "styles"),
           "--ckpt", str(ckpt), "--config", "configs/smoke.toml", "--set", f"run.logdir={tmp / 'runs'}",
           "--frames", "6", "--scale", "1", "--every", "2", "--long-gap", "3", "--bootstrap", "40",
           "--judge-weights", "random", "--style-size", "80", *extra]
    # the dashboard package as uv installs it; conftest.py only puts it on this process's path
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT.parent / "training-dashboard" / "python"),
                                                         os.environ.get("PYTHONPATH", "")])}
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return r


def test_benchmark_end_to_end_resume_and_external(bench_data):
    tmp, ckpt = bench_data
    out = tmp / "out"
    bench(tmp, ckpt, "--out", str(out), "--alphas", "0.5", "1", "--reference", "stwm@1")
    rows = list(csv.DictReader(open(out / "results.csv")))
    methods = {"input", "colour", "stwm-a0", "stwm@0.5", "stwm@1", "adain"}
    assert {r["method"] for r in rows} == methods and len(rows) == len(methods) * 2 * 2
    inp = [r for r in rows if r["method"] == "input"]
    assert all(float(r["lpips"]) == pytest.approx(0, abs=1e-6) and float(r["warp_1"]) < 1e-3 for r in inp)
    summary = list(csv.DictReader(open(out / "summary.csv")))
    assert {r["method"] for r in summary} == methods and all(r["artfid"] for r in summary)
    assert "Differences from stwm@1" in (out / "summary.md").read_text() and (out / "pareto.png").exists()

    r = bench(tmp, ckpt, "--out", str(out), "--alphas", "0.5", "1", "--reference", "stwm@1", "--resume")
    assert "[1/" not in r.stdout and len(list(csv.DictReader(open(out / "results.csv")))) == len(rows)

    inputs, ext = tmp / "inputs", tmp / "ext"
    bench(tmp, ckpt, "--export-inputs", str(inputs))
    for pair in (inputs / "pairs.csv").read_text().splitlines()[1:]:
        clip, _, name = pair.split(",")
        (ext / name).mkdir(parents=True)
        for f in (inputs / "frames" / clip).iterdir():
            (ext / name / f.name).write_bytes(f.read_bytes())
    out2 = tmp / "out2"
    bench(tmp, ckpt, "--out", str(out2), "--methods", "input", "--external", f"copy={ext}", "--skip", "cfsd", "gram")
    rows = {(r["method"], r["clip"], r["style"]): r for r in csv.DictReader(open(out2 / "results.csv"))}
    for (m, c, s), r in rows.items():
        if m == "copy":
            assert float(r["warp_1"]) == pytest.approx(float(rows["input", c, s]["warp_1"]), abs=1e-9)


def test_benchmark_timing_mode(bench_data):
    tmp, ckpt = bench_data
    r = bench(tmp, ckpt, "--out", str(tmp / "out-t"), "--time-judges", "3", "--methods", "input", "adain")
    assert "full run" in r.stdout and "art Inception" in r.stdout
