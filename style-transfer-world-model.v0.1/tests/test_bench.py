"""The Track A benchmark: judges on synthetic clips with known answers, get_sintel.py on a fake pair of
Sintel zips, and benchmark.py end to end with random judge weights (no downloads)."""

import csv
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from stwm import baselines, judges
from stwm.config import load_config
from stwm.train import train_decoder

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from get_sintel import EXTRAS, IMAGES, read_flo, write_flo  # noqa: E402


def texture(h: int, w: int, seed: int = 0) -> np.ndarray:
    """A smooth random RGB texture, uint8."""
    rng = np.random.default_rng(seed)
    small = rng.random((h // 8 + 2, w // 8 + 2, 3)).astype(np.float32)
    return (cv2.resize(small, (w + 16, h + 16), interpolation=cv2.INTER_CUBIC)[8:8 + h, 8:8 + w].clip(0, 1) * 255).astype(np.uint8)


def panning_clip(t: int = 8, h: int = 48, w: int = 64, dx: int = 2, seed: int = 0):
    """A texture panning dx px to the right per frame, with its exact flow: content at x in frame t is at x + dx
    in frame t + 1; the dx columns entering on the left are new."""
    big = texture(h, w + dx * t, seed)
    frames = np.stack([big[:, dx * (t - k):dx * (t - k) + w] for k in range(t)])
    flow = np.zeros((h, w, 2), np.float32)
    flow[..., 0] = dx
    valid = np.ones((h, w), bool)
    valid[:, w - dx:] = False                     # these leave the frame
    return frames, judges.ClipFlow([flow] * (t - 1), [valid] * (t - 1), "exact")


def test_flo_round_trip(tmp_path):
    f = np.random.default_rng(0).normal(size=(5, 7, 2)).astype(np.float32)
    write_flo(tmp_path / "a.flo", f)
    assert np.array_equal(read_flo((tmp_path / "a.flo").read_bytes()), f)


def test_warping_error_sees_flicker_and_chains_flow():
    frames, cf = panning_clip()
    assert judges.warping_error(frames, cf, 1) < 1e-10                          # exact flow, no flicker
    assert judges.warping_error(frames, cf, 4) < 1e-10                          # chained over 4 frames
    fl, ok = cf.chain(3)[0]
    assert np.allclose(fl[ok][:, 0], 6) and ok[:, :-6].all() and not ok[:, -6:].any()
    noisy = np.clip(frames + np.random.default_rng(1).normal(0, 8, frames.shape), 0, 255).astype(np.uint8)
    blurred = np.stack([cv2.GaussianBlur(f, (0, 0), 2) for f in noisy])
    # independent noise of sd s in both frames, 3 channels summed: 3 * 2 * s^2 (pixels in [0, 1])
    assert judges.warping_error(noisy, cf, 1) == pytest.approx(6 * (8 / 255) ** 2, rel=0.1)
    assert judges.warping_error(blurred, cf, 1) < judges.warping_error(noisy, cf, 1)   # blur hides it: why LPIPS too


def test_frechet_distance_matches_the_textbook_formula():
    rng = np.random.default_rng(0)

    def textbook(a, b):
        s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
        w, v = np.linalg.eigh(s1)
        r = (v * np.sqrt(w.clip(0))) @ v.T
        tr = np.sqrt(np.linalg.eigvalsh(r @ s2 @ r).clip(0)).sum()
        d = a.mean(0) - b.mean(0)
        return d @ d + np.trace(s1) + np.trace(s2) - 2 * tr

    for na, nb, d in [(60, 10, 24), (300, 40, 16), (9, 5, 30)]:   # incl. rank-deficient sets, as with 10 styles
        a, b = rng.normal(size=(na, d)), rng.normal(size=(nb, d)) * 1.3 + 0.2
        assert judges.frechet_distance(a, b) == pytest.approx(textbook(a, b), rel=1e-6, abs=1e-6)
    a = rng.normal(size=(50, 8))
    assert judges.frechet_distance(a, a) == pytest.approx(0, abs=1e-9)


def test_content_judges_are_zero_for_identical_frames():
    frames, _ = panning_clip(t=3, h=40, w=48)
    assert np.allclose(judges.LPIPSJudge(pretrained=False)(frames, frames), 0)
    vgg = judges.VGGJudge(pretrained=False)
    assert np.allclose(vgg.cfsd(frames, frames), 0, atol=1e-6)
    assert vgg.gram_loss(frames[:1], vgg.style_grams(frames[0]))[0] == pytest.approx(0, abs=1e-8)
    assert judges.bootstrap_ci(np.ones(20))[0] == 1


def test_adain_keeps_the_frame_size():
    frames, _ = panning_clip(t=2, h=40, w=48)
    out = baselines.AdaIN(pretrained=False)(frames, texture(64, 64, 3))
    assert out.shape == frames.shape and out.dtype == np.uint8


# ------------------------------------------------------------------------------------------ fake Sintel

def fake_sintel_zips(cache: Path, seqs=("alley_9", "cave_9"), t: int = 6, h: int = 80, w: int = 96):
    """Sintel's two training zips in miniature, named as on the server, so get_sintel.py reads them from --cache."""
    cache.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(cache / IMAGES, "w") as zi, zipfile.ZipFile(cache / EXTRAS, "w") as ze:
        for s, seq in enumerate(seqs):
            frames, cf = panning_clip(t, h, w, seed=s)
            for k in range(t):
                for p in ("final", "clean"):
                    zi.writestr(f"training/{p}/{seq}/frame_{k + 1:04d}.png",
                                cv2.imencode(".png", cv2.cvtColor(frames[k], cv2.COLOR_RGB2BGR))[1].tobytes())
                if k < t - 1:
                    tmp = cache / "tmp.flo"
                    write_flo(tmp, cf.flows[k])
                    ze.writestr(f"training/flow/{seq}/frame_{k + 1:04d}.flo", tmp.read_bytes())
                    occ = (~cf.valid[k]).astype(np.uint8) * 255
                    ze.writestr(f"training/occlusions/{seq}/frame_{k + 1:04d}.png", cv2.imencode(".png", occ)[1].tobytes())
                    ze.writestr(f"training/invalid/{seq}/frame_{k + 1:04d}.png",
                                cv2.imencode(".png", np.zeros((h, w), np.uint8))[1].tobytes())
    (cache / "tmp.flo").unlink()


@pytest.fixture(scope="module")
def bench_data(tmp_path_factory):
    """Two fake Sintel clips through get_sintel.py, two style images, a smoke STWM checkpoint."""
    tmp = tmp_path_factory.mktemp("bench")
    fake_sintel_zips(tmp / "cache")
    r = subprocess.run([sys.executable, "scripts/get_sintel.py", "--sequences", "all", "--cache", str(tmp / "cache"),
                        "--out", str(tmp / "sintel")], cwd=ROOT, capture_output=True, text=True)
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


def test_get_sintel_writes_frames_flow_and_masks(bench_data):
    tmp, _ = bench_data
    clip = tmp / "sintel" / "alley_9"
    assert len(list((clip / "frames").glob("*.png"))) == 6
    z = np.load(clip / "flow.npz")
    assert z["flow"].shape == (5, 80, 96, 2) and z["flow"].dtype == np.float16
    assert z["occluded"][:, :, -2:].all() and not z["invalid"].any()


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
