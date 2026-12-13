"""scripts/inspect_bands.py: its pictures show what stylize.py does, band by band, and the script writes its files."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from stwm.pipeline import STWM
from stwm_utils.decoder import CausalDecoder
from stwm_utils.encoders import LatentStats, build_encoder

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "inspect_bands.py"
_spec = importlib.util.spec_from_file_location("inspect_bands", SCRIPT)
ib = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ib)

ENC = dict(kind="convnextv2", variant="convnextv2_atto.fcmae", pretrained=False, checkpoint="", stage=1)
DEC = dict(widths=(32, 16, 16, 8), blocks=(1, 1, 1, 0))


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    enc = build_encoder(**ENC)
    c = enc.info.channels
    return STWM(enc, LatentStats(c), CausalDecoder(c, **DEC))


def images(seed, h=48, w=64):
    rng = np.random.default_rng(seed)
    return (rng.random((h, w, 3)) * 255).astype(np.uint8), (rng.random((40, 56, 3)) * 255).astype(np.uint8)


@pytest.mark.parametrize("sigmas", [(0.0, 2.0, 6.0), (1.5, 4.0)])
def test_all_bands_is_what_stylize_gives_and_the_band_changes_add_up(model, sigmas):
    frame, style = images(1)
    parts = ib.band_parts(model, frame, style, sigmas, [0.0, 0.7])
    # alpha 0: moving one band or all of them changes nothing
    assert all(torch.equal(z, parts["base"]) for z in parts["alpha"][0.0]["only"])
    # the affine maps' changes add up in the latent: all - base = sum over bands of (only_k - base)
    p = parts["alpha"][0.7]
    total = parts["base"] + sum(z - parts["base"] for z in p["only"])
    assert torch.allclose(total, p["all"], atol=1e-5)
    # the 'all bands' picture is stylize.py's output on this frame as a one-frame clip, colour finish included
    for colour in (0.0, 0.5):
        ref = model.stylize(frame[None], style, alpha=0.7, colour=colour, bands=list(sigmas))
        out = ib.decode(model, p["all"], style, colour)
        assert np.abs(out.astype(int) - ref.frames[0].astype(int)).max() <= 1


def test_pixel_bands_add_up_and_name_the_scales():
    frame, _ = images(2)
    for sigmas in [(0.0, 2.0, 8.0), (1.0, 4.0)]:
        bands, rest = ib.pixel_bands(frame, sigmas)
        total = sum(bands) + (0 if rest is None else rest)
        assert np.allclose(total, frame / 255, atol=1e-5)
        assert (rest is None) == (sigmas[0] == 0)
    assert ib.band_names((0.0, 2.0, 8.0)) == ["0-2px", "2-8px", "base>8px"]


def run(tmp_path, *args):
    return subprocess.run([sys.executable, str(SCRIPT), "--ckpt", str(tmp_path / "decoder.pt"), "--out",
                           str(tmp_path / "out"), "--size", "48", "--style-size", "40", "--tile", "40", *args],
                          capture_output=True, text=True, cwd=ROOT)


@pytest.fixture
def files(tmp_path):
    """A tiny decoder checkpoint, a still image, a painting and a 6-frame video."""
    enc = build_encoder(**ENC)
    dec = CausalDecoder(enc.info.channels, **DEC)
    torch.save(dict(encoder_spec=ENC, stats=LatentStats(enc.info.channels).state_dict(), decoder=dec.state_dict(),
                    decoder_args=DEC), tmp_path / "decoder.pt")
    frame, style = images(3, 60, 80)
    cv2.imwrite(str(tmp_path / "photo.png"), frame)
    cv2.imwrite(str(tmp_path / "painting.png"), style)
    vw = cv2.VideoWriter(str(tmp_path / "clip.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 12, (80, 60))
    for t in range(6):
        vw.write(np.roll(frame, 3 * t, axis=1))
    vw.release()
    return tmp_path


def test_script_on_an_image(files):
    r = run(files, "--image", str(files / "photo.png"), "--style", str(files / "painting.png"),
            "--bands", "0", "2", "8", "--bands", "1", "4", "--alpha", "0.5", "1")
    assert r.returncode == 0, r.stderr
    out = files / "out"
    stem = "photo__painting"
    for tag in ("0-2-8", "1-4"):
        assert (out / f"{stem}__b{tag}__bands.png").exists()
        for a in ("0.50", "1.00"):
            assert (out / f"{stem}__b{tag}__a{a}__effect.png").exists()
    assert (out / f"{stem}__compare.png").exists()
    rep = json.loads((out / f"{stem}__inspect.json").read_text())
    s = rep["settings"]["0-2-8"]
    assert s["names"] == ["0-2px", "2-8px", "base>8px"] and len(s["band_w2"]) == 3
    assert len(s["alpha"]["1.00"]["only_band_change"]) == 3
    assert len(rep["settings"]["1-4"]["latent_std_frame"]) == 3  # 1-4, base, and the kept detail finer than 1 px
    assert set(rep["vs_no_split"]) == {"0-2-8", "1-4"}


def test_script_on_a_video_frame(files):
    r = run(files, "--video", str(files / "clip.avi"), "--frame", "3", "--fit-frames", "6",
            "--style", str(files / "painting.png"), "--colour", "0.5")
    assert r.returncode == 0, r.stderr
    rep = json.loads((files / "out" / "clip__f3__painting__inspect.json").read_text())
    assert rep["fit_frames"] == 6 and list(rep["settings"]) == ["0-2-8"]  # the default setting


@pytest.mark.parametrize("args, message", [
    (["--frame", "2"], "go with --video"),
    (["--bands", "2", "2"], "only once"),
])
def test_script_rejects_bad_options(files, args, message):
    r = run(files, "--image", str(files / "photo.png"), "--style", str(files / "painting.png"), *args)
    assert r.returncode == 2 and message in r.stderr


def test_script_rejects_a_frame_past_the_end(files):
    r = run(files, "--video", str(files / "clip.avi"), "--frame", "9", "--style", str(files / "painting.png"))
    assert r.returncode == 2 and "has only 6 frames" in r.stderr
