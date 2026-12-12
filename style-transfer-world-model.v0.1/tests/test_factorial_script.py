""".scripts/factorrial-bands-alpha-evaluation.sh with a stand-in for stylize.py: the grid, the folders, summary.csv,
--resume and the settings checks. The real stylize.py is covered by test_end_to_end.py."""

import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / ".scripts" / "factorrial-bands-alpha-evaluation.sh"
pytestmark = pytest.mark.skipif(shutil.which("bash") is None or shutil.which("python3") is None,
                                reason="needs bash and python3")

# Receives stylize.py's path, then its options; writes the scores file stylize.py would write.
FAKE_STYLIZE = r"""
import argparse, json, pathlib
p = argparse.ArgumentParser()
p.add_argument("stylize"); p.add_argument("--video"); p.add_argument("--style"); p.add_argument("--out")
p.add_argument("--bands", type=float, nargs="+"); p.add_argument("--alpha", type=float)
p.add_argument("--max-frames")
a = p.parse_args()
out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
stem = f"{pathlib.Path(a.video).stem}__{pathlib.Path(a.style).stem}__b" + "-".join(f"{x:g}" for x in sorted(a.bands))
(out / f"{stem}__scores.json").write_text(json.dumps({f"{a.alpha:.2f}": dict(
    flicker_rel_warp=1.0 + a.alpha, edge_corr=0.9 - a.alpha, colour_distance_closed=a.alpha, latent_w2_full=2.0,
    band_w2=[1.0] * len(a.bands), alpha=a.alpha)}))
print("fake stylize", a.max_frames)
"""


def run(tmp_path, settings, *extra):
    (tmp_path / "settings.json").write_text(json.dumps(settings))
    for name in ("clip.avi", "painting.jpg"):
        (tmp_path / name).touch()
    fake = tmp_path / "fake_stylize.py"
    fake.write_text(FAKE_STYLIZE)
    cmd = [str(SCRIPT), "--out", str(tmp_path / "out"), "--python", f"{sys.executable} {fake}",
           str(tmp_path / "settings.json"), str(tmp_path / "clip.avi"), str(tmp_path / "painting.jpg"), *extra]
    return subprocess.run(["bash", *cmd], capture_output=True, text=True)


def test_grid_folders_and_summary(tmp_path):
    r = run(tmp_path, {"bands": [[0], [8, 0, 2]], "alpha": [0.2, 0.6]}, "--", "--max-frames", "7")
    assert r.returncode == 0, r.stderr
    out = tmp_path / "out"
    names = ["bands-0__alpha-0.2", "bands-0__alpha-0.6", "bands-0-2-8__alpha-0.2", "bands-0-2-8__alpha-0.6"]
    assert sorted(p.name for p in out.iterdir() if p.is_dir()) == sorted(names)
    assert "fake stylize 7" in (out / names[2] / "stylize.log").read_text()  # options after -- reach stylize.py
    assert json.loads((out / "settings.json").read_text())["alpha"] == [0.2, 0.6]
    rows = list(csv.DictReader((out / "summary.csv").open()))
    assert [r["folder"] for r in rows] == names
    assert [r["gates"] for r in rows] == ["pass", "FAIL", "pass", "FAIL"]  # flicker 1.6 > 1.3 at alpha 0.6
    assert rows[2]["bands"] == "0 2 8" and rows[2]["band_w2"] == "1.000 1.000 1.000"

    again = run(tmp_path, {"bands": [[0], [8, 0, 2]], "alpha": [0.2, 0.6]}, "--resume")
    assert again.returncode == 0 and "0 done, 4 skipped, 0 failed" in again.stdout


@pytest.mark.parametrize("settings", [{"bands": [[0]], "alphas": [0.5]}, {"bands": [[0, 2], [2, 0]], "alpha": [0.5]},
                                      {"bands": [[]], "alpha": [0.5]}, {"bands": [[0]], "alpha": ["0.5"]}])
def test_bad_settings_stop_before_any_run(tmp_path, settings):
    r = run(tmp_path, settings)
    assert r.returncode == 2 and not (tmp_path / "out").exists()


def test_example_settings_dry_run(tmp_path):
    for name in ("clip.avi", "painting.jpg"):
        (tmp_path / name).touch()
    r = subprocess.run(["bash", str(SCRIPT), "--out", str(tmp_path / "out"), "--dry-run",
                        str(SCRIPT.with_suffix(".json")), str(tmp_path / "clip.avi"), str(tmp_path / "painting.jpg")],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert r.stdout.count("stylize.py --video") == 9 and not (tmp_path / "out").exists()
