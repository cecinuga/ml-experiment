"""Stylise a video with STWM: one style image, one knob.

  uv run scripts/stylize.py --video data/test/videos/davis-paragliding.avi --style data/test/paintings/aic-25749.jpg
  uv run scripts/stylize.py --video ... --style ... --alpha 0.8          # stronger style
  uv run scripts/stylize.py --video ... --style ... --lam 3              # alpha = lam / (1 + lam) = 0.75
  uv run scripts/stylize.py --video ... --style ... --rho 0.9            # close 90% of the style distance
  uv run scripts/stylize.py --video ... --style ... --sweep 0 0.25 0.5 0.75 1
  uv run scripts/stylize.py --video ... --style ... --bands 0 2 8        # multi-band: one map per blur band
  uv run scripts/stylize.py --video ... --style ... --log-level DEBUG    # more detail (timings, sizes, settings)
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stwm.data import read_image, read_video, write_image, write_video  # noqa: E402
from stwm.hub import hf_token  # noqa: E402
from stwm.metrics import transfer_scores  # noqa: E402
from stwm.nn import count_params  # noqa: E402
from stwm.pipeline import CACHE_MB, CHUNK, STWM, crop_to_multiple  # noqa: E402
from stwm.train import grid_image  # noqa: E402
from stwm.transfer import band_sigmas, lam_to_alpha, rho_to_alpha  # noqa: E402

log = logging.getLogger("stylize")


def setup_logging(level: str) -> None:
    """Timestamped logs from this script, the stwm package and timm at `level`; other libraries (HTTP) at WARNING."""
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")
    for name in ("stylize", "stwm", "timm"):
        logging.getLogger(name).setLevel(level)


def mib(path: Path) -> str:
    return f"{path.stat().st_size / 2**20:.1f} MiB"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    io = p.add_argument_group("input and output")
    io.add_argument("--video", required=True, metavar="PATH", help="the video to stylise (any format OpenCV reads)")
    io.add_argument("--style", required=True, metavar="PATH", help="the style image")
    io.add_argument("--ckpt", default="checkpoints/decoder.pt", metavar="PATH",
                    help="decoder checkpoint from `train.py decoder` (default: %(default)s)")
    io.add_argument("--out", default="outputs", metavar="DIR",
                    help="folder for the stylised clip, the side-by-side clip, the contact sheet and the scores "
                         "(default: %(default)s)")
    io.add_argument("--size", type=int, default=480, metavar="PX",
                    help="short side of the processed video, in pixels (default: %(default)s)")
    io.add_argument("--style-size", type=int, default=256, metavar="PX",
                    help="short side of the style image when it is encoded, in pixels (default: %(default)s)")
    io.add_argument("--max-frames", type=int, default=240, metavar="N",
                    help="stylise at most the first N frames (default: %(default)s)")

    strength = p.add_argument_group("style strength", "--alpha, --lam, --rho and --sweep set the same knob: "
                                    "give at most one")
    k = strength.add_mutually_exclusive_group()
    k.add_argument("--alpha", type=float, default=0.6, metavar="A",
                   help="position on the transport path: 0 = the input, 1 = the style's statistics "
                        "(default: %(default)s)")
    k.add_argument("--lam", type=float, metavar="L",
                   help="trade-off weight lambda of L_v + lambda L_s; alpha = lam / (1 + lam)")
    k.add_argument("--rho", type=float, metavar="R",
                   help="share of the (squared) style distance to close; alpha = 1 - sqrt(1 - rho)")
    k.add_argument("--sweep", type=float, nargs="+", metavar="A",
                   help="several alphas, one output each, all on one contact sheet")
    strength.add_argument("--colour", type=float, default=None, metavar="B",
                          help="strength of the Lab colour finish, 0 to 1 (default: the same as alpha)")

    tr = p.add_argument_group("transfer")
    tr.add_argument("--bands", type=float, nargs="+", default=None, metavar="SIGMA",
                    help="multi-band transfer. Each SIGMA is a blur in pixels and makes one band: the detail "
                         "between that blur and the next one (the last band holds everything coarser). Each band "
                         "gets its own transport map, and the moved bands are summed before the decoder. Start "
                         "with 0 to stylise the finest detail too; without 0, the detail finer than the first "
                         "SIGMA is kept from the input. Every SIGMA costs one more encoder pass per frame. "
                         "Example: --bands 0 2 8 (default: no split, one map for the whole latent, the same as "
                         "--bands 0)")
    tr.add_argument("--eps", type=float, default=1e-3, metavar="E",
                    help="added to the diagonal of every covariance before the map is fitted, so that "
                         "near-zero directions are not amplified (default: %(default)s)")

    perf = p.add_argument_group("speed and memory")
    perf.add_argument("--device", default="cpu", help="torch device: cpu, cuda, mps (default: %(default)s)")
    perf.add_argument("--chunk", type=int, default=CHUNK, metavar="N",
                      help="frames per encoder batch; more = more memory, rarely faster on a CPU "
                           "(default: %(default)s)")
    perf.add_argument("--cache-mb", type=float, default=CACHE_MB, metavar="MB",
                      help="keep the latents (float16) and encode once when they need at most this many MB; "
                           "0 = always encode twice (default: %(default)g)")

    lg = p.add_argument_group("logging")
    lg.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                    help="DEBUG adds the settings, per-step timings, file sizes and per-band numbers "
                         "(default: %(default)s)")
    a = p.parse_args()
    try:
        sigmas = band_sigmas(a.bands)
    except ValueError as e:
        p.error(str(e))
    setup_logging(a.log_level)
    t_start = time.perf_counter()

    alphas = a.sweep or [lam_to_alpha(a.lam) if a.lam is not None else rho_to_alpha(a.rho) if a.rho is not None else a.alpha]
    knob = "sweep" if a.sweep else "lam" if a.lam is not None else "rho" if a.rho is not None else "alpha"
    log.info("video %s | style %s | alpha %s (from --%s) | colour %s | bands %s | device %s", a.video, a.style,
             ", ".join(f"{x:.2f}" for x in alphas), knob, "= alpha" if a.colour is None else f"{a.colour:.2f}",
             "one (no split)" if a.bands is None else "blur sigmas " + " ".join(f"{x:g}" for x in sigmas), a.device)
    log.debug("settings: %s", vars(a))
    log.debug("HF_TOKEN %s", "set" if hf_token() else "not set (only needed if the encoder weights must be downloaded)")

    t = time.perf_counter()
    log.info("loading model from %s", a.ckpt)
    model = STWM.from_checkpoint(a.ckpt, a.device)
    info = model.E.info
    log.info("model ready in %.1f s: encoder %s, %d channels at 1/%d; decoder %.2fM parameters",
             time.perf_counter() - t, info.source, info.channels, info.stride, count_params(model.D) / 1e6)
    log.debug("encoder: %s", info.description)

    t = time.perf_counter()
    frames, fps = read_video(a.video, short=a.size, max_frames=a.max_frames)
    if not frames:
        log.error("no frames read from %s", a.video)
        sys.exit(1)
    src = crop_to_multiple(np.stack(frames), model.stride)
    h0, w0 = frames[0].shape[:2]
    log.info("video: %d frames at %.2f fps, %dx%d -> %dx%d (cropped to a multiple of %d)%s [%.1f s]",
             len(src), fps, w0, h0, src.shape[2], src.shape[1], model.stride,
             f", capped by --max-frames {a.max_frames}" if len(frames) >= a.max_frames else "", time.perf_counter() - t)
    style = read_image(a.style, short=a.style_size)
    log.info("style: %dx%d (short side %d)", style.shape[1], style.shape[0], a.style_size)

    out_dir = Path(a.out)
    stem = f"{Path(a.video).stem}__{Path(a.style).stem}"
    if a.bands is not None:  # a different setting gets its own files, e.g. ...__b0-2-8__a0.60.avi
        stem += "__b" + "-".join(f"{x:g}" for x in sigmas)
    report = {}
    every = max(1, len(src) // 4)
    sheet_rows = [list(src[::every][:4])]
    for i, alpha in enumerate(alphas, 1):
        log.info("[%d/%d] stylising at alpha %.2f", i, len(alphas), alpha)
        t = time.perf_counter()
        res = model.stylize(src, style, alpha=alpha, colour=a.colour, eps=a.eps, bands=a.bands, chunk=a.chunk,
                            cache_mb=a.cache_mb)
        dt = time.perf_counter() - t
        log.info("[%d/%d] stylised %d frames in %.1f s (%.2f frames/s); colour finish %.2f, latent W2 at alpha 1: %.3f",
                 i, len(alphas), len(res.frames), dt, len(res.frames) / dt, res.colour, res.w2_latent)
        log.debug("[%d/%d] content points in the latent Gaussian: %s", i, len(alphas), res.info.get("content_points"))
        log.debug("[%d/%d] latents %s (%.0f MB in float16, --cache-mb %g)", i, len(alphas),
                  "kept from the first pass: encoded once" if res.info["latents_cached"] else "encoded twice",
                  res.info["latent_cache_mb"], a.cache_mb)
        if a.bands is not None:
            for sig, w2, vc, vs in zip(sigmas, res.info["band_w2"], res.info["band_variance_content"],
                                       res.info["band_variance_style"]):
                log.debug("[%d/%d] band from blur %g px: latent W2 %.3f, mean variance clip %.4f, style %.4f",
                          i, len(alphas), sig, w2, vc, vs)

        tag = f"{stem}__a{alpha:.2f}"
        t = time.perf_counter()
        clip, side = out_dir / f"{tag}.avi", out_dir / f"{tag}__side_by_side.avi"
        write_video(clip, list(res.frames), fps)
        write_video(side, [np.concatenate([s, o], 1) for s, o in zip(src, res.frames)], fps)
        log.debug("[%d/%d] wrote %s (%s) and %s (%s) in %.1f s", i, len(alphas), clip, mib(clip), side, mib(side),
                  time.perf_counter() - t)

        t = time.perf_counter()
        flicker, edges, closed = transfer_scores(res.frames, src, style)
        log.debug("[%d/%d] scores computed in %.1f s", i, len(alphas), time.perf_counter() - t)
        report[f"{alpha:.2f}"] = sc = dict(flicker_rel_warp=flicker, colour_distance_closed=closed, edge_corr=edges,
                                           alpha=alpha, colour=res.colour, latent_w2_full=res.w2_latent,
                                           bands=res.info["bands"], band_w2=res.info["band_w2"])
        sheet_rows.append([f.copy() for f in res.frames[::every][:4]])  # copies: the clip itself can be freed
        log.info("alpha %.2f: flicker %.3f (gate <= 1.3), colour distance closed %.2f, edges kept %.2f  ->  %s",
                 alpha, flicker, closed, edges, clip)
        if flicker > 1.3:
            log.warning("alpha %.2f: flicker %.3f is above the 1.3 gate", alpha, flicker)

    h = sheet_rows[0][0].shape[0]
    thumb = np.zeros_like(sheet_rows[0][0])
    import cv2

    st = cv2.resize(style, (int(style.shape[1] * h / style.shape[0]), h))[:, : thumb.shape[1]]
    thumb[:, : st.shape[1]] = st
    sheet, scores = out_dir / f"{stem}__sheet.png", out_dir / f"{stem}__scores.json"
    write_image(sheet, grid_image([[thumb] + r for r in sheet_rows]))
    scores.write_text(json.dumps(report, indent=2))
    log.info("contact sheet: %s  (rows: input, then each alpha; left: the style)", sheet)
    log.info("scores: %s", scores)
    log.info("done in %.1f s", time.perf_counter() - t_start)


if __name__ == "__main__":
    main()
