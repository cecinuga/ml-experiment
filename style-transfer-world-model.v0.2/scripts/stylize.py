"""Stylise a video with STWM v0.2: one style image, one knob, the style moved entity by entity.

  uv run scripts/stylize.py --video ../datasets/davis/test/videos/davis-paragliding.avi --style ../datasets/davis/test/paintings/aic-25749.jpg
  uv run scripts/stylize.py --video ... --style ... --entities 12 --style-entities 6   # finer clip entities
  uv run scripts/stylize.py --video ... --style ... --entities 1 --style-entities 1    # v0.1's single map
  uv run scripts/stylize.py --video ... --style ... --max-gain 1.5                      # cap the noise gain
  uv run scripts/stylize.py --video ... --style ... --colour-mode entity               # per-entity colour finish
  uv run scripts/stylize.py --video ... --style ... --affinity checkpoints/affinity.pt # predictor-made boundaries
  uv run scripts/stylize.py --video ... --style ... --sweep 0.3 0.6 0.9
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stwm.config import EntityCfg  # noqa: E402  (importing stwm also finds ../utils when it is not installed)
from stwm.draw import overlay  # noqa: E402
from stwm.options import add_entity_args, entity_options, describe  # noqa: E402
from stwm.pipeline import CACHE_MB, CHUNK, STWM  # noqa: E402
from stwm_utils.data import crop_to_multiple, read_image, read_video, write_image, write_video  # noqa: E402
from stwm_utils.hub import hf_token  # noqa: E402
from stwm_utils.metrics import transfer_scores  # noqa: E402
from stwm_utils.nn import count_params  # noqa: E402
from stwm_utils.scripting import add_strength_args, alphas_from_args, grid_image, mib, setup_logging, style_thumb  # noqa: E402

log = logging.getLogger("stylize")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    io = p.add_argument_group("input and output")
    io.add_argument("--video", required=True, metavar="PATH", help="the video to stylise (any format OpenCV reads)")
    io.add_argument("--style", required=True, metavar="PATH", help="the style image")
    io.add_argument("--ckpt", default="checkpoints/decoder.pt", metavar="PATH",
                    help="decoder checkpoint from `train.py decoder`; a v0.1 checkpoint works as it is "
                         "(default: %(default)s)")
    io.add_argument("--out", default="outputs", metavar="DIR",
                    help="folder for the stylised clip, the side-by-side clip, the contact sheet and the scores "
                         "(default: %(default)s)")
    io.add_argument("--size", type=int, default=480, metavar="PX",
                    help="short side of the processed video, in pixels (default: %(default)s)")
    io.add_argument("--style-size", type=int, default=512, metavar="PX",
                    help="short side of the style image when it is encoded, in pixels; 512 gives each painting "
                         "entity enough latent cells for its statistics (default: %(default)s)")
    io.add_argument("--max-frames", type=int, default=240, metavar="N",
                    help="stylise at most the first N frames (default: %(default)s)")

    add_strength_args(p)
    tr = add_entity_args(p)
    tr.add_argument("--eps", type=float, default=1e-3, metavar="E",
                    help="added to the diagonal of every covariance before a map is fitted, so that near-zero "
                         "directions are not amplified (default: %(default)s)")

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
                    help="DEBUG adds the settings, timings per step, file sizes and the entity matching "
                         "(default: %(default)s)")
    a = p.parse_args()
    opts = entity_options(a, p)
    setup_logging(a.log_level)
    t_start = time.perf_counter()

    alphas, knob = alphas_from_args(a)
    log.info("video %s | style %s | alpha %s (from --%s) | colour %s | device %s", a.video, a.style,
             ", ".join(f"{x:.2f}" for x in alphas), knob, "= alpha" if a.colour is None else f"{a.colour:.2f}",
             a.device)
    log.debug("settings: %s", vars(a))
    log.debug("HF_TOKEN %s", "set" if hf_token() else "not set (only needed if the encoder weights must be downloaded)")

    t = time.perf_counter()
    log.info("loading model from %s", a.ckpt)
    model = STWM.from_checkpoint(a.ckpt, a.device, EntityCfg())
    settings = model.settings(**opts)
    info = model.E.info
    log.info("model ready in %.1f s: encoder %s, %d channels at 1/%d; decoder %.2fM parameters",
             time.perf_counter() - t, info.source, info.channels, info.stride, count_params(model.D) / 1e6)
    log.info("entities: %s", describe(settings))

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
    stem = f"{Path(a.video).stem}__{Path(a.style).stem}__k{settings.entities}-{settings.style_entities}"
    report = {}
    every = max(1, len(src) // 4)
    rows, overlay_row, style_overlay = [list(src[::every][:4])], None, None
    for i, alpha in enumerate(alphas, 1):
        log.info("[%d/%d] stylising at alpha %.2f", i, len(alphas), alpha)
        t = time.perf_counter()
        res = model.stylize(src, style, alpha=alpha, colour=a.colour, eps=a.eps, chunk=a.chunk, cache_mb=a.cache_mb,
                            **opts)
        dt = time.perf_counter() - t
        ri = res.info
        log.info("[%d/%d] stylised %d frames in %.1f s (%.2f frames/s): %d clip entities, %d painting entities, "
                 "%.0f%% of cells keep their entity frame to frame, noise gain up to %.2f", i, len(alphas),
                 len(res.frames), dt, len(res.frames) / dt, ri["entities"], ri["style_entities"],
                 100 * ri["stability"], max(ri["noise_gain"]))
        log.debug("[%d/%d] seconds per step: %s", i, len(alphas), ri["seconds"])
        log.debug("[%d/%d] clip entity sizes %s; painting entity sizes %s", i, len(alphas), ri["entity_cells"],
                  ri["style_entity_cells"])
        log.debug("[%d/%d] coupling (rows: clip entities, columns: painting entities):\n%s", i, len(alphas),
                  np.array2string(np.array(ri["coupling"]), precision=3, suppress_small=True))
        log.debug("[%d/%d] latents %s (%.0f MB in float16, --cache-mb %g)", i, len(alphas),
                  "kept from the first pass: encoded once" if ri["latents_cached"] else "encoded twice",
                  ri["latent_cache_mb"], a.cache_mb)

        tag = f"{stem}__a{alpha:.2f}"
        t = time.perf_counter()
        clip, side = out_dir / f"{tag}.avi", out_dir / f"{tag}__side_by_side.avi"
        write_video(clip, list(res.frames), fps)
        write_video(side, [np.concatenate([s, o], 1) for s, o in zip(src, res.frames)], fps)
        log.debug("[%d/%d] wrote %s (%s) and %s (%s) in %.1f s", i, len(alphas), clip, mib(clip), side, mib(side),
                  time.perf_counter() - t)

        flicker, edges, closed = transfer_scores(res.frames, src, style)
        report[f"{alpha:.2f}"] = dict(flicker_rel_warp=flicker, colour_distance_closed=closed, edge_corr=edges,
                                      alpha=alpha, colour=res.colour, latent_w2_full=res.w2_latent,
                                      entities=ri["entities"], style_entities=ri["style_entities"],
                                      entity_stability=ri["stability"], noise_gain=ri["noise_gain"],
                                      coupling=ri["coupling"], seconds=ri["seconds"], settings=ri["settings"])
        if overlay_row is None:  # entities do not depend on alpha: draw them once
            overlay_row = [overlay(f, l, model.stride) for f, l in zip(src[::every][:4], res.labels[::every][:4])]
            st = crop_to_multiple(style[None], model.stride)[0]
            style_overlay = overlay(st, res.style_labels, model.stride)
        rows.append([f.copy() for f in res.frames[::every][:4]])  # copies: the clip itself can be freed
        log.info("alpha %.2f: flicker %.3f (gate <= 1.3), colour distance closed %.2f, edges kept %.2f  ->  %s",
                 alpha, flicker, closed, edges, clip)
        if flicker > 1.3:
            log.warning("alpha %.2f: flicker %.3f is above the 1.3 gate", alpha, flicker)

    thumb = style_thumb(style, rows[0][0])
    sheet_rows = [[thumb] + rows[0], [style_thumb(style_overlay, rows[0][0])] + overlay_row] + \
        [[thumb] + r for r in rows[1:]]
    sheet, scores = out_dir / f"{stem}__sheet.png", out_dir / f"{stem}__scores.json"
    write_image(sheet, grid_image(sheet_rows))
    scores.write_text(json.dumps(report, indent=2))
    log.info("contact sheet: %s  (rows: input, entities, then each alpha; left: the style, then its entities)", sheet)
    log.info("scores: %s", scores)
    log.info("done in %.1f s", time.perf_counter() - t_start)


if __name__ == "__main__":
    main()
