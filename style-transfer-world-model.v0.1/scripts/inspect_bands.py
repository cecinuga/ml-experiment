"""See what --bands does on one image: the bands themselves, what each band's map changes, and settings side by side.

  uv run scripts/inspect_bands.py --video ../datasets/davis/test/videos/davis-paragliding.avi --style ../datasets/davis/test/paintings/aic-25749.jpg
  uv run scripts/inspect_bands.py --image photo.jpg --style painting.jpg --bands 0 2 8
  uv run scripts/inspect_bands.py --video ... --style ... --bands 0 2 8 --bands 0 4 16 --alpha 0.3 0.6 0.9
  uv run scripts/inspect_bands.py --video ... --style ... --frame 60 --fit-frames 240   # maps fitted like stylize.py
  uv run scripts/inspect_bands.py --video ... --style ... --colour 0.6                  # with the Lab colour finish
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stwm.bands import band_sigmas, gaussian_blur  # noqa: E402  (importing stwm also finds ../utils when it is not installed)
from stwm.pipeline import CHUNK, STWM  # noqa: E402
from stwm_utils.colour import mkl_colour_uint8  # noqa: E402
from stwm_utils.data import crop_to_multiple, read_image, read_video, to_tensor, to_uint8, write_image  # noqa: E402
from stwm_utils.scripting import setup_logging  # noqa: E402
from stwm_utils.transfer import StreamingGaussian, ot_from_stats  # noqa: E402

log = logging.getLogger("inspect_bands")

GUTTER = 235     # grey between panels, as in the contact sheets
CAPTION = 20     # height of the caption strip above each panel, px
NO_SPLIT = (0.0,)


# ---------------------------------------------------------------------------------------------- computing


def band_names(sigmas: tuple[float, ...]) -> list[str]:
    """Short names, fine to coarse: (0, 2, 8) -> ['0-2px', '2-8px', 'base>8px']; the kept detail is 'kept<S px'."""
    return [f"{a:g}-{b:g}px" for a, b in zip(sigmas, sigmas[1:])] + [f"base>{sigmas[-1]:g}px"]


def pixel_bands(img: np.ndarray, sigmas: tuple[float, ...]) -> tuple[list[np.ndarray], np.ndarray | None]:
    """The split STWM.split makes in latent space, made on the pixels instead: RGB uint8 (H, W, 3) -> float images
    (H, W, 3) in [0, 1] units, fine to coarse. Band k is blur(sigma_k) - blur(sigma_k+1), the last is blur(sigma_K)
    itself; the second value is the detail finer than sigma_1 (None when sigma_1 is 0)."""
    x = to_tensor(img[None])
    levels = [gaussian_blur(x, s) for s in sigmas]
    bands = [a - b for a, b in zip(levels, levels[1:])] + [levels[-1]]
    hwc = lambda t: t[0].movedim(0, -1).numpy()  # noqa: E731
    return [hwc(b) for b in bands], None if sigmas[0] == 0 else hwc(x - levels[0])


def latent_std_map(z: torch.Tensor) -> np.ndarray:
    """A latent band (1, C, h, w) -> (h, w): per cell, the RMS over channels of its distance from the image's mean.
    What the band's covariance is made of, and so what its map acts on, cell by cell."""
    d = z[0] - z[0].mean((1, 2), keepdim=True)
    return d.square().mean(0).sqrt().numpy()


def fit_stats(bands: list[torch.Tensor], channels: int) -> list[StreamingGaussian]:
    """One running Gaussian per latent band, fed with these bands (all positions are samples)."""
    accs = [StreamingGaussian(channels) for _ in bands]
    for acc, b in zip(accs, bands):
        acc.add(b)
    return accs


@torch.no_grad()
def band_parts(model: STWM, frame: np.ndarray, style: np.ndarray, sigmas: tuple[float, ...], alphas: list[float],
               eps: float = 1e-3, fit: np.ndarray | None = None, chunk: int = CHUNK) -> dict:
    """The latents the figures decode, for one --bands setting.

    frame: (H, W, 3) uint8, cropped to the encoder's stride; style: (h, w, 3) uint8; fit: (T, H, W, 3) uint8 frames
    to fit the clip's maps on, like stylize.py's first pass (None: the frame alone, which is exactly what stylize.py
    does with a one-frame clip). Per alpha: 'base' (alpha 0, the plain latent), 'only' (one latent per band, with that
    band moved and the others kept) and 'all' (every band moved: stylize.py's latent). Since each map is affine and
    the bands are summed, 'all' - 'base' is the sum of the 'only' - 'base' changes: the bands' effects add up in the
    latent, before the decoder.
    """
    c = model.E.info.channels
    style_c = crop_to_multiple(style[None], model.stride)
    bands, rest = model.split(to_tensor(frame[None]), sigmas, chunk)
    s_bands, s_rest = model.split(to_tensor(style_c), sigmas, chunk)
    content = fit_stats(bands, c) if fit is None else model.gaussians(fit, sigmas, chunk)
    maps = [ot_from_stats(*a.result(), *b.result(), eps) for a, b in zip(content, fit_stats(s_bands, c))]
    base = model.move(bands, rest, maps, 0.0)
    per_alpha = {}
    for a in alphas:
        only = [base + (ot.apply(b, a) - b) for ot, b in zip(maps, bands)]
        per_alpha[a] = {"only": only, "all": model.move(bands, rest, maps, a)}
    return {"bands": bands, "rest": rest, "style_bands": s_bands, "style_rest": s_rest, "maps": maps,
            "base": base, "alpha": per_alpha}


@torch.no_grad()
def decode(model: STWM, z: torch.Tensor, style: np.ndarray, colour: float = 0.0) -> np.ndarray:
    """A latent (1, C, h, w) -> RGB uint8 (H, W, 3), decoded as a still image (the first frame of a clip), then the
    Lab colour finish at strength `colour` (0: none)."""
    img = to_uint8(model.D.step(z.to(model.device), None)[0].cpu())
    return mkl_colour_uint8(img, style, beta=colour)[0] if colour > 0 else img[0]


def mean_abs(a: np.ndarray, b: np.ndarray) -> float:
    """Mean absolute difference of two uint8 images, in grey levels (0-255)."""
    return float(np.abs(a.astype(np.float32) - b.astype(np.float32)).mean())


# ---------------------------------------------------------------------------------------------- drawing


def letterbox(img: np.ndarray, h: int, w: int) -> np.ndarray:
    """Fit an RGB uint8 image into h x w, keeping its aspect, on the gutter grey. Shrinks with an area filter and
    enlarges with nearest neighbour, so a latent map shows its 1/8-resolution cells as blocks."""
    s = min(h / img.shape[0], w / img.shape[1])
    nh, nw = max(1, round(img.shape[0] * s)), max(1, round(img.shape[1] * s))
    small = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_NEAREST)
    out = np.full((h, w, 3), GUTTER, np.uint8)
    y, x = (h - nh) // 2, (w - nw) // 2
    out[y:y + nh, x:x + nw] = small
    return out


def panel(img: np.ndarray | None, text: str, h: int, w: int) -> np.ndarray:
    """A grid cell: the image letterboxed into h x w under a caption strip (empty grey when img is None)."""
    body = np.full((h, w, 3), GUTTER, np.uint8) if img is None else letterbox(img, h, w)
    strip = np.full((CAPTION, w, 3), 255, np.uint8)
    scale = 0.42
    while scale > 0.25 and cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0] > w - 6:
        scale -= 0.02  # shrink a long caption until it fits
    cv2.putText(strip, text, (3, CAPTION - 6), cv2.FONT_HERSHEY_SIMPLEX, scale, (20, 20, 20), 1, cv2.LINE_AA)
    return np.concatenate([strip, body])


def grid(rows: list[list[np.ndarray]], pad: int = 4) -> np.ndarray:
    """Equally sized panels in rows (short rows are padded with gutter) -> one image."""
    h, w = rows[0][0].shape[:2]
    ncol = max(len(r) for r in rows)
    out = np.full((len(rows) * (h + pad) + pad, ncol * (w + pad) + pad, 3), GUTTER, np.uint8)
    for i, r in enumerate(rows):
        for j, im in enumerate(r):
            out[pad + i * (h + pad):pad + i * (h + pad) + h, pad + j * (w + pad):pad + j * (w + pad) + w] = im
    return out


def signed(d: np.ndarray, scale: float) -> np.ndarray:
    """A float difference image around 0 -> uint8 with mid grey = 0, +-scale = white/black (per colour channel)."""
    return ((0.5 + 0.5 * np.clip(d / max(scale, 1e-9), -1, 1)) * 255 + 0.5).astype(np.uint8)


def heat(m: np.ndarray, scale: float) -> np.ndarray:
    """A map of non-negative values (h, w) -> RGB uint8 heat map, 0 = black, `scale` and above = yellow-white."""
    g = (np.clip(m / max(scale, 1e-9), 0, 1) * 255 + 0.5).astype(np.uint8)
    return cv2.cvtColor(cv2.applyColorMap(g, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)


def abs_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """|a - b| of two uint8 images, averaged over RGB: (H, W) float32 in grey levels."""
    return np.abs(a.astype(np.float32) - b.astype(np.float32)).mean(-1)


def diff_scale(maps: list[np.ndarray]) -> float:
    """One heat scale for a whole figure: the 99th percentile of every difference map together (at least 1 level)."""
    return max(1.0, float(np.percentile(np.concatenate([m.ravel() for m in maps]), 99))) if maps else 1.0


def bands_figure(frame: np.ndarray, style: np.ndarray, parts: dict, sigmas: tuple[float, ...], h: int,
                 w: int) -> tuple[np.ndarray, dict]:
    """The split itself. Columns: the image, then the bands fine to coarse (the kept detail first, if any).
    Rows: frame and painting in pixels (difference of blurs; grey = 0, the base is the blurred image itself), then
    frame and painting in the latent (per-cell spread of the band, one heat scale per column so that frame and painting
    compare). Returns the figure and the per-band numbers."""
    names = band_names(sigmas)
    fb, fr = pixel_bands(frame, sigmas)
    sb, sr = pixel_bands(style, sigmas)
    lat_f, lat_s = list(parts["bands"]), list(parts["style_bands"])
    if fr is not None:  # the detail finer than the first sigma, kept from the input: shown first, as the finest
        names = [f"kept<{sigmas[0]:g}px"] + names
        fb, sb = [fr] + fb, [sr] + sb
        lat_f, lat_s = [parts["rest"]] + lat_f, [parts["style_rest"]] + lat_s
    whole_s = sum(parts["style_bands"]) + (0 if parts["style_rest"] is None else parts["style_rest"])
    mf, ms = latent_std_map(parts["base"]), latent_std_map(whole_s)
    lscale = max(np.percentile(mf, 99), np.percentile(ms, 99))
    rows = [[panel(frame, "frame", h, w)], [panel(style, "painting", h, w)],
            [panel(heat(mf, lscale), f"latent frame, whole  {np.sqrt((mf ** 2).mean()):.2f}", h, w)],
            [panel(heat(ms, lscale), f"latent painting, whole  {np.sqrt((ms ** 2).mean()):.2f}", h, w)]]
    numbers = {"names": names, "pixel_std_frame": [], "pixel_std_painting": [], "latent_std_frame": [],
               "latent_std_painting": []}
    for k, name in enumerate(names):
        is_base = k == len(names) - 1
        pf, ps = fb[k], sb[k]
        sf, ss = float(pf.std() * 255), float(ps.std() * 255)
        if is_base:  # the coarse base is an image, not a difference
            vf, vs = (np.clip(pf, 0, 1) * 255 + 0.5).astype(np.uint8), (np.clip(ps, 0, 1) * 255 + 0.5).astype(np.uint8)
        else:
            scale = max(np.percentile(np.abs(pf), 99.5), np.percentile(np.abs(ps), 99.5))
            vf, vs = signed(pf, scale), signed(ps, scale)
        mf, ms = latent_std_map(lat_f[k]), latent_std_map(lat_s[k])
        lscale = max(np.percentile(mf, 99), np.percentile(ms, 99))
        lf, ls = float(np.sqrt((mf ** 2).mean())), float(np.sqrt((ms ** 2).mean()))
        rows[0].append(panel(vf, f"frame {name}  std {sf:.1f}", h, w))
        rows[1].append(panel(vs, f"painting {name}  std {ss:.1f}", h, w))
        rows[2].append(panel(heat(mf, lscale), f"latent frame {name}  {lf:.2f}", h, w))
        rows[3].append(panel(heat(ms, lscale), f"latent painting {name}  {ls:.2f}", h, w))
        numbers["pixel_std_frame"].append(round(sf, 3))
        numbers["pixel_std_painting"].append(round(ss, 3))
        numbers["latent_std_frame"].append(round(lf, 4))
        numbers["latent_std_painting"].append(round(ls, 4))
    return grid(rows), numbers


def effect_figure(frame: np.ndarray, style: np.ndarray, base: np.ndarray, only: list[np.ndarray], full: np.ndarray,
                  sigmas: tuple[float, ...], alpha: float, h: int, w: int) -> tuple[np.ndarray, dict]:
    """What each band's map changes, at one alpha. Columns: input, alpha 0 (the decoder's own rendering, the
    reference), one per band with only that band moved, every band moved. Second row: |output - reference| on one heat
    scale for the whole figure (the painting under the input)."""
    names = band_names(sigmas)
    diffs = [abs_diff(o, base) for o in only] + [abs_diff(full, base)]
    scale = diff_scale(diffs)
    top = [panel(frame, "input", h, w), panel(base, "alpha 0 (reference)", h, w)]
    bottom = [panel(style, "painting", h, w), panel(None, f"|change| scale 0-{scale:.0f}", h, w)]
    for name, img, d in zip(names, only, diffs):
        top.append(panel(img, f"a{alpha:g}: only {name} moved", h, w))
        bottom.append(panel(heat(d, scale), f"|change| mean {d.mean():.1f}", h, w))
    top.append(panel(full, f"a{alpha:g}: all bands moved", h, w))
    bottom.append(panel(heat(diffs[-1], scale), f"|change| mean {diffs[-1].mean():.1f}", h, w))
    return grid([top, bottom]), {"only_band_change": [round(float(d.mean()), 3) for d in diffs[:-1]],
                                 "all_bands_change": round(float(diffs[-1].mean()), 3)}


def compare_figure(frame: np.ndarray, style: np.ndarray, outs: dict, settings: list[tuple[float, ...]],
                   alphas: list[float], h: int, w: int) -> tuple[np.ndarray, dict]:
    """Settings side by side. Per alpha: a row of outputs (no split, then each setting) and a row of
    |output - no split| on one heat scale for the whole figure."""
    diffs = {(s, a): abs_diff(outs[s, a], outs[NO_SPLIT, a]) for s in settings for a in alphas}
    scale = diff_scale(list(diffs.values()))
    rows, numbers = [], {}
    for i, a in enumerate(alphas):
        top = [panel(frame if i == 0 else None, "input" if i == 0 else "", h, w),
               panel(outs[NO_SPLIT, a], f"a{a:g}: no split", h, w)]
        bottom = [panel(style if i == 0 else None, "painting" if i == 0 else "", h, w),
                  panel(None, f"|vs no split| scale 0-{scale:.0f}", h, w)]
        for s in settings:
            d = diffs[s, a]
            tag = "-".join(f"{x:g}" for x in s)
            top.append(panel(outs[s, a], f"a{a:g}: bands {tag}", h, w))
            bottom.append(panel(heat(d, scale), f"|vs no split| mean {d.mean():.1f}", h, w))
            numbers.setdefault(tag, {})[f"{a:.2f}"] = round(float(d.mean()), 3)
        rows += [top, bottom]
    return grid(rows), numbers


# ---------------------------------------------------------------------------------------------- script


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    io = p.add_argument_group("input and output")
    src = io.add_mutually_exclusive_group(required=True)
    src.add_argument("--video", metavar="PATH", help="take one frame of this video (see --frame)")
    src.add_argument("--image", metavar="PATH", help="use this still image as the frame (a one-frame clip)")
    io.add_argument("--style", required=True, metavar="PATH", help="the style image")
    io.add_argument("--frame", type=int, default=0, metavar="N",
                    help="with --video: the frame to show, counted from 0 (default: %(default)s)")
    io.add_argument("--fit-frames", type=int, default=None, metavar="N",
                    help="with --video: fit the clip's maps on its first N frames, as stylize.py does with "
                         "--max-frames N; slower, one encoder pass per frame and SIGMA (default: the shown frame "
                         "alone, as stylize.py does with a one-frame clip)")
    io.add_argument("--ckpt", default="checkpoints/decoder.pt", metavar="PATH",
                    help="decoder checkpoint from `train.py decoder` (default: %(default)s)")
    io.add_argument("--out", default="outputs/bands", metavar="DIR",
                    help="folder for the figures and the numbers (default: %(default)s)")
    io.add_argument("--size", type=int, default=480, metavar="PX",
                    help="short side of the frame, in pixels: keep stylize.py's so that a SIGMA means the same "
                         "detail (default: %(default)s)")
    io.add_argument("--style-size", type=int, default=256, metavar="PX",
                    help="short side of the style image when it is encoded, as in stylize.py (default: %(default)s)")
    io.add_argument("--tile", type=int, default=240, metavar="PX",
                    help="height of each panel in the figures, in pixels (default: %(default)s)")

    tr = p.add_argument_group("transfer")
    tr.add_argument("--bands", type=float, nargs="+", action="append", default=None, metavar="SIGMA",
                    help="one --bands setting of stylize.py (blur sigmas in pixels); repeat the option to compare "
                         "several, e.g. --bands 0 2 8 --bands 0 4 16. The no-split transfer is always added as the "
                         "reference (default: 0 2 8)")
    tr.add_argument("--alpha", type=float, nargs="+", default=[0.6], metavar="A",
                    help="one or more style strengths, as stylize.py --alpha (default: 0.6)")
    tr.add_argument("--colour", type=float, default=0.0, metavar="B",
                    help="strength of the Lab colour finish, 0 to 1, applied to every output, the alpha-0 reference "
                         "too. Off by default so that the pictures show only what the latent maps change "
                         "(default: %(default)s)")
    tr.add_argument("--eps", type=float, default=1e-3, metavar="E",
                    help="covariance regulariser, as stylize.py --eps (default: %(default)s)")

    perf = p.add_argument_group("speed and logging")
    perf.add_argument("--device", default="cpu", help="torch device: cpu, cuda, mps (default: %(default)s)")
    perf.add_argument("--chunk", type=int, default=CHUNK, metavar="N",
                      help="frames per encoder batch, with --fit-frames (default: %(default)s)")
    perf.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                      help="DEBUG adds the settings and per-step timings (default: %(default)s)")
    a = p.parse_args()

    try:
        settings = list(dict.fromkeys(band_sigmas(b) for b in (a.bands or [[0, 2, 8]])))
    except ValueError as e:
        p.error(str(e))
    if a.image and (a.frame or a.fit_frames):
        p.error("--frame and --fit-frames go with --video")
    if a.fit_frames is not None and a.fit_frames < 1:
        p.error("--fit-frames must be at least 1")
    setup_logging(a.log_level, ("inspect_bands", "stwm", "stwm_utils", "timm"))
    log.debug("settings: %s", vars(a))
    t_start = time.perf_counter()

    model = STWM.from_checkpoint(a.ckpt, a.device)
    log.info("model ready: encoder %s, %d channels at 1/%d", model.E.info.source, model.E.info.channels, model.stride)

    fit = None
    if a.video:
        frames, _ = read_video(a.video, short=a.size, max_frames=max(a.frame + 1, a.fit_frames or 0))
        if len(frames) <= a.frame:
            p.error(f"--frame {a.frame}: {a.video} has only {len(frames)} frames")
        frame = crop_to_multiple(frames[a.frame], model.stride)
        if a.fit_frames:
            fit = crop_to_multiple(np.stack(frames[:a.fit_frames]), model.stride)
        stem = f"{Path(a.video).stem}__f{a.frame}__{Path(a.style).stem}"
    else:
        frame = crop_to_multiple(read_image(a.image, short=a.size), model.stride)
        stem = f"{Path(a.image).stem}__{Path(a.style).stem}"
    style = read_image(a.style, short=a.style_size)
    h = a.tile
    w = max(1, round(h * frame.shape[1] / frame.shape[0]))
    log.info("frame %dx%d, style %dx%d, maps fitted on %s; settings %s; alpha %s", frame.shape[1], frame.shape[0],
             style.shape[1], style.shape[0], "the frame alone" if fit is None else f"{len(fit)} frames",
             ", ".join("-".join(f"{x:g}" for x in s) for s in settings), ", ".join(f"{x:g}" for x in a.alpha))

    out_dir = Path(a.out)
    report = {"frame": stem, "alpha": a.alpha, "colour": a.colour, "fit_frames": 1 if fit is None else len(fit),
              "settings": {}}
    outs = {}
    for s in [NO_SPLIT] + [s for s in settings if s != NO_SPLIT]:
        t = time.perf_counter()
        tag = "-".join(f"{x:g}" for x in s)
        parts = band_parts(model, frame, style, s, a.alpha, a.eps, fit, a.chunk)
        shown = s in settings  # the no-split reference alone only needs its outputs, for the comparison
        base = decode(model, parts["base"], style, a.colour) if shown else None
        entry = {"bands": list(s), "names": band_names(s), "band_w2": [round(ot.w2, 4) for ot in parts["maps"]],
                 "alpha": {}}
        for al in a.alpha:
            outs[s, al] = full = decode(model, parts["alpha"][al]["all"], style, a.colour)
            if shown:
                only = [decode(model, z, style, a.colour) for z in parts["alpha"][al]["only"]]
                fig, nums = effect_figure(frame, style, base, only, full, s, al, h, w)
                write_image(out_dir / f"{stem}__b{tag}__a{al:.2f}__effect.png", fig)
                entry["alpha"][f"{al:.2f}"] = nums
        if shown:
            fig, nums = bands_figure(frame, style, parts, s, h, w)
            write_image(out_dir / f"{stem}__b{tag}__bands.png", fig)
            entry.update({k: v for k, v in nums.items() if k != "names"})
            report["settings"][tag] = entry
            for al in a.alpha:
                log.info("bands %s, alpha %g: change from alpha 0, band by band (%s): %s; all bands: %.1f grey levels",
                         tag, al, ", ".join(entry["names"]),
                         ", ".join(f"{x:.1f}" for x in entry["alpha"][f"{al:.2f}"]["only_band_change"]),
                         entry["alpha"][f"{al:.2f}"]["all_bands_change"])
        log.debug("bands %s done in %.1f s", tag, time.perf_counter() - t)

    others = [s for s in settings if s != NO_SPLIT]
    if others:
        fig, nums = compare_figure(frame, style, outs, others, a.alpha, h, w)
        write_image(out_dir / f"{stem}__compare.png", fig)
        report["vs_no_split"] = nums
        for tag, per_alpha in nums.items():
            log.info("bands %s vs no split: mean |difference| %s grey levels", tag,
                     ", ".join(f"{v:.1f} at alpha {k}" for k, v in per_alpha.items()))
    (out_dir / f"{stem}__inspect.json").write_text(json.dumps(report, indent=2))
    log.info("figures and numbers in %s (%s__*)", out_dir, stem)
    log.info("done in %.1f s", time.perf_counter() - t_start)


if __name__ == "__main__":
    main()
