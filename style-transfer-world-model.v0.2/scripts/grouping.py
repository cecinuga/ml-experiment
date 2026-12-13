"""Measure how well the entity tree groups what people group: segmentation covering on BSDS500.

  uv run ../utils/scripts/get_bsds.py                                     # once: 100 images with human segmentations
  uv run scripts/grouping.py                                              # the plain Ward tree on the latents
  uv run scripts/grouping.py --affinity checkpoints/affinity.pt --betas 0 1 2   # with the predictor's boundaries
  uv run scripts/grouping.py --features lab                               # a colour-only tree, for reference

Every image is encoded, its tree built as stylize.py builds a painting's (Ward on the 1/8 grid), and
cut at each --ks. Covering (Arbelaez et al. 2011) is the area-weighted best overlap of each human region
with a tree region, averaged over annotators. ODS: the best single k for the whole set; OIS: the best k
per image; best node: every human region matched to the best node anywhere in the tree. The design's
gate for the predictor is ODS above 0.56 (gPb-owt-ucm, a classical contour detector, reaches 0.59).
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stwm.affinity import load_predictor  # noqa: E402  (importing stwm also finds ../utils when it is not installed)
from stwm.pipeline import STWM, standardise  # noqa: E402
from stwm.tree import border_cells, build_tree, cut, grid_edges, pad_border  # noqa: E402
from stwm_utils.colour import rgb_to_lab  # noqa: E402
from stwm_utils.data import to_tensor  # noqa: E402

KS = [2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64]


def covering(gt: np.ndarray, seg: np.ndarray) -> float:
    """Segmentation covering of the human segmentation gt by seg (int label maps of the same shape)."""
    g = np.unique(gt, return_inverse=True)[1].ravel()
    s = np.unique(seg, return_inverse=True)[1].ravel()
    G, S = g.max() + 1, s.max() + 1
    M = np.bincount(g * S + s, minlength=G * S).reshape(G, S).astype(np.float64)
    a, b = M.sum(1, keepdims=True), M.sum(0, keepdims=True)
    return float((a[:, 0] * (M / (a + b - M)).max(1)).sum() / g.size)


def best_node(tree, leaf_of_cell: np.ndarray, block: np.ndarray, gt: np.ndarray) -> float:
    """Covering when every human region may pick its best node anywhere in the tree (leaf_of_cell: the tree's
    leaf of every cell of the full grid)."""
    m = tree.m
    R = int(gt.max()) + 1
    leaf_of_pixel = leaf_of_cell[block.ravel()]
    nc = np.zeros((2 * m - 1, R))
    np.add.at(nc, (leaf_of_pixel, gt.ravel()), 1)
    for i, (a, b) in enumerate(tree.children):
        nc[m + i] = nc[a] + nc[b]
    size, rs = nc.sum(1, keepdims=True), nc[:m].sum(0, keepdims=True)
    iou = nc / (size + rs - nc)
    return float((rs[0] * iou.max(0)).sum() / gt.size)


def load(path: Path, stride: int):
    """Image (cropped to multiples of stride), the human segmentations cropped alike."""
    import cv2
    import scipy.io

    rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    H, W = rgb.shape[:2]
    H8, W8 = H // stride * stride, W // stride * stride
    y0, x0 = (H - H8) // 2, (W - W8) // 2
    gt = scipy.io.loadmat(path.with_suffix(".mat"))["groundTruth"][0]
    segs = [g[0, 0]["Segmentation"][y0:y0 + H8, x0:x0 + W8].astype(np.int64) for g in gt]
    return np.ascontiguousarray(rgb[y0:y0 + H8, x0:x0 + W8]), segs


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    d = p.add_argument_group("data")
    d.add_argument("--bsds", default="../datasets/bsds/val", metavar="DIR",
                   help="images and .mat segmentations from get_bsds.py (default: %(default)s)")
    d.add_argument("--max-images", type=int, default=0, metavar="N", help="first N images, 0 = all (default: 0)")
    t = p.add_argument_group("tree")
    t.add_argument("--ckpt", default="checkpoints/decoder.pt", metavar="PATH",
                   help="decoder checkpoint, for its encoder and latent statistics (default: %(default)s)")
    t.add_argument("--features", choices=["latent", "lab"], default="latent",
                   help="latent: the encoder's cells, as stylize.py; lab: mean Lab colour of each 8 x 8 block, "
                        "a colour-only reference (default: %(default)s)")
    t.add_argument("--affinity", default="", metavar="PATH",
                   help="neighbour predictor from `train.py affinity` (default: none)")
    t.add_argument("--betas", type=float, nargs="+", default=None, metavar="B",
                   help="boundary weights to try with --affinity, 0 = plain Ward (default: 0 1 2 with --affinity, "
                        "else 0)")
    t.add_argument("--ks", type=int, nargs="+", default=KS, metavar="K", help="cuts to score (default: %(default)s)")
    t.add_argument("--fine-regions", type=int, default=512, metavar="N",
                   help="regions scikit-learn's Ward stops at before the exact top of the tree (default: %(default)s)")
    o = p.add_argument_group("output")
    o.add_argument("--out", default="outputs/grouping.json", metavar="PATH",
                   help="per-image scores and the summary (default: %(default)s)")
    a = p.parse_args()
    if a.betas and any(b != 0 for b in a.betas) and not a.affinity:
        p.error("--betas other than 0 need --affinity")
    betas = a.betas or ([0.0, 1.0, 2.0] if a.affinity else [0.0])

    model = STWM.from_checkpoint(a.ckpt)
    P = load_predictor(a.affinity)[0] if a.affinity else None
    files = sorted(Path(a.bsds).glob("*.jpg"))
    files = files[:a.max_images] if a.max_images > 0 else files
    if not files:
        sys.exit(f"no images in {a.bsds}: run ../utils/scripts/get_bsds.py first")
    s = model.stride
    per_image, t0 = {}, time.perf_counter()
    for n, f in enumerate(files, 1):
        rgb, segs = load(f, s)
        H, W = rgb.shape[:2]
        h, w = H // s, W // s
        block = (np.arange(H)[:, None] // s) * w + (np.arange(W)[None, :] // s)
        z = model.encode(to_tensor(rgb[None])).cpu()
        if a.features == "latent":
            X = standardise(z)
        else:
            lab = rgb_to_lab(rgb.astype(np.float32) / 255)
            X = lab.reshape(h, s, w, s, 3).mean((1, 3)).reshape(-1, 3).astype(np.float64)
        # as stylize.py: the outer ring of cells is left out of the tree and takes its inner neighbours' entities
        b = border_cells(h, w, model.entity.border)
        hi, wi = h - 2 * b, w - 2 * b
        if b:
            X = X.reshape(h, w, -1)[b:-b, b:-b].reshape(hi * wi, -1)
        edges = grid_edges(hi, wi)
        strength = P.edge_errors(z[0][:, b:h - b, b:w - b]) if P is not None else None
        full = lambda lab: pad_border(lab.reshape(hi, wi), b).ravel()  # noqa: E731
        res = {}
        for beta in betas:
            tree = build_tree(X, edges, a.fine_regions, strength, beta)
            cov = {k: float(np.mean([covering(g, full(cut(tree, k))[block]) for g in segs])) for k in a.ks}
            leaves = full(tree.fine)
            res[f"{beta:g}"] = {"cov": cov,
                                "best_node": float(np.mean([best_node(tree, leaves, block, g) for g in segs]))}
        per_image[f.stem] = res
        print(f"[{n}/{len(files)}] {f.stem}: " + ", ".join(
            f"beta {b} best k {max(r['cov'].values()):.3f}" for b, r in res.items()), flush=True)

    summary = {}
    print(f"\n{len(files)} images, {a.features} features{', predictor ' + a.affinity if P is not None else ''}, "
          f"{time.perf_counter() - t0:.0f} s")
    for b in per_image[files[0].stem]:
        rows = [r[b] for r in per_image.values()]
        ods_k = max(a.ks, key=lambda k: np.mean([r["cov"][k] for r in rows]))
        summary[b] = {"ods": float(np.mean([r["cov"][ods_k] for r in rows])), "ods_k": ods_k,
                      "ois": float(np.mean([max(r["cov"].values()) for r in rows])),
                      "best_node": float(np.mean([r["best_node"] for r in rows])),
                      "per_k": {k: float(np.mean([r["cov"][k] for r in rows])) for k in a.ks}}
        sm = summary[b]
        gate = "passes" if sm["ods"] > 0.56 else "below"
        print(f"beta {b:>4}: ODS {sm['ods']:.3f} (k = {ods_k})  OIS {sm['ois']:.3f}  best node {sm['best_node']:.3f}"
              f"  [{gate} the 0.56 gate]")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"settings": vars(a), "summary": summary, "images": per_image}, indent=1))
    print(f"scores: {out}")


if __name__ == "__main__":
    main()
