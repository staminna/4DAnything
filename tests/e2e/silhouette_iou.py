"""End-to-end sanity check: render the reconstruction from the input camera and compare it with the input.

    python tests/e2e/silhouette_iou.py --out outputs/kangaroo_mac [--save outputs/kangaroo_mac/iou.png]

Reports per frame
- IoU of the rendered silhouette with the precompute mask. The outline comes from the sparse-structure stage,
  which has no sparse convs, so this does NOT detect a wrong spconv weight layout;
- colour error: mean |render - input| (0-255) over pixels inside both the mask and the render. The sparse convs
  sit in the structured-latent flow, which sets appearance; flipped kernels roughly double this error.
Also writes a strip of input | render | overlay.
"""
import argparse
import json
import os

import numpy as np
from PIL import Image

import anything4d  # noqa: F401  (registers the macOS fallbacks before torch-heavy imports)
from anything4d.io.gaussians import load_gaussians
from anything4d.render.gaussians import layout_matrix, render, transform


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--save", default=None, help="PNG strip of sampled frames")
    ap.add_argument("--alpha", type=float, default=0.5, help="alpha threshold for the rendered silhouette")
    a = ap.parse_args()
    P, R = os.path.join(a.out, "precompute"), os.path.join(a.out, "recon")
    lay = json.load(open(os.path.join(R, "layout.json")))["layout"]
    Kpx = np.load(os.path.join(P, "cameras.npz"))["intrinsics"].astype(np.float64)
    names = sorted(os.listdir(os.path.join(P, "frames")))[:len(lay)]
    ious, errs, rows = [], [], []
    for t, n in enumerate(names):
        fr = np.asarray(Image.open(os.path.join(P, "frames", n)).convert("RGB"))
        m = np.asarray(Image.open(os.path.join(P, "masks", n)).convert("L")) > 127
        H, W = m.shape
        A, b, s = layout_matrix(lay[t])
        g = transform(load_gaussians(os.path.join(R, "object", f"{t:04d}.npz")), A, b, s)
        img, al = render(g, np.eye(4), Kpx[t], W, H, with_alpha=True)
        sil = al > a.alpha
        iou = (sil & m).sum() / max(1, (sil | m).sum())
        ious.append(float(iou))
        both = sil & m
        errs.append(float(np.abs(img[both].astype(np.float32) - fr[both].astype(np.float32)).mean()) if both.any() else float("nan"))
        if a.save and t in {0, len(names) // 3, 2 * len(names) // 3, len(names) - 1}:
            over = (img * al[..., None] + fr * (1 - al[..., None])).astype(np.uint8)
            rows.append(np.concatenate([fr, img, over], 1))
    print("per-frame IoU:", " ".join(f"{v:.3f}" for v in ious))
    print("per-frame colour error:", " ".join(f"{v:.1f}" for v in errs))
    print(f"IoU mean {np.mean(ious):.3f}  min {np.min(ious):.3f}  max {np.max(ious):.3f}  frames {len(ious)}")
    print(f"colour error mean {np.nanmean(errs):.1f}")
    json.dump({"iou": ious, "mean": float(np.mean(ious)), "min": float(np.min(ious)),
               "colour_error": errs, "colour_error_mean": float(np.nanmean(errs))},
              open(os.path.join(a.out, "silhouette_iou.json"), "w"), indent=1)
    if a.save and rows:
        Image.fromarray(np.concatenate(rows, 0)).save(a.save)
        print("saved", a.save)


if __name__ == "__main__":
    main()
