"""Negative control for the PyTorch spconv shim: rerun stage 2 with the sparse-conv kernels deliberately
read in the wrong spatial order, on the same precompute and seed, then score it with silhouette_iou.py.
The silhouette barely moves (the outline comes from the sparse-structure stage, which has no sparse convs);
the colour error against the input is what separates a wrong layout from the right one.

    python tests/e2e/wrong_layout.py --src outputs/kangaroo_mac --dst outputs/kangaroo_mac_wrong [--mode flip]

flip: kernel point-reflected (neighbour offsets with the opposite sign).
swap: kernel's z and x axes swapped (offsets enumerated xyz instead of zyx).
"""
import argparse
import os
import shutil

import anything4d  # noqa: F401  (first: sets the MPS fallback and installs the shim when spconv is absent)
import torch
import torch.nn.functional as F
from anything4d.external import spconv_torch

CALLS = {"n": 0}


def patch(mode):
    def forward(self, x):
        CALLS["n"] += 1
        feats = x.features
        if feats.shape[0] == 0:
            return x.replace_feature(feats.new_zeros((0, self.out_channels)))
        nbr = self._nbr(x)
        w = self.weight.flip(1, 2, 3) if mode == "flip" else self.weight.transpose(1, 3)
        W = w.reshape(self.out_channels, -1, self.in_channels)
        center = W.shape[1] // 2
        out = F.linear(feats, W[:, center], self.bias)
        for k in range(W.shape[1]):
            if k == center:
                continue
            src = nbr[k]
            rows = torch.nonzero(src >= 0).squeeze(1)
            if rows.numel():
                out.index_add_(0, rows, F.linear(feats[src[rows]], W[:, k]).to(out.dtype))
        return x.replace_feature(out)
    spconv_torch.SubMConv3d.forward = forward


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--mode", default="flip", choices=["flip", "swap"])
    ap.add_argument("--dtype", default=None, choices=["bf16", "fp16", "fp32"])
    a = ap.parse_args()
    import spconv.pytorch as spt
    assert spt.SubMConv3d is spconv_torch.SubMConv3d, "real spconv is installed; this control is for the shim"
    os.makedirs(a.dst, exist_ok=True)
    if not os.path.exists(os.path.join(a.dst, "precompute")):
        shutil.copytree(os.path.join(a.src, "precompute"), os.path.join(a.dst, "precompute"))
    patch(a.mode)
    from anything4d.pipeline.reconstruct import reconstruct
    reconstruct(a.dst, "checkpoints/sam3d_objscale", "anything4d/configs/backbone_ss.json",
                "anything4d/configs/backbone_slat.json", "checkpoints/4danything/ss.pt",
                "checkpoints/4danything/slat.pt", "checkpoints/4danything/decoder.pt", infer_dtype=a.dtype)
    print(f"[wrong_layout] mode={a.mode}: patched SubMConv3d.forward ran {CALLS['n']} times")


if __name__ == "__main__":
    main()
