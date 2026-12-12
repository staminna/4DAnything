"""Pure-PyTorch 3D Gaussian splatting for machines without CUDA (Apple Silicon / MPS, CPU).

`anything4d.render.gaussians.render` uses gsplat's CUDA rasterizer whenever CUDA is available;
this module is only the fallback. Projection reuses gsplat's own PyTorch reference code
(`gsplat.cuda._torch_impl`). Compositing follows gsplat's classic rasterizer: pixel centres at
+0.5, alpha = min(0.999, opacity * exp(-sigma)), contributions below 1/255 skipped, front to back.
It skips gsplat's early stop at transmittance < 1e-4, which changes pixels by less than 1e-4.

Instead of tiles, every Gaussian is expanded into the (pixel, Gaussian) pairs of its 3-sigma box.
Pairs are processed in depth-sorted chunks, and each chunk's transmittance comes from a segmented
cumulative sum of log(1 - alpha) per pixel, carried over from the chunks in front of it.
"""
import torch

_MAX_PAIRS = 1 << 23  # (pixel, Gaussian) pairs per chunk; bounds peak memory


def rasterize(means, quats, scales, opacities, colors, viewmat, K, width, height,
              backgrounds=None, render_mode="RGB", eps2d=0.3, near_plane=0.01, far_plane=1e10):
    """One camera. Same layout as gsplat.rasterization with C=1: returns ([1,H,W,D], [1,H,W,1])."""
    from gsplat.cuda._torch_impl import _fully_fused_projection, _quat_scale_to_covar_preci

    covars, _ = _quat_scale_to_covar_preci(quats, scales, True, False, triu=False)
    radii, means2d, depths, conics, _ = _fully_fused_projection(
        means, covars, viewmat[None], K[None], width, height, eps2d=eps2d,
        near_plane=near_plane, far_plane=far_plane)
    radii, means2d, depths, conics = radii[0], means2d[0], depths[0], conics[0]

    if render_mode == "RGB":
        feats = colors
    elif render_mode in ("D", "ED"):
        feats = depths[:, None]
    else:
        raise ValueError(f"render_mode {render_mode!r} is not supported by the torch fallback")

    dev, D, HW = means.device, feats.shape[-1], width * height
    keep = (radii > 0).all(-1)
    order = torch.nonzero(keep).squeeze(1)
    order = order[torch.argsort(depths[order])]  # front to back

    acc = torch.zeros(HW, D, device=dev, dtype=torch.float32)
    log_t = torch.zeros(HW, device=dev, dtype=torch.float32)  # log transmittance per pixel
    rx, ry = radii[order, 0].long(), radii[order, 1].long()
    counts = (2 * rx + 1) * (2 * ry + 1)
    csum = torch.cumsum(counts, 0)

    start = 0
    while start < len(order):
        base = int(csum[start - 1]) if start else 0
        end = int(torch.searchsorted(csum, torch.tensor(base + _MAX_PAIRS, device=dev), right=True))
        end = max(end, start + 1)
        _composite(order[start:end], rx[start:end], ry[start:end], counts[start:end],
                   means2d, conics, opacities, feats, width, height, acc, log_t)
        start = end

    alpha = 1.0 - torch.exp(log_t)
    out = acc
    if render_mode == "ED":
        out = acc / alpha.clamp(min=1e-10)[:, None]
    elif backgrounds is not None:
        out = acc + torch.exp(log_t)[:, None] * backgrounds.reshape(1, D).to(acc)
    return out.reshape(1, height, width, D), alpha.reshape(1, height, width, 1)


def _composite(ids, rx, ry, counts, means2d, conics, opacities, feats, W, H, acc, log_t):
    dev = ids.device
    # clone(): MPS repeat_interleave segfaults on a repeats tensor with a storage offset (torch 2.6).
    counts = counts.clone()
    n = int(counts.sum())
    g = torch.repeat_interleave(torch.arange(len(ids), device=dev), counts)
    local = torch.arange(n, device=dev) - torch.repeat_interleave(torch.cumsum(counts, 0) - counts, counts)
    w = 2 * rx[g] + 1
    gid = ids[g]
    m = means2d[gid]
    px = torch.floor(m[:, 0]).long() + local % w - rx[g]
    py = torch.floor(m[:, 1]).long() + local // w - ry[g]
    dx, dy = m[:, 0] - (px + 0.5), m[:, 1] - (py + 0.5)
    c = conics[gid]
    sigma = 0.5 * (c[:, 0] * dx * dx + c[:, 2] * dy * dy) + c[:, 1] * dx * dy
    a = torch.clamp(opacities[gid] * torch.exp(-sigma), max=0.999)
    ok = (px >= 0) & (px < W) & (py >= 0) & (py < H) & (sigma >= 0) & (a >= 1.0 / 255)
    pix, a, gid, rank = (py * W + px)[ok], a[ok], gid[ok], g[ok]
    if pix.numel() == 0:
        return
    # Sort by (pixel, depth rank): `rank` is already in depth order within the chunk.
    key = pix * (int(rank.max()) + 1) + rank
    srt = torch.argsort(key)
    pix, a, gid = pix[srt], a[srt], gid[srt]
    la = torch.log1p(-a)
    incl = torch.cumsum(la, 0)
    _, cnt = torch.unique_consecutive(pix, return_counts=True)  # pix is sorted: one run per pixel
    seg_start = torch.repeat_interleave(torch.cumsum(cnt, 0) - cnt, cnt)
    excl = incl - la - (incl[seg_start] - la[seg_start])  # sum of log(1-a) in front, within this chunk
    wgt = a * torch.exp(log_t[pix] + excl)
    acc.index_add_(0, pix, wgt[:, None] * feats[gid].to(acc))
    log_t.index_add_(0, pix, la)
