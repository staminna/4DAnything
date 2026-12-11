"""The chunked torch rasterizer must equal a brute-force per-pixel compositor with gsplat's rules."""
import pytest
import torch

from anything4d.render import torch_splat

DEVICES = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])


def _scene(n=300, seed=0):
    g = torch.Generator().manual_seed(seed)
    means = torch.randn(n, 3, generator=g) * 0.5 + torch.tensor([0.0, 0.0, 4.0])
    quats = torch.randn(n, 4, generator=g)
    scales = torch.rand(n, 3, generator=g) * 0.08 + 0.01
    opac = torch.rand(n, generator=g)
    rgb = torch.rand(n, 3, generator=g)
    K = torch.tensor([[60.0, 0, 32], [0, 60.0, 24], [0, 0, 1]])
    return means, quats, scales, opac, rgb, torch.eye(4), K, 64, 48


def _brute(means, quats, scales, opac, feats, viewmat, K, W, H, bg, mode):
    from gsplat.cuda._torch_impl import _fully_fused_projection, _quat_scale_to_covar_preci
    cov, _ = _quat_scale_to_covar_preci(quats, scales, True, False)
    radii, m2, depth, con, _ = _fully_fused_projection(means, cov, viewmat[None], K[None], W, H)
    radii, m2, depth, con = radii[0], m2[0], depth[0], con[0]
    feats = depth[:, None] if mode == "ED" else feats
    ys, xs = torch.meshgrid(torch.arange(H) + 0.5, torch.arange(W) + 0.5, indexing="ij")
    T = torch.ones(H, W); acc = torch.zeros(H, W, feats.shape[1])
    for i in torch.argsort(depth):
        if not (radii[i] > 0).all():
            continue
        x0, y0 = torch.floor(m2[i, 0]), torch.floor(m2[i, 1])
        inbox = ((xs - 0.5 - x0).abs() <= radii[i, 0]) & ((ys - 0.5 - y0).abs() <= radii[i, 1])
        dx, dy = m2[i, 0] - xs, m2[i, 1] - ys
        s = 0.5 * (con[i, 0] * dx * dx + con[i, 2] * dy * dy) + con[i, 1] * dx * dy
        a = torch.clamp(opac[i] * torch.exp(-s), max=0.999)
        a = torch.where(inbox & (s >= 0) & (a >= 1 / 255), a, torch.zeros_like(a))
        acc += (a * T)[..., None] * feats[i]
        T = T * (1 - a)
    alpha = 1 - T
    if mode == "ED":
        acc = acc / alpha.clamp(min=1e-10)[..., None]
    elif bg is not None:
        acc = acc + T[..., None] * bg
    return acc, alpha


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode", ["RGB", "ED"])
@pytest.mark.parametrize("max_pairs", [1 << 23, 257])  # one chunk, and many depth-ordered chunks
def test_matches_bruteforce(device, mode, max_pairs, monkeypatch):
    monkeypatch.setattr(torch_splat, "_MAX_PAIRS", max_pairs)
    means, quats, scales, opac, rgb, vm, K, W, H = _scene()
    bg = torch.tensor([1.0, 1.0, 1.0])
    ref, ref_a = _brute(means, quats, scales, opac, rgb, vm, K, W, H, bg if mode == "RGB" else None, mode)
    d = lambda t: t.to(device)
    out, alpha = torch_splat.rasterize(d(means), d(quats), d(scales), d(opac), d(rgb), d(vm), d(K), W, H,
                                       backgrounds=d(bg) if mode == "RGB" else None, render_mode=mode)
    assert out.shape == (1, H, W, 3 if mode == "RGB" else 1) and alpha.shape == (1, H, W, 1)
    torch.testing.assert_close(alpha[0, ..., 0].cpu(), ref_a, rtol=1e-4, atol=1e-4)
    sel = ref_a > 1e-3 if mode == "ED" else torch.ones_like(ref_a, dtype=torch.bool)
    torch.testing.assert_close(out[0].cpu()[sel], ref[sel], rtol=1e-3, atol=1e-3)
