"""Record real spconv SubMConv3d outputs for tests/test_spconv_parity.py.

Run it on a Linux machine with an NVIDIA GPU and the CUDA requirements installed
(`pip install -r requirements.txt`, which pins spconv-cu124==2.3.8):

  python tests/spconv_parity/make_fixture.py      # writes tests/spconv_parity/fixture.pt

On a remote job with no file output (e.g. Hugging Face Jobs), add --print-b64 to also print the
fixture as base64 between FIXTURE_B64_BEGIN / FIXTURE_B64_END lines, with its sha256.

Do not use a CPU-only spconv build as the reference. spconv 2.3.8's CPU neighbour search returned
wrong pairs in every CPU setup tried (the x86_64 wheel under Docker emulation, a native linux/arm64
source build, torch 2.1 and 2.6): only 3 of the 13 stored kernel offsets got neighbours. That is
why `self_check()` compares spconv against a brute-force neighbour count before anything is
recorded.

fixture.pt holds, for each case, spconv's own state_dict (its real weight layout), the sparse
input and spconv's output, all on the CPU.
"""
import base64
import hashlib
import sys

import spconv
import spconv.pytorch as spc
import torch

DEV = "cuda" if torch.cuda.is_available() else "cpu"

# (name, in, out, kernel, dilation). in != out exposes an in/out swap; in == out is the common
# SLat case, where a swap would load silently.
CASES = [("k3_in5_out7", 5, 7, 3, 1), ("k3_dil2", 5, 7, 3, 2), ("k3_in8_out8", 8, 8, 3, 1), ("k1", 5, 7, 1, 1)]


def self_check():
    """Refuse to record a fixture from a spconv build whose neighbour search is wrong."""
    # Two voxels adjacent along the last axis: each sees itself and the other.
    c = torch.tensor([[0, 2, 2, 2], [0, 2, 2, 3]], dtype=torch.int32)
    conv = spc.SubMConv3d(1, 1, 3, bias=False, algo=spc.ConvAlgo.Native).to(DEV)
    with torch.no_grad():
        conv.weight.fill_(1.0)
        y = conv(spc.SparseConvTensor(torch.tensor([[1.0], [10.0]], device=DEV), c.to(DEV), [5, 5, 5], 1)).features.cpu()
    assert torch.equal(y, torch.tensor([[11.0], [11.0]])), f"toy case wrong: {y.tolist()}"
    # Random grid: all-ones 3x3x3 weights count the active neighbours (incl. self) of every voxel.
    g = torch.Generator().manual_seed(1)
    c = torch.nonzero(torch.rand(2, 9, 9, 9, generator=g) < 0.3).int()
    active = {tuple(v) for v in c.tolist()}
    want = torch.tensor([[float(sum((b, z + dz, y + dy, x + dx) in active
                                    for dz in (-1, 0, 1) for dy in (-1, 0, 1) for dx in (-1, 0, 1)))]
                         for b, z, y, x in c.tolist()])
    with torch.no_grad():
        y = conv(spc.SparseConvTensor(torch.ones(len(c), 1, device=DEV), c.to(DEV), [9, 9, 9], 2)).features.cpu()
    assert torch.equal(y, want), "neighbour counts differ from brute force: this spconv build is broken"
    print("self-check passed: spconv neighbour search matches brute force")


def main():
    self_check()
    g = torch.Generator().manual_seed(0)
    B, R = 2, 12
    occ = torch.rand(B, R, R, R, generator=g) < 0.12
    # Make the grid anisotropic so a z/y/x axis mix-up cannot cancel out.
    occ[:, :, :, R - 3:] = False
    coords = torch.nonzero(occ).int()  # (b, z, y, x), batch-major
    fixture = {"spconv_version": spconv.__version__, "torch_version": torch.__version__, "device": DEV,
               "coords": coords, "spatial_shape": [R, R, R], "batch_size": B, "cases": {}}
    for name, cin, cout, k, dil in CASES:
        feats = torch.randn(coords.shape[0], cin, generator=g)
        conv = spc.SubMConv3d(cin, cout, k, dilation=dil, bias=True, indice_key=None,
                              algo=spc.ConvAlgo.Native).to(DEV)
        with torch.no_grad():
            conv.weight.copy_(torch.randn(conv.weight.shape, generator=g))
            conv.bias.copy_(torch.randn(conv.bias.shape, generator=g))
        x = spc.SparseConvTensor(feats.to(DEV), coords.to(DEV), [R, R, R], B)
        with torch.no_grad():
            y = conv(x)
        assert torch.equal(y.indices.cpu(), coords), "submanifold conv must keep the input coords and order"
        fixture["cases"][name] = {
            "in": cin, "out": cout, "kernel": k, "dilation": dil,
            "state_dict": {n: t.detach().cpu().clone() for n, t in conv.state_dict().items()},
            "weight_shape": list(conv.weight.shape), "feats": feats, "out_feats": y.features.cpu().clone()}
        print(name, "weight", list(conv.weight.shape), "out", list(y.features.shape))
    torch.save(fixture, "fixture.pt")
    print("spconv", spconv.__version__, "on", DEV, "-> fixture.pt", len(coords), "voxels")
    if "--print-b64" in sys.argv:
        raw = open("fixture.pt", "rb").read()
        print("FIXTURE_SHA256", hashlib.sha256(raw).hexdigest())
        print("FIXTURE_B64_BEGIN")
        print(base64.encodebytes(raw).decode(), end="")
        print("FIXTURE_B64_END")


if __name__ == "__main__":
    main()
