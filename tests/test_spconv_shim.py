"""The pure-PyTorch SubMConv3d must equal a dense conv3d (padding k//2) read at the active voxels."""
import pytest
import torch
import torch.nn.functional as F

from anything4d.external.spconv_torch import SparseConvTensor, SubMConv3d

DEVICES = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])


def _random_sparse(B=3, R=12, density=0.15, C=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    occ = torch.rand(B, R, R, R, generator=g) < density
    coords = torch.nonzero(occ).int()  # (b, z, y, x), batch-major like SAM-3D's SparseTensor
    feats = torch.randn(coords.shape[0], C, generator=g)
    return coords, feats, (R, R, R), B


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("k,dil", [(3, 1), (3, 2), (1, 1)])
def test_subm_matches_dense(device, k, dil):
    coords, feats, shape, B = _random_sparse()
    Cin, Cout = feats.shape[1], 7
    conv = SubMConv3d(Cin, Cout, k, dilation=dil, bias=True)
    torch.nn.init.normal_(conv.bias)
    conv = conv.to(device)
    x = SparseConvTensor(feats.to(device), coords.to(device), shape, B)
    out = conv(x).features.cpu()

    dense = x.dense().cpu()  # [B, Cin, D, H, W]
    w = conv.weight.detach().cpu().permute(0, 4, 1, 2, 3)  # [out, k, k, k, in] -> [out, in, k, k, k]
    ref = F.conv3d(dense, w, conv.bias.detach().cpu(), padding=dil * (k // 2), dilation=dil)
    c = coords.long()
    ref = ref.permute(0, 2, 3, 4, 1)[c[:, 0], c[:, 1], c[:, 2], c[:, 3]]
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)


def test_replace_feature_keeps_indices_and_cache():
    coords, feats, shape, B = _random_sparse()
    conv = SubMConv3d(feats.shape[1], 4, 3, indice_key="k1")
    x = SparseConvTensor(feats, coords, shape, B)
    y = conv(x)
    assert y.indices is x.indices and y.indice_dict is x.indice_dict
    assert any(key[0] == "k1" for key in x.indice_dict)


def test_weight_layout_is_spconv2():
    assert SubMConv3d(5, 7, 3).weight.shape == (7, 3, 3, 3, 5)
