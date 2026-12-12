"""The pure-PyTorch SubMConv3d must reproduce real spconv 2.3.8, not just dense conv3d.

tests/spconv_parity/fixture.pt holds spconv's own state_dicts, inputs and outputs, recorded on a
Linux CUDA machine by tests/spconv_parity/make_fixture.py (spconv has no macOS build; its CPU
builds failed the script's self-check). Skipped until that fixture exists. Loading spconv's weights
with strict=True and matching its outputs pins down the weight layout, the kernel axis order and
the in/out channel order, including the in == out case where a mix-up would load silently.
"""
from pathlib import Path

import pytest
import torch

from anything4d.external.spconv_torch import SparseConvTensor, SubMConv3d

FIXTURE_PATH = Path(__file__).parent / "spconv_parity" / "fixture.pt"
if not FIXTURE_PATH.exists():
    pytest.skip("no spconv fixture yet: run tests/spconv_parity/make_fixture.py on a CUDA machine",
                allow_module_level=True)
FIXTURE = torch.load(FIXTURE_PATH, weights_only=False)
DEVICES = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])


def test_fixture_is_from_the_pinned_spconv():
    assert FIXTURE["spconv_version"] == "2.3.8"


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", sorted(FIXTURE["cases"]))
def test_matches_spconv(name, device):
    c = FIXTURE["cases"][name]
    conv = SubMConv3d(c["in"], c["out"], c["kernel"], dilation=c["dilation"], bias=True)
    assert list(conv.weight.shape) == c["weight_shape"]
    conv.load_state_dict(c["state_dict"], strict=True)
    conv = conv.to(device)
    x = SparseConvTensor(c["feats"].to(device), FIXTURE["coords"].to(device), FIXTURE["spatial_shape"],
                         FIXTURE["batch_size"])
    with torch.no_grad():
        out = conv(x).features.cpu()
    torch.testing.assert_close(out, c["out_feats"], rtol=1e-4, atol=1e-4)
