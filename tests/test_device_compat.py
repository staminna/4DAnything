"""On a CUDA machine with requirements.txt installed, the macOS support must change nothing."""
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]

# Pretend CUDA is available and xformers / spconv are installed, then import anything4d fresh.
SIMULATED_CUDA = textwrap.dedent("""
    import importlib.machinery, importlib.util, os, sys
    import torch
    torch.cuda.is_available = lambda: True
    _find = importlib.util.find_spec
    importlib.util.find_spec = lambda name, *a: (importlib.machinery.ModuleSpec(name, None)
                                                 if name in ("xformers", "spconv") else _find(name, *a))
    orig_autocast, orig_current_device = torch.autocast, torch.cuda.current_device
    import safetensors.torch as st
    orig_load_file = st.load_file
    for k in ("ATTN_BACKEND", "SPARSE_ATTN_BACKEND", "A4D_DEVICE"):
        os.environ.pop(k, None)

    import anything4d  # runs anything4d.external.sam3d
    from anything4d import device

    assert os.environ["ATTN_BACKEND"] == "xformers", os.environ["ATTN_BACKEND"]
    assert os.environ["SPARSE_ATTN_BACKEND"] == "xformers"
    assert "spconv" not in sys.modules, "the spconv shim must not be registered when spconv is installed"
    assert torch.autocast is orig_autocast, "torch.autocast must not be patched on CUDA"
    assert torch.cuda.current_device is orig_current_device
    assert st.load_file is orig_load_file
    assert device.default_device() == "cuda"
    assert device.autocast_device_type() == "cuda"
    called = []
    torch.cuda.empty_cache = lambda: called.append(1)
    device.empty_cache()
    assert called == [1]
    print("OK")
""")


def test_cuda_path_unchanged():
    r = subprocess.run([sys.executable, "-c", SIMULATED_CUDA], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip().endswith("OK"), r.stdout + r.stderr


def test_macos_path_uses_fallbacks():
    if sys.platform != "darwin":
        return
    code = textwrap.dedent("""
        import importlib.util, os, sys, torch
        import anything4d
        from anything4d.device import default_device
        assert not torch.cuda.is_available()
        assert os.environ["ATTN_BACKEND"] == ("xformers" if importlib.util.find_spec("xformers") else "sdpa")
        assert sys.modules["spconv.pytorch"].__name__ == "anything4d.external.spconv_torch"
        assert default_device() == ("mps" if torch.backends.mps.is_available() else "cpu")
        torch.cuda.current_device()  # patched: must not raise
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            pass
        print("OK")
    """)
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip().endswith("OK"), r.stdout + r.stderr


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS only")
def test_chunked_sdpa_matches_full(monkeypatch):
    import anything4d  # noqa: F401  (installs the patch on macOS)
    from anything4d.external import mps_compat
    monkeypatch.setattr(mps_compat, "_SDPA_CHUNK_BYTES", 1 << 16)  # force many chunks
    torch.manual_seed(0)
    q, k, v = (torch.randn(2, 4, 300, 32, device="mps") for _ in range(3))
    mask = torch.randn(1, 1, 300, 300, device="mps")
    sdpa = torch.nn.functional.scaled_dot_product_attention
    assert sdpa.__name__ == "sdpa", "patch not installed"
    ref = torch.softmax(q @ k.transpose(-1, -2) / 32 ** 0.5, -1) @ v
    torch.testing.assert_close(sdpa(q, k, v), ref, atol=1e-4, rtol=1e-4)
    ref_m = torch.softmax(q @ k.transpose(-1, -2) / 32 ** 0.5 + mask, -1) @ v
    torch.testing.assert_close(sdpa(q, k, v, attn_mask=mask), ref_m, atol=1e-4, rtol=1e-4)


def test_masked_sdpa_segments_matches_block_diag():
    import anything4d  # noqa: F401
    from anything4d.external.mps_compat import masked_sdpa_segments
    import importlib
    ms = importlib.import_module("sam3d_objects.model.backbone.tdfy_dit.modules.sparse.attention.masked_sdpa")
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(0)
    lens = [7, 7, 3, 7, 12, 3, 1]
    q, k, v = (torch.randn(1, sum(lens), 4, 16, device=dev) for _ in range(3))
    mask = ms.block_diag_attn_mask(lens, lens, device=dev)
    ref = torch.nn.functional.scaled_dot_product_attention(
        q.permute(0, 2, 1, 3), k.permute(0, 2, 1, 3), v.permute(0, 2, 1, 3), attn_mask=mask[None, None]
    ).permute(0, 2, 1, 3)[0]
    torch.testing.assert_close(masked_sdpa_segments(q, k, v, lens, lens), ref, atol=1e-5, rtol=1e-5)
    if not torch.cuda.is_available():
        from sam3d_objects.model.backbone.tdfy_dit.modules.sparse.attention import windowed_attn
        assert windowed_attn.masked_sdpa is masked_sdpa_segments
