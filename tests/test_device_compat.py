"""On a CUDA machine with requirements.txt installed, the macOS support must change nothing."""
import subprocess
import sys
import textwrap
from pathlib import Path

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
