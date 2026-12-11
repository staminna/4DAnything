"""Runtime patches for running the SAM 3D Objects submodule without CUDA (Apple Silicon / MPS, CPU).

The submodule hard-codes a few CUDA calls (`torch.cuda.current_device()` for logging,
`load_file(..., device="cuda")`, `torch.autocast(device_type="cuda")`). Rather than editing the
pinned submodule, `install()` redirects them to the default device. It is only called when
`torch.cuda.is_available()` is False, so CUDA machines are never patched.
"""
import torch

from anything4d.device import autocast_device_type, default_device

_installed = False


def install() -> None:
    global _installed
    if _installed or torch.cuda.is_available():
        return
    _installed = True

    # Logged once by InferencePipeline.__init__; raises "Torch not compiled with CUDA enabled" otherwise.
    torch.cuda.current_device = lambda: 0

    # InferencePipeline.instantiate_and_load_from_pretrained: load_file(ckpt, device="cuda").
    import safetensors.torch as st
    _load_file = st.load_file

    def load_file(filename, device="cpu"):
        if str(device).startswith("cuda"):
            device = default_device()
        return _load_file(filename, device=device)

    st.load_file = load_file

    # torch.autocast(device_type="cuda", ...) -> the default device's autocast.
    _autocast = torch.autocast

    class autocast(_autocast):
        def __init__(self, device_type, dtype=None, enabled=True, cache_enabled=None):
            if device_type == "cuda":
                device_type = autocast_device_type()
            super().__init__(device_type, dtype=dtype, enabled=enabled, cache_enabled=cache_enabled)

    torch.autocast = autocast
