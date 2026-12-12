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

    # Gaussian.setup_functions and others call .cuda(), which can only fail here: send it to the default device.
    torch.Tensor.cuda = lambda self, device=None, non_blocking=False, **kw: self.to(default_device(), non_blocking=non_blocking)
    torch.nn.Module.cuda = lambda self, device=None: self.to(default_device())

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

    # VGGT-Omega picks bf16 autocast only if torch.cuda.is_bf16_supported(), which is False without CUDA, so it
    # would fall back to fp16. Report MPS's bf16 support so it runs in bf16 as it does on recent NVIDIA GPUs.
    if torch.backends.mps.is_available():
        torch.cuda.is_bf16_supported = lambda including_emulation=True: True

    # MPS's scaled_dot_product_attention builds the full (B, heads, Lq, Lk) score matrix. VGGT-Omega's global
    # attention over a 16-frame clip (~16k tokens) needs several GB per layer and swaps. Splitting the queries
    # into chunks gives identical results (softmax is per query row) with bounded memory.
    import torch.nn.functional as F
    _sdpa = F.scaled_dot_product_attention

    def sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **kwargs):
        Lq, Lk = query.shape[-2], key.shape[-2]
        rows = query.numel() // query.shape[-1]  # batch * heads * Lq
        if (query.device.type != "mps" or is_causal or dropout_p or kwargs
                or rows * Lk * 4 <= _SDPA_CHUNK_BYTES):
            return _sdpa(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal,
                         scale=scale, **kwargs)
        step = max(1, _SDPA_CHUNK_BYTES // (4 * Lk * (rows // Lq)))
        out = []
        for i in range(0, Lq, step):
            m = attn_mask
            if m is not None and m.shape[-2] == Lq:
                m = m[..., i:i + step, :]
            out.append(_sdpa(query[..., i:i + step, :], key, value, attn_mask=m, scale=scale))
        return torch.cat(out, dim=-2)

    F.scaled_dot_product_attention = sdpa
    torch.nn.functional.scaled_dot_product_attention = sdpa


    # torch 2.6 MPS autocast casts a 3-D conv's weight but not its bias when the input is already fp16
    # ("Input type (Half) and bias type (float)"). CUDA autocast casts input, weight and bias; do the same.
    import torch.nn as nn

    def _cast3(input, weight, bias):
        if input.device.type == "mps" and torch.is_autocast_enabled("mps"):
            dt = torch.get_autocast_dtype("mps")
            input, weight = input.to(dt), weight.to(dt)
            bias = bias.to(dt) if bias is not None else None
        return input, weight, bias

    conv3d_forward = nn.Conv3d._conv_forward
    nn.Conv3d._conv_forward = lambda self, input, weight, bias: conv3d_forward(self, *_cast3(input, weight, bias))

    # Many submodule functions and classes default to device="cuda" (Gaussian, FlexiCubes, mesh grids, ...).
    # Rewrite those defaults to the default device as each sam3d_objects module is imported.
    import sys
    sys.meta_path.insert(0, _CudaDefaultsFinder())
    for name, mod in list(sys.modules.items()):
        if name.startswith("sam3d_objects.") and mod is not None:
            _fix_cuda_defaults(mod)


_SDPA_CHUNK_BYTES = 1 << 30  # fp32 score-matrix budget per chunk


def _swap(values):
    if not values:
        return values
    dev = default_device()
    if isinstance(values, dict):
        return {k: dev if isinstance(v, str) and v == "cuda" else v for k, v in values.items()}
    return tuple(dev if isinstance(v, str) and v == "cuda" else v for v in values)


def _fix_cuda_defaults(module) -> None:
    import types
    for obj in list(vars(module).values()):
        if not isinstance(obj, (types.FunctionType, type)) or obj.__module__ != module.__name__:
            continue
        funcs = [obj] if isinstance(obj, types.FunctionType) else (
            [v for v in vars(obj).values() if isinstance(v, types.FunctionType)] if isinstance(obj, type) else [])
        for f in funcs:
            f.__defaults__ = _swap(f.__defaults__)
            f.__kwdefaults__ = _swap(f.__kwdefaults__)


class _CudaDefaultsFinder:
    """Meta-path finder that runs _fix_cuda_defaults on every sam3d_objects.* module after it executes."""

    def find_spec(self, name, path, target=None):
        if not name.startswith("sam3d_objects."):
            return None
        import importlib.machinery
        spec = importlib.machinery.PathFinder.find_spec(name, path)
        if spec is None or spec.loader is None or not hasattr(spec.loader, "exec_module"):
            return spec
        exec_module = spec.loader.exec_module

        def exec_and_fix(module):
            exec_module(module)
            _fix_cuda_defaults(module)

        spec.loader.exec_module = exec_and_fix
        return spec
