"""Pure-PyTorch stand-in for the subset of `spconv.pytorch` that SAM 3D Objects uses at inference.

spconv ships CUDA kernels only, so on machines without it (Apple Silicon / MPS, CPU) this module is
registered as `spconv` / `spconv.pytorch` by `anything4d.external.sam3d`. When the real spconv is
installed it is never used.

Only stride-1 submanifold convolution (`SubMConv3d`) is implemented: it is the only sparse conv the
SS/SLat flow models and the SLat decoders build (their resolution changes go through the pure-torch
`SparseDownsample` / `SparseSubdivide`). Weights use spconv 2.x's default layout
[out_channels, kD, kH, kW, in_channels], so released checkpoints load unchanged, and the operator
matches spconv / a dense `conv3d` with padding k//2 evaluated at the active sites (cross-correlation,
missing neighbours count as zero).
"""
import enum
import math
import sys
import types

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvAlgo(enum.Enum):
    Native = 0
    MaskImplicitGemm = 1
    MaskSplitImplicitGemm = 2


class SparseConvTensor:
    """Features [N, C] at integer voxel coords `indices` [N, 4] = (batch, z, y, x)."""

    def __init__(self, features, indices, spatial_shape, batch_size, grid=None, voxel_num=None,
                 indice_dict=None, benchmark=False, permanent_thrust_allocator=False,
                 enable_timer=False, force_algo=None):
        self._features = features
        self.indices = indices
        self.spatial_shape = [int(s) for s in spatial_shape]
        self.batch_size = int(batch_size)
        self.grid = grid
        self.voxel_num = voxel_num
        self.indice_dict = {} if indice_dict is None else indice_dict
        self.benchmark = benchmark
        self.benchmark_record = {}
        self.thrust_allocator = None
        self._timer = None
        self.force_algo = force_algo
        self.int8_scale = None

    @property
    def features(self):
        return self._features

    @features.setter
    def features(self, value):
        self._features = value

    def replace_feature(self, feature):
        new = SparseConvTensor(feature, self.indices, self.spatial_shape, self.batch_size, self.grid,
                               self.voxel_num, self.indice_dict, self.benchmark, force_algo=self.force_algo)
        new.benchmark_record = self.benchmark_record
        new.int8_scale = self.int8_scale
        return new

    def dense(self, channels_first=True):
        C = self._features.shape[1:]
        out = self._features.new_zeros((self.batch_size, *self.spatial_shape, *C))
        idx = self.indices.long()
        out[idx[:, 0], idx[:, 1], idx[:, 2], idx[:, 3]] = self._features
        if channels_first:
            out = out.permute(0, 4, 1, 2, 3).contiguous()
        return out


def _triple(v):
    return tuple(v) if isinstance(v, (list, tuple)) else (v, v, v)


def neighbor_map(indices: torch.Tensor, kernel_size, dilation) -> torch.Tensor:
    """For every kernel offset k and active voxel i: row index of the voxel at indices[i] + offset_k,
    or -1 if that voxel is not active. Returns int64 [K, N]; offsets in (dz, dy, dx) raster order,
    matching the weight's (kD, kH, kW) axes."""
    idx = indices.long()
    N = idx.shape[0]
    dims = idx.max(0).values + 1  # extent of (batch, z, y, x)
    mult = torch.stack([dims[1] * dims[2] * dims[3], dims[2] * dims[3], dims[3],
                        torch.ones_like(dims[3])])
    keys = (idx * mult).sum(1)
    sorted_keys, order = torch.sort(keys)
    rng = [torch.arange(k, device=idx.device) - k // 2 for k in kernel_size]
    offs = torch.stack(torch.meshgrid(*rng, indexing="ij"), -1).reshape(-1, 3)
    offs = offs * torch.as_tensor(dilation, device=idx.device)
    out = torch.empty((offs.shape[0], N), dtype=torch.long, device=idx.device)
    # .contiguous(): on MPS, `slice + offset` comes out column-major and the row-wise `.all(1)` on it
    # returns wrong results (torch 2.6); a row-major copy makes CPU and MPS agree.
    zyx, hi = idx[:, 1:].contiguous(), dims[1:].contiguous()
    for k, o in enumerate(offs):
        q = (zyx + o).contiguous()
        inb = ((q >= 0) & (q < hi)).all(1)
        qk = idx[:, 0] * mult[0] + (q * mult[1:]).sum(1)
        pos = torch.searchsorted(sorted_keys, qk).clamp_(max=N - 1)
        hit = inb & (sorted_keys[pos] == qk)
        out[k] = torch.where(hit, order[pos], torch.full_like(pos, -1))
    return out


class SubMConv3d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1,
                 bias=True, indice_key=None, algo=None, fp32_accum=None, name=None, **kwargs):
        super().__init__()
        assert groups == 1, "grouped sparse conv is not supported by the PyTorch shim"
        self.in_channels, self.out_channels = in_channels, out_channels
        self.kernel_size, self.dilation = _triple(kernel_size), _triple(dilation)
        self.stride, self.padding = _triple(stride), _triple(padding)
        self.indice_key, self.algo, self.subm = indice_key, algo, True
        self.weight = nn.Parameter(torch.empty(out_channels, *self.kernel_size, in_channels))
        self.bias = nn.Parameter(torch.empty(out_channels)) if bias else None
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def _nbr(self, x: SparseConvTensor) -> torch.Tensor:
        key = (self.indice_key, self.kernel_size, self.dilation)
        hit = x.indice_dict.get(key) if self.indice_key is not None else None
        if hit is not None and hit[0] is x.indices:
            return hit[1]
        nbr = neighbor_map(x.indices, self.kernel_size, self.dilation)
        if self.indice_key is not None:
            x.indice_dict[key] = (x.indices, nbr)
        return nbr

    def forward(self, x: SparseConvTensor) -> SparseConvTensor:
        feats = x.features
        if feats.shape[0] == 0:
            return x.replace_feature(feats.new_zeros((0, self.out_channels)))
        nbr = self._nbr(x)
        W = self.weight.reshape(self.out_channels, -1, self.in_channels)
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


class _Unsupported(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.args, self.kwargs = args, kwargs

    def forward(self, x):
        raise NotImplementedError(
            f"{type(self).__name__} (strided / inverse sparse conv) is not implemented by the PyTorch spconv "
            "shim; install the real spconv (CUDA) to use it.")


class SparseConv3d(_Unsupported):
    pass


class SparseInverseConv3d(_Unsupported):
    pass


def register() -> None:
    """Expose this module as `spconv` and `spconv.pytorch` (call only when the real spconv is absent)."""
    pkg = types.ModuleType("spconv")
    pkg.__dict__["__path__"] = []
    mod = sys.modules[__name__]
    pkg.pytorch = mod
    sys.modules.setdefault("spconv", pkg)
    sys.modules.setdefault("spconv.pytorch", mod)
