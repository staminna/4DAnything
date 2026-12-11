# Troubleshooting

- **Out of memory at inference.** The clip runs in a single pass. Use a larger GPU, or shorten the clip with `--num-frames`. Chunking would change the result.

## First `visualize.py` run is slow

gsplat compiles its CUDA kernels on first use (a few minutes, cached afterwards). This needs a CUDA toolkit (`nvcc`) on the `PATH`, e.g. `export PATH=/usr/local/cuda-12.4/bin:$PATH`.

## `GLIBC_2.32' not found` when importing pytorch3d

The prebuilt pytorch3d wheel needs glibc 2.32 or newer (Ubuntu 22.04+, RHEL 9+). On older systems (e.g. RHEL 8) build it from source instead. This needs a CUDA toolkit on the `PATH` and GCC 9 or newer (RHEL 8 ships GCC 8, so take it from conda):

```bash
conda install -y -c conda-forge gxx_linux-64=11 && conda deactivate && conda activate <env>   # sets CC/CXX
pip uninstall -y pytorch3d
pip install --no-build-isolation "git+https://github.com/facebookresearch/pytorch3d.git@v0.7.9"
```

## Apple Silicon (macOS)

- **`pip install -r requirements.txt` fails on xformers / spconv / the pytorch3d wheel.** Those are CUDA builds. Use `bash scripts/setup_macos.sh`, which installs `requirements-macos.txt` instead.
- **pytorch3d build fails with `'is_arithmetic' cannot be specialized`.** Newer Apple clang rejects a specialization in torch 2.6's headers. `setup_macos.sh` passes `-Wno-invalid-specialization`. When building by hand, set `CFLAGS`/`CXXFLAGS` to that flag.
- **Segmentation fault on `import open3d` after `import torch`.** open3d 0.18.0 does this on macOS. `requirements-macos.txt` pins 0.19.0.
- **`hf: command not found`.** It comes with `huggingface_hub[cli]`, which is in both requirements files. Rerun the install.
- **`NotImplementedError: ... not currently implemented for the MPS device`.** `anything4d` sets `PYTORCH_ENABLE_MPS_FALLBACK=1` before torch loads. If your own script imports torch before `anything4d`, export the variable in the shell.
- **Out of memory.** MPS shares memory with the system. Use fewer frames (`--num-frames`, `--stride`), a smaller `--long-side`, or `--dtype fp16`.
