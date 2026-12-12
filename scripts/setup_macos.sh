#!/usr/bin/env bash
# Install 4DAnything on Apple Silicon (macOS, MPS). Run inside the conda env:
#   conda create -n 4danything python=3.11 -y && conda activate 4danything
#   bash scripts/setup_macos.sh
set -eo pipefail
cd "$(dirname "$0")/.."

if [ "$(uname -s)" != "Darwin" ]; then
  echo "This script is for macOS. On Linux + CUDA use: pip install -r requirements.txt" >&2
  exit 1
fi

git submodule update --init --recursive

# gsplat: skip the CUDA build (only its pure-Python package is used on macOS).
BUILD_NO_CUDA=1 pip install -r requirements-macos.txt

# pytorch3d has no macOS wheel: build v0.7.9 from source (CPU extension; transforms run on MPS tensors).
# -Wno-invalid-specialization: recent Apple clang rejects a std::is_arithmetic specialization in torch 2.6's headers.
if ! python -c "import pytorch3d" 2>/dev/null; then
  MACOSX_DEPLOYMENT_TARGET=11.0 CC=clang CXX=clang++ \
    CFLAGS="-Wno-invalid-specialization" CXXFLAGS="-Wno-invalid-specialization" \
    pip install --no-build-isolation "git+https://github.com/facebookresearch/pytorch3d.git@v0.7.9"
fi

pip install -e .

python - <<'PY'
import torch
print("torch", torch.__version__, "| MPS available:", torch.backends.mps.is_available())
import anything4d, pytorch3d, gsplat  # noqa: F401
print("anything4d, pytorch3d and gsplat import OK")
PY
hf version || hf --version
echo "Done. Next: hf auth login && bash scripts/download_checkpoints.sh"
