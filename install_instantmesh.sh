#!/usr/bin/env bash
# Install only what InstantMesh CLI inference needs (no Gradio demo deps).
# Run from furniture-3d-gen/:  ./install_instantmesh.sh

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

if [[ ! -d InstantMesh ]]; then
  echo "InstantMesh/ not found. Clone it first:"
  echo "  git clone https://github.com/TencentARC/InstantMesh.git"
  exit 1
fi

VENV_PY="$ROOT/venv/bin/python"
VENV_PIP="$ROOT/venv/bin/pip"
if [[ ! -x "$VENV_PY" ]]; then
  echo "venv not found at $ROOT/venv"
  exit 1
fi

echo "==> Checking GPU / PyTorch..."
"$VENV_PY" - <<'PY'
import torch
print(f"torch {torch.__version__}")
if not torch.cuda.is_available():
    raise SystemExit("CUDA is not available. InstantMesh needs an NVIDIA GPU.")
print(f"cuda {torch.version.cuda} | device: {torch.cuda.get_device_name(0)}")
PY

echo "==> Installing build helpers..."
"$VENV_PIP" install -U pip wheel ninja "setuptools>=70,<82"

echo "==> Installing InstantMesh inference deps (skipping Gradio demo stack)..."
"$VENV_PIP" install \
  "pytorch-lightning==2.1.2" \
  "diffusers==0.20.2" \
  "transformers>=4.34.1,<5.0" \
  "accelerate" \
  "torchmetrics" \
  "PyMCubes" \
  "plyfile" \
  "opencv-python-headless" \
  "xatlas" \
  "trimesh" \
  "rembg" \
  "einops" \
  "omegaconf" \
  "imageio[ffmpeg]"

echo "==> Patching diffusers for modern huggingface_hub (Python 3.14 safe)..."
"$VENV_PY" - <<'PY'
from pathlib import Path
path = Path("venv/lib/python3.14/site-packages/diffusers/utils/dynamic_modules_utils.py")
text = path.read_text()
needle = "from huggingface_hub import HfFolder, cached_download, hf_hub_download, model_info"
replacement = """from huggingface_hub import HfFolder, hf_hub_download, model_info

try:
    from huggingface_hub import cached_download
except ImportError:
    cached_download = hf_hub_download"""
if needle in text:
    path.write_text(text.replace(needle, replacement))
    print("patched diffusers cached_download shim")
elif "cached_download = hf_hub_download" in text:
    print("diffusers patch already applied")
else:
    raise SystemExit("could not find diffusers import to patch")
PY

echo "==> Ensuring CUDA 13 nvcc is available..."
"$VENV_PIP" install nvidia-cuda-nvcc
NVCC13="$(find "$ROOT/venv" -path '*/nvidia/cu13/bin/nvcc' -type f 2>/dev/null | head -1)"
if [[ -z "$NVCC13" ]]; then
  NVCC13="$(find "$ROOT/venv" -name nvcc -type f 2>/dev/null | head -1)"
fi
if [[ -z "$NVCC13" ]]; then
  echo "Could not find nvcc in venv after installing nvidia-cuda-nvcc"
  exit 1
fi
CUDA13_HOME="$(cd "$(dirname "$(dirname "$NVCC13")")" && pwd)"
echo "    Using CUDA_HOME=$CUDA13_HOME ($("$NVCC13" --version | tail -1))"

if ! "$VENV_PY" -c "import nvdiffrast.torch" 2>/dev/null; then
  echo "==> Building nvdiffrast CUDA extension (~5-15 min, looks idle while compiling)..."
  CUDA_HOME="$CUDA13_HOME" PATH="$CUDA13_HOME/bin:$PATH" \
    "$VENV_PIP" install --no-build-isolation 'git+https://github.com/NVlabs/nvdiffrast/'
else
  echo "==> nvdiffrast already installed, skipping build"
fi

echo "==> Verifying imports..."
"$VENV_PY" - <<'PY'
import nvdiffrast.torch as dr
import diffusers
import pytorch_lightning
from diffusers import DiffusionPipeline
print("nvdiffrast OK")
print("diffusers", diffusers.__version__)
print("pytorch_lightning", pytorch_lightning.__version__)
PY

echo
echo "Done. Generate with:"
echo "  ./venv/bin/python generate.py --model instantmesh --images photos/IMG_7256.jpg --width 2.4 --depth 0.7 --height 2.2 --output output/closet.glb"
