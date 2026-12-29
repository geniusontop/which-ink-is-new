#!/usr/bin/env bash
# Optional reproduction of the CPU comparison using a separate working directory.
set -euo pipefail
cd "$(dirname "$0")/.."
work="${SLD_WORK:-$(mktemp -d)}"
mkdir -p "$work"
work="$(cd "$work" && pwd)"
echo "External SLDvec files will be kept in $work"
commit=250f4373f076cbc4697111c7f6169f23158d3bd9
export CUDA_VISIBLE_DEVICES='' PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
export PYTHONPATH="$work/lib:$work/sld/src:$PWD:$PWD/.local:${PYTHONPATH:-}"
python3 -c 'import torch, pybind11, numpy, scipy, networkx, yaml, cv2; print(torch.__version__)'
if [[ ! -d "$work/sld" ]]; then
    git init -q "$work/sld"
    git -C "$work/sld" fetch --depth 1 https://github.com/tanguymagne/SLD-Vectorization.git "$commit"
    git -C "$work/sld" checkout -q --detach FETCH_HEAD
fi
test "$(git -C "$work/sld" rev-parse HEAD)" = "$commit"
git -C "$work/sld" diff --exit-code HEAD
if [[ ! -d "$work/lib/torchvision" ]]; then
    python3 -m pip install --no-deps --no-cache-dir --target "$work/lib" \
        torchvision==0.27.0 timm==1.0.22 safetensors==0.6.2 huggingface-hub==0.35.3 \
        pillow==11.3.0 scikit-image==0.25.2 numba==0.61.2 llvmlite==0.44.0 \
        svgwrite==1.4.3 potracer==0.0.4 tifffile==2025.5.10 lazy-loader==0.4 \
        imageio==2.37.0 tqdm==4.67.1
fi
(cd "$work/sld" && bash build.sh)
weights="$work/sld/src/SLDvec/assets/model.pth"
if [[ ! -f "$weights" ]]; then
    curl -fL --retry 3 https://igl.ethz.ch/projects/sld-vectorization/model.pth -o "$weights.download"
    mv "$weights.download" "$weights"
fi
echo "0f92225feadbc2ed0051b476b19ea39632c39e2926b5cf0740a085a8e69add0d  $weights" | sha256sum -c -
make build
if [[ "${1:-}" == "--screened" ]]; then
    python3 -m audit.sld
    exit
fi
python3 -m stress.sld_transfer
python3 -m stress.sld_stats
