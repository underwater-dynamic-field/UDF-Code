#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 1 ]]; then
    printf 'Usage: CUDA_HOME=/path/to/cuda-11.8 %s /path/to/python3.7-venv/bin/python\n' "$0" >&2
    exit 2
fi

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
python=$1
: "${CUDA_HOME:?Set CUDA_HOME to a CUDA 11.8 toolkit with nvcc.}"
export PATH="$CUDA_HOME/bin:$PATH"
export TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-8.6+PTX}
export MAX_JOBS=${MAX_JOBS:-2}

"$python" - <<'PY'
import sys
if sys.version_info[:2] != (3, 7) or sys.prefix == sys.base_prefix:
    raise SystemExit('Use a dedicated Python 3.7 virtual environment.')
PY
"$CUDA_HOME/bin/nvcc" --version

pip=("$python" -m pip install --no-cache-dir --disable-pip-version-check)
"${pip[@]}" --index-url https://pypi.org/simple pip==24.0 setuptools==68.0.0 wheel==0.38.4
"${pip[@]}" --index-url https://download.pytorch.org/whl/cu117 --no-deps torch==1.13.1+cu117 torchvision==0.14.1+cu117
"${pip[@]}" --index-url https://pypi.org/simple -r "$root/requirements.txt"
# Install MMCV after the headless OpenCV wheel is available to its setup script.
"${pip[@]}" --index-url https://pypi.org/simple --no-build-isolation mmcv==1.6.0
# UDF uses the Torch MLP and spherical harmonic encoder from this package.
"${pip[@]}" --index-url https://pypi.org/simple --no-deps nerfstudio==0.2.2

for component in depth-diff-gaussian-rasterization simple-knn watersplatting; do
    "${pip[@]}" --no-deps --no-build-isolation "$root/submodules/$component"
done
