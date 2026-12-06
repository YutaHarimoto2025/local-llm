#!/usr/bin/env bash
# Build YASAKANI 0.6.6 for this machine and prepare the on-demand server.
# Everything is user-local: no sudo, no change to the system CUDA 12.4.
# Re-runnable; each step is skipped when its artefact already exists.
set -euo pipefail

YAS_TAG="v0.6.6"
CUDA_VER="13.2"
CUDA_PREFIX="${HOME}/opt/cuda-${CUDA_VER}"
YAS_SRC="${HOME}/opt/yasakani-0.6.6"
MODEL_DIR="${HOME}/models/qwen4-yasakani"
REPO_DIR="${HOME}/workspace/local-llm"
DEB_BASE="https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64"
DEBS=(
  cuda-nvcc-13-2_13.2.78-1_amd64.deb
  cuda-crt-13-2_13.2.78-1_amd64.deb
  libnvvm-13-2_13.2.78-1_amd64.deb
  cuda-cudart-13-2_13.2.75-1_amd64.deb
  cuda-cudart-dev-13-2_13.2.75-1_amd64.deb
  cuda-cccl-13-2_13.2.75-1_amd64.deb
  cuda-driver-dev-13-2_13.2.75-1_amd64.deb
  cuda-nvrtc-13-2_13.2.78-1_amd64.deb
  cuda-nvrtc-dev-13-2_13.2.78-1_amd64.deb
)

# 1. CUDA Toolkit 13.2 next to the system one (sm_120 needs 13.x).
if [ ! -x "${CUDA_PREFIX}/usr/local/cuda-13.2/bin/nvcc" ]; then
  mkdir -p "${CUDA_PREFIX}" /tmp/yasakani-cuda-debs
  cd /tmp/yasakani-cuda-debs
  for deb in "${DEBS[@]}"; do
    [ -f "${deb}" ] || curl -sSLO "${DEB_BASE}/${deb}"
    dpkg-deb -x "${deb}" "${CUDA_PREFIX}/"
  done
fi
CUDA_HOME="${CUDA_PREFIX}/usr/local/cuda-13.2"

# 2. Source at the released tag, built for RTX 40 and RTX 50.
if [ ! -f "${YAS_SRC}/build/bin/libyskn_qwen4.so" ]; then
  git clone --depth 1 --branch "${YAS_TAG}" https://github.com/yasakani-dev/yasakani.git "${YAS_SRC}.tmp"
  mv "${YAS_SRC}.tmp" "${YAS_SRC}"
  cmake -S "${YAS_SRC}" -B "${YAS_SRC}/build" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_COMPILER="${CUDA_HOME}/bin/nvcc" -DCUDAToolkit_ROOT="${CUDA_HOME}" \
    -DCMAKE_CUDA_ARCHITECTURES="89-real;120a" -DYSKN_Q4_CUDA_ARCHITECTURES="89-real;120a" \
    -DYSKN_WITH_QWEN4=ON
  cmake --build "${YAS_SRC}/build" -j "$(nproc)"
fi
git -C "${YAS_SRC}" rev-parse HEAD > "${YAS_SRC}/COMMIT_SHA.txt" 2>/dev/null || true

# 3. Python package in its own venv.
if [ ! -x "${YAS_SRC}/.venv/bin/yasakani" ]; then
  uv venv "${YAS_SRC}/.venv" --python 3.13
  uv pip install --python "${YAS_SRC}/.venv/bin/python" "${YAS_SRC}/python" huggingface_hub
fi

# 4. Model: Speed-Light 12GB v2 is the only tier that fits a 16 GB card with
#    a 512K context. PLE4 (10.56 GB) keeps pinned host RAM at 9.83 GiB.
if [ ! -f "${MODEL_DIR}/qwen4.ple4" ]; then
  "${YAS_SRC}/.venv/bin/hf" download yasakani-dev/Qwen4-35B-A3B-YASAKANI \
    --local-dir "${MODEL_DIR}" \
    --include 'qwen4-35b-a3b-speed-light-12gb-v2.yskn' --include 'qwen4.ple4' \
    --include 'q4_dflash2_q8.yskn' --include 'qwen4_vision_q8.yskn' \
    --include '*.json' --include '*.py' --include 'tiktoken.model'
fi
"${YAS_SRC}/.venv/bin/yasakani" verify --model-dir "${MODEL_DIR}"

# 5. systemd user unit (started and stopped by gpu-rm on demand).
mkdir -p "${HOME}/.config/systemd/user" "${HOME}/.cache"
install -m 644 "${REPO_DIR}/configs/systemd/yasakani-serve.service" \
  "${HOME}/.config/systemd/user/yasakani-serve.service"
systemctl --user daemon-reload

echo "done: ${YAS_SRC}/build/bin/libyskn_qwen4.so, model in ${MODEL_DIR}"
