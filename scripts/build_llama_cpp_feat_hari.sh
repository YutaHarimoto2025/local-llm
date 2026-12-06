#!/usr/bin/env bash
# Build the pinned upstream llama.cpp used by the feat.hari backend.
# System CUDA stays untouched; CUDA 13.2 is used from the user directory.
set -euo pipefail

SRC="${LLAMA_SRC:-$HOME/opt/llama.cpp-feat-hari}"
COMMIT="${LLAMA_COMMIT:-845648f8a0a74c018feeb2209df046b16cb7522a}"
CUDA_ROOT="${FEAT_HARI_CUDA:-$HOME/opt/cuda-13.2/usr/local/cuda-13.2}"
BUILD="$SRC/build-feat-hari"
ARCH="${LLAMA_CUDA_ARCH:-89;120a}"

if [[ ! -x "$CUDA_ROOT/bin/nvcc" ]]; then
  echo "nvcc not found under $CUDA_ROOT" >&2
  exit 1
fi

if [[ ! -d "$SRC/.git" ]]; then
  git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "$SRC"
fi

current=$(git -C "$SRC" rev-parse HEAD)
if [[ "$current" != "$COMMIT" ]]; then
  git -C "$SRC" fetch --depth 1 origin "$COMMIT"
  git -C "$SRC" checkout --detach "$COMMIT"
fi

# The user-space CUDA 13.2 tree may lack driver headers that the system
# toolkit carries. nvml.h is driver-API stable; link it rather than editing
# the system installation.
if [[ ! -f "$CUDA_ROOT/include/nvml.h" ]]; then
  nvml=$(find /usr/local -name nvml.h -print -quit 2>/dev/null || true)
  [[ -n "$nvml" ]] && ln -sf "$nvml" "$CUDA_ROOT/include/nvml.h"
fi
if [[ ! -f "$CUDA_ROOT/include/cublas_v2.h" ]]; then
  echo "cuBLAS headers missing under $CUDA_ROOT/include" >&2
  echo "Install nvidia-cublas 13.2 into $HOME/opt/cuda-13.2/cublas and link the headers/libs." >&2
  exit 1
fi

export PATH="$CUDA_ROOT/bin:$PATH"
export CUDACXX="$CUDA_ROOT/bin/nvcc"

cmake -S "$SRC" -B "$BUILD" \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="$ARCH" \
  -DCMAKE_CUDA_COMPILER="$CUDA_ROOT/bin/nvcc" \
  -DCUDAToolkit_ROOT="$CUDA_ROOT" \
  -DCMAKE_EXE_LINKER_FLAGS="-L$CUDA_ROOT/lib64 -Wl,-rpath,$CUDA_ROOT/lib64" \
  -DCMAKE_SHARED_LINKER_FLAGS="-L$CUDA_ROOT/lib64 -Wl,-rpath,$CUDA_ROOT/lib64" \
  -DLLAMA_CURL=OFF

cmake --build "$BUILD" --target llama-server llama-cli -j "${JOBS:-$(nproc)}"

"$BUILD/bin/llama-server" --version
echo "built $COMMIT at $BUILD/bin/llama-server"
