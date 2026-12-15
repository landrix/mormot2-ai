#!/usr/bin/env bash
# LandrixAI - compiles tools/cuda/*.cu to PTX and writes them as Pascal
# constants into src/infer/mormot.ai.infer.cuda.ptx.inc (checked in: the build
# and the run time need no CUDA compiler; the driver compiles the PTX for its
# GPU when the module is loaded)
# - needs nvcc of CUDA 13.4.92, without root from NVIDIA's wheel:
#     python3 -m venv ~/.venvs/cuda && ~/.venvs/cuda/bin/pip install nvidia-cuda-nvcc==13.4.92
#   (any platform: PTX is the same; NVCC=<path> to use another one)
# - target compute_75 (Turing and newer), mma.cu also compute_80 (Ampere and
#   newer); the PTX of CUDA 13.4 (ISA 9.4) needs a driver for CUDA 13.4 or
#   newer (PTX is excluded from the minor version compatibility of CUDA 13)
set -eu
cd "$(dirname "$0")"
NVCC=${NVCC:-$(command -v nvcc || echo ~/.venvs/cuda/lib/python3.12/site-packages/nvidia/cu13/bin/nvcc)}
"$NVCC" --version | grep -q 'release 13.4, V13.4.92' ||
  { echo "nvcc 13.4.92 expected: $("$NVCC" --version | tail -1)"; exit 1; }
OUT=../../src/infer/mormot.ai.infer.cuda.ptx.inc
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
ARGS=()
# one module: file, target, name of the constant
ptx() {
  "$NVCC" -ptx -arch="$2" -O3 -o "$TMP/$3.ptx" "$1" > "$TMP/$3.log" 2>&1 ||
    { cat "$TMP/$3.log"; exit 1; }
  ARGS+=("$3=$TMP/$3.ptx")
}
for f in *.cu; do
  n=${f%.cu}
  ptx "$f" compute_75 "PTX_$(echo "$n" | tr a-z A-Z)"
done
# mma.cu once more for compute_80 (mma.sync m16n8k16), loaded on devices of
# compute capability 8 or newer (TInferCudaBackend)
ptx mma.cu compute_80 PTX_MMA80
python3 ptx2pas.py "$OUT" "${ARGS[@]}"
echo "written: $OUT (${#ARGS[@]} modules)"
