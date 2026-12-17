#!/usr/bin/env bash
# Build a GPU-enabled MsSpec tree (the MSSPEC_GPU_ROOT of the drivers) from an unmodified MsSpec checkout.
#
# usage: CUDA_HOME=/usr/local/cuda [MAGMA_ROOT=/opt/magma] [NO_MAGMA=1] scripts/build_msspec_gpu.sh <msspec_root> <gpu_root_out>
#   <msspec_root>   folder that contains msspec_python3/ (unmodified MsSpec). It is copied, never changed.
#   <gpu_root_out>  new folder; must not exist yet.
#   CUDA_HOME       CUDA toolkit folder (must contain bin/nvcc). Required.
#   MAGMA_ROOT      MAGMA folder (include/, lib/). Optional; if unset, the system MAGMA is used.
#   NO_MAGMA=1      Build without MAGMA (disables magma_* comparison baselines; keeps
#                   lblock_fp16_int8, fp16_lu, fp16_lu_refined, and cusolver_* solvers).
#
# Steps: copy the MsSpec tree; apply patches/msspec_gpu.patch (-p1); point the copied spec Makefile at this
# repository's src/solver/{msspec_v2_gpu.cu,half_lu.cuh,lblock_lu.cuh} and at nvcc; build the phagen and spec
# Fortran modules with "make all" with PYTHON=python3 NO_VENV=1. The GPU solver is one object (msspec_v2_gpu.o)
# linked with -lcudart -lcublas -lcublasLt -lcusolver [-lmagma] into _phd_mi_noso_nosp_nosym.so.
# Default compile flags: nvcc -arch=sm_86 -O3 -Xcompiler=-fPIC
# Override GPU_NVCC_FLAGS for other GPUs, e.g.:
#   RTX 5070 Ti / Blackwell (CUDA 12.8+/13.x): GPU_NVCC_FLAGS="-arch=sm_120 -O3 -Xcompiler=-fPIC"
#   Auto-detect local GPU:                   GPU_NVCC_FLAGS="-arch=native -O3 -Xcompiler=-fPIC"
set -euo pipefail

if [ "$#" -ne 2 ]; then
    echo "usage: CUDA_HOME=... [MAGMA_ROOT=...] $0 <msspec_root> <gpu_root_out>" >&2
    exit 2
fi
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MSSPEC_ORIG="$(cd "$1" && pwd)"
OUT="$2"
[ -d "$MSSPEC_ORIG/msspec_python3/src" ] || { echo "error: $MSSPEC_ORIG has no msspec_python3/src" >&2; exit 1; }
[ ! -e "$OUT" ] || { echo "error: $OUT already exists" >&2; exit 1; }
: "${CUDA_HOME:?error: set CUDA_HOME to the CUDA toolkit folder (it must contain bin/nvcc)}"
NVCC="$CUDA_HOME/bin/nvcc"
[ -x "$NVCC" ] || { echo "error: nvcc not found at $NVCC" >&2; exit 1; }

GPU_NVCC_FLAGS="${GPU_NVCC_FLAGS:--arch=sm_86 -O3 -Xcompiler=-fPIC}"
MAGMA_LINK_FLAGS="-L$CUDA_HOME/lib64"
if [ "${NO_MAGMA:-0}" = "1" ]; then
    GPU_NVCC_FLAGS="$GPU_NVCC_FLAGS -DMSSPEC_NO_MAGMA"
elif [ -n "${MAGMA_ROOT:-}" ]; then
    GPU_NVCC_FLAGS="$GPU_NVCC_FLAGS -I$MAGMA_ROOT/include"
    MAGMA_LINK_FLAGS="$MAGMA_LINK_FLAGS -L$MAGMA_ROOT/lib"
fi
# make reads these from the environment (the copied .mk uses $(NVCC), $(GPU_NVCC_FLAGS), $(MAGMA_LINK_FLAGS)).
export NVCC GPU_NVCC_FLAGS MAGMA_LINK_FLAGS

echo "[1/5] copy MsSpec tree -> $OUT"
cp -a "$MSSPEC_ORIG" "$OUT"

echo "[2/5] apply patches/msspec_gpu.patch"
patch -p1 -d "$OUT" < "$REPO/patches/msspec_gpu.patch"

F_PHAGEN="$OUT/msspec_python3/src/msspec/phagen/fortran"
F_SPEC="$OUT/msspec_python3/src/msspec/spec/fortran"
MK="$F_SPEC/phd_mi_noso_nosp_nosym.mk"

echo "[2b/5] install fast PHAGEN (OpenMP + CUDA Smart Auto)"
cp "$REPO/patches/fast_phagen/phagen_fast.cpp" "$F_PHAGEN/"
cp "$REPO/patches/fast_phagen/phagen_gpu_api.h" "$F_PHAGEN/"
cp "$REPO/patches/fast_phagen/phagen_gpu_stub.cpp" "$F_PHAGEN/"
cp "$REPO/patches/fast_phagen/Makefile" "$F_PHAGEN/"
mkdir -p "$F_PHAGEN/gpu"
cp "$REPO/patches/fast_phagen/gpu/phagen_gpu.cu" "$F_PHAGEN/gpu/"
patch -p1 -d "$OUT" < "$REPO/patches/fast_phagen/phagen_scf_hook.patch"

echo "[3/5] point the copied spec Makefile at this repository and at nvcc"
sed -i \
    -e "s|\.\./\.\./\.\./\.\./\.\./\.\./src/solver/|$REPO/src/solver/|g" \
    -e 's|/usr/bin/nvcc -arch=sm_86 -O3 -Xcompiler=-fPIC -c \$< -o \$@|$(NVCC) $(GPU_NVCC_FLAGS) -c $< -o $@|' \
    -e 's|^EXTRA_LINK_FLAGS = -lcudart|EXTRA_LINK_FLAGS = $(MAGMA_LINK_FLAGS) -lcudart|' \
    "$MK"
if [ "${NO_MAGMA:-0}" = "1" ]; then
    sed -i \
        -e 's/ -lmagma//g' \
        -e 's|^EXTRA_LDFLAGS = -Wl,--no-as-needed|EXTRA_LDFLAGS = -Wl,--no-as-needed -lstdc++|' \
        "$MK"
fi
for pattern in \
    "$REPO/src/solver/msspec_v2_gpu.cu" \
    "$REPO/src/solver/half_lu.cuh" \
    "$REPO/src/solver/lblock_lu.cuh" \
    "$REPO/src/solver/sym_lblock_lu.cuh" \
    '$(NVCC) $(GPU_NVCC_FLAGS) -c' \
    '-lcublasLt' \
    '$(MAGMA_LINK_FLAGS) -lcudart'; do
    grep -qF -- "$pattern" "$MK" || { echo "error: $MK does not contain: $pattern" >&2; exit 1; }
done

echo "[4/5] build phagen and spec Fortran modules (make all)"
make -C "$F_PHAGEN" all PYTHON=python3 NO_VENV=1 CUDA=1 NVCC="$NVCC" CUDA_LIBDIR="$CUDA_HOME/lib64" BUILDDIR="$F_PHAGEN/build" VERBOSE=1
make -C "$F_SPEC" all PYTHON=python3 NO_VENV=1 BUILDDIR="$F_SPEC/build" VERBOSE=1

echo "[5/5] check the GPU solver symbols in the module"
SO="$F_SPEC/_phd_mi_noso_nosp_nosym.so"
[ -f "$SO" ] || { echo "error: $SO was not built" >&2; exit 1; }
nm -D --defined-only "$SO" | grep -q ' msspec_v2_gpu_solve_$' || { echo "error: msspec_v2_gpu_solve_ missing in $SO" >&2; exit 1; }
echo "built: $OUT"
echo "use: export MSSPEC_GPU_ROOT=$OUT"
echo "     export MSSPEC_GPU_LIB=$SO"
