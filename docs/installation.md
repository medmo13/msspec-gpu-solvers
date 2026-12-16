# Installation

## Prerequisites

- NVIDIA CUDA toolkit (`12.x` recommended) with `cuBLAS`, `cuBLASLt`, and `cuSOLVER`
- Unmodified GPL-3.0 `MsSpec` checkout
- Optional `MAGMA` installation for `magma_*` baselines

## Building

=== "With MAGMA"

    ```bash
    CUDA_HOME=/usr/local/cuda MAGMA_ROOT=/opt/magma               scripts/build_msspec_gpu.sh /path/to/msspec_reference /path/to/msspec_gpu
    ```

=== "CUDA Only (`NO_MAGMA=1`)"

    ```bash
    NO_MAGMA=1 GPU_NVCC_FLAGS="-arch=native -O3 -Xcompiler=-fPIC"               CUDA_HOME=/usr/local/cuda               scripts/build_msspec_gpu.sh /path/to/msspec_reference /path/to/msspec_gpu
    ```
