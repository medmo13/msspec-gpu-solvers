<p align="center"><img src="assets/msspec-gpu-solvers_banner.svg" alt="MsSpec GPU Solvers" width="100%"/></p>

# MsSpec GPU Solvers

`msspec-gpu-solvers` provides mixed-precision FP16 and INT8 CUDA dense LU linear solvers for the multiple-scattering matrix-inversion step in `MsSpec`.

## Repository Layout

- `src/solver/`: CUDA implementations (`msspec_v2_gpu.cu`, `half_lu.cuh`, `lblock_lu.cuh`).
- `patches/msspec_gpu.patch`: Source patch integrating GPU solver selection into unmodified `MsSpec`.
- `scripts/build_msspec_gpu.sh`: Automated patch-and-build script (`CUDA` + optional `MAGMA`).
- `cases/`, `drivers/`, `examples/`: 64 benchmark cases, accuracy scripts, and `examples/benchmark_compare.py`.
