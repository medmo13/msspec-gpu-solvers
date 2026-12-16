<p align="center">
  <img src="docs/assets/msspec-gpu-solvers_banner.svg" alt="MSSPEC GPU SOLVERS" width="100%"/>
</p>

<p align="center">
[![Documentation](https://img.shields.io/badge/Docs-MkDocs_Material-indigo?logo=materialformkdocs)](https://medmo13.github.io/msspec-gpu-solvers/)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24426079-blue)](https://doi.org/10.5281/zenodo.24426079)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)
[![cuBLASLt + cuSOLVER](https://img.shields.io/badge/CUDA-cuBLASLt%20%7C%20cuSOLVER-76B900?logo=nvidia)](docs/methods.md)
</p>

<p align="center"><strong>[Documentation Site](https://medmo13.github.io/msspec-gpu-solvers/) · [GitHub Wiki](https://github.com/medmo13/msspec-gpu-solvers/wiki) · [Installation](#installation) · [Quickstart](#quickstart) · [Verification](#verification) · [Citation](#citation)</strong></p>

---

## Overview

`msspec-gpu-solvers` implements mixed-precision GPU dense linear solvers for the multiple-scattering matrix-inversion step $(\mathbf{I} - \mathbf{G}\mathbf{T})\mathbf{X} = \mathbf{B}$ in `MsSpec` photoelectron diffraction calculations.

By partitioning angular-momentum blocks into low-$\ell$ FP16 and row-scaled high-$\ell$ INT8 representations (`lblock_fp16_int8`), or storing uniform blocked FP16 LU factors (`fp16_lu` / `fp16_lu_refined`) with optional FP64 iterative refinement, the solvers cut device memory footprint up to $4\times$ while harnessing Tensor-Core GEMM throughput and remaining directly comparable against `cuSOLVER` and `MAGMA` baselines.

## Key Capabilities

| Solver (`MSSPEC_V2_GPU_METHOD`) | Precision & Memory Layout | Notes |
|---|---|---|
| `lblock_fp16_int8` | Angular-momentum partitioned $2\times 2$ block FP16 (low-$\ell$) + row-scaled INT8 (high-$\ell$) with `cuBLASLt` INT8 Tensor Core Schur updates | Cutoff controlled by `MSSPEC_V2_LBLOCK_TAU` (default `2.5e-2`) |
| `fp16_lu` / `fp16_lu_refined` | Uniform FP16-storage blocked dense LU ($4n^2$ bytes device storage) without and with FP64 iterative refinement | Aliases: `own_unrefined`, `own_refined` |
| Framework Baselines | `cusolver_refined`, `cusolver_unrefined`, `magma_refined`, `magma_unrefined`, `magma_host_refined`, `magma_host_unrefined` | Head-to-head accuracy and throughput baselines |

## Installation

Apply the hook patch to an unmodified GPL-3.0 `MsSpec` checkout and build using `scripts/build_msspec_gpu.sh` (see [`HOWTO.md`](HOWTO.md)):

```bash
# With CUDA + MAGMA
CUDA_HOME=/usr/local/cuda MAGMA_ROOT=/opt/magma       scripts/build_msspec_gpu.sh /path/to/msspec_reference /path/to/msspec_gpu

# CUDA-only build (NO_MAGMA=1 keeps lblock_fp16_int8, fp16_lu*, and cusolver_*)
NO_MAGMA=1 GPU_NVCC_FLAGS="-arch=native -O3 -Xcompiler=-fPIC"       CUDA_HOME=/usr/local/cuda scripts/build_msspec_gpu.sh /path/to/msspec_reference /path/to/msspec_gpu
```

## Quickstart

Run the smoke comparison on a copper (111) polar scan (`n = 1210`, 10 atoms, `150 eV`):

```bash
export MSSPEC_STOCK_ROOT=/path/to/msspec_reference
export MSSPEC_GPU_ROOT=/path/to/msspec_gpu
CASE=cases/polar/copper_hkl_111_radius_3A_energy_150eV_depth_1_scan_polar_step_1deg.json

mkdir -p .work/smoke
PYTHONPATH="$MSSPEC_STOCK_ROOT/msspec_python3/src"       python3 -B src/run/run_case.py "$CASE" .work/smoke/reference

for M in lblock_fp16_int8 fp16_lu fp16_lu_refined; do
  PYTHONPATH="$MSSPEC_GPU_ROOT/msspec_python3/src" MSSPEC_V2_GPU_METHOD="$M"         python3 -B src/run/run_case.py "$CASE" ".work/smoke/$M"
done
```

## Verification

```bash
python3 examples/benchmark_compare.py --suite quick
```

The repository ships 60 surface cases (`cases/polar/`, `cases/stereographic/`), 4 deep buried-emitter cases (`cases/buried/`), `examples/cases_16gb/`, and `cases/manifest.csv`.

## Documentation

- **[Documentation Site](https://medmo13.github.io/msspec-gpu-solvers/)** — Architecture, block FP16/INT8 formulation, and cross-GPU guides
- **[HOWTO.md](HOWTO.md)** — Detailed build flags, `NO_MAGMA=1`, and troubleshooting
- **[GitHub Wiki](https://github.com/medmo13/msspec-gpu-solvers/wiki)** — Quick-reference guide

## Citation

```bibtex
@software{benaissa2026msspec_gpu_solvers,
  author  = {Benaissa, Mohammed and Hatada, Keisuke and S{\'e}billeau, Didier},
  title   = {{msspec-gpu-solvers}: GPU solvers for the MsSpec matrix-inversion step},
  year    = {2026},
  version = {2.0.0},
  doi     = {10.5281/zenodo.24426079},
  url     = {https://github.com/medmo13/msspec-gpu-solvers},
  license = {GPL-3.0}
}
```

## License

Distributed under the **GNU General Public License v3.0** (`GPL-3.0`). See [LICENSE](LICENSE).
