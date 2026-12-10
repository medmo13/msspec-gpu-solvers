# msspec-gpu-solvers

Mixed-precision GPU solvers for the dense multiple-scattering linear system
in photoelectron diffraction calculations with MsSpec.

The repository provides:

- **`lblock_fp16_int8`** — angular-momentum-partitioned $2\times 2$ block
  FP16/INT8 dense LU solver (`src/solver/lblock_lu.cuh`), which stores low-$\ell$
  channels in FP16 and high-$\ell$ channels in row-scaled INT8 with cuBLASLt
  INT8 Tensor Core Schur-complement updates (controlled by
  `MSSPEC_V2_LBLOCK_TAU`, default `2.5e-2`).
- **`fp16_lu`** and **`fp16_lu_refined`** — uniform FP16-storage blocked dense
  LU solver (`src/solver/half_lu.cuh`, $4n^2$ bytes in device memory) without
  and with FP64 iterative refinement (backward-compatible aliases:
  `own_unrefined` and `own_refined`).
- **Framework baselines** — `cusolver_refined`, `cusolver_unrefined`,
  `magma_refined`, `magma_unrefined`, `magma_host_refined`, and
  `magma_host_unrefined` for head-to-head benchmarking.

## Folder map

- `src/solver/` — GPU solver source (`msspec_v2_gpu.cu`, `half_lu.cuh`,
  `lblock_lu.cuh`).
- `patches/` — `msspec_gpu.patch`, the source patch for unmodified MsSpec that
  adds the GPU solver hook.
- `scripts/` — `build_msspec_gpu.sh`, which patches and builds MsSpec with the
  GPU solver.
- `drivers/` — Python benchmark drivers (importing helpers from `src/` and
  reading case JSON files from `cases/`).
- `src/` — run helpers (`src/run/run_case.py`), cluster/case generators,
  accuracy checks, and plotting scripts.
- `cases/` — 60 surface benchmark case definitions (JSON), 4 deep buried-emitter cases (`cases/buried/`), and manifests (CSV).
- `examples/` — turnkey cross-GPU benchmark & comparison runner (`examples/benchmark_compare.py`), 16 GB stress cases (`examples/cases_16gb/`), RTX A500 baseline (`examples/rtx_a500_baseline.json`), and quickstart guide (`examples/README.md`).
- [`HOWTO.md`](HOWTO.md) — step-by-step installation, compilation (`NO_MAGMA=1` / Blackwell `sm_120` / MAGMA), and running guide.
- `LICENSE` — GNU General Public License v3.0.

## Apply the MsSpec patch

MsSpec itself is not included. Obtain MsSpec from its own repository (GPL-3.0),
then apply the patch in the root of that checkout:

    cd /path/to/msspec_checkout
    patch -p1 < /path/to/msspec-gpu-solvers/patches/msspec_gpu.patch

The patch modifies only source files (`.f`, `.f90`, `.py`, `.c`, `.cu`, `.h`,
`.mk`, `Makefile`, `meson.build`). Build outputs are not included.

## Build and run

For a complete walkthrough (prerequisites, GPU architecture flags, `NO_MAGMA=1`, running your own MsSpec scripts, and troubleshooting), see **[`HOWTO.md`](HOWTO.md)**.

Build a GPU-enabled MsSpec tree from an unmodified MsSpec checkout. The script
copies the checkout, applies `patches/msspec_gpu.patch`, points the copied
Makefile at this repository's `src/solver/{msspec_v2_gpu.cu,half_lu.cuh,lblock_lu.cuh}`
and at `nvcc`, and builds the `phagen` and `spec` Fortran modules (linking
`-lcudart -lcublas -lcublasLt -lcusolver -lmagma` with `-O3`):

    CUDA_HOME=/usr/local/cuda MAGMA_ROOT=/opt/magma \
      scripts/build_msspec_gpu.sh /path/to/msspec_reference /path/to/msspec_gpu

To build **without MAGMA** (CUDA only; keeps `lblock_fp16_int8`, `fp16_lu`, `fp16_lu_refined`, and `cusolver_*`), pass `NO_MAGMA=1`. On Blackwell (`RTX 5070 Ti` / `5080`, `sm_120`) or other GPUs, override `GPU_NVCC_FLAGS`:

    NO_MAGMA=1 GPU_NVCC_FLAGS="-arch=sm_120 -O3 -Xcompiler=-fPIC" \
      CUDA_HOME=/usr/local/cuda scripts/build_msspec_gpu.sh /path/to/msspec_reference /path/to/msspec_gpu

(If `nvcc` is installed under `/usr/bin/nvcc`, set `CUDA_HOME=/usr`. Passing `-arch=native` also auto-detects the local GPU.)

### Solver selection and environment variables

Select the GPU solver via `MSSPEC_V2_GPU_METHOD`:

- `lblock_fp16_int8` — angular-momentum-partitioned FP16/INT8 dense LU
  (optional `MSSPEC_V2_LBLOCK_TAU`, default `2.5e-2`; setting `0` disables
  partitioning and falls back to uniform FP16 storage).
- `fp16_lu` (alias `own_unrefined`) — uniform FP16-storage dense LU without
  refinement.
- `fp16_lu_refined` (alias `own_refined`) — uniform FP16-storage dense LU with
  FP64 iterative refinement.
- `cusolver_refined`, `cusolver_unrefined`, `magma_refined`, `magma_unrefined`,
  `magma_host_refined`, `magma_host_unrefined` — cuSOLVER and MAGMA baselines.

The drivers in `drivers/` read their paths from `drivers/paths.py`:

- `MSSPEC_STOCK_ROOT` — folder containing `msspec_python3/` for unmodified
  reference MsSpec.
- `MSSPEC_GPU_ROOT` — folder containing `msspec_python3/` for patched and built
  GPU MsSpec.
- `MSSPEC_GPU_LIB` — built GPU-enabled Fortran module (default:
  `$MSSPEC_GPU_ROOT/msspec_python3/src/msspec/spec/fortran/_phd_mi_noso_nosp_nosym.so`).
- `RESULTS_DIR` — output directory for new runs (default: `results/runs`).
- `CASES_DIR` — case definitions directory (default: `cases`).
- `WORK_DIR` — temporary directory (default: `.work`, git-ignored). Set
  `TMPDIR` to the same folder; the drivers exit if they differ.
- `CUDA_HOME`, `MAGMA_ROOT` — used by `scripts/build_msspec_gpu.sh`.

## Examples and smoke test

For a turnkey cross-GPU benchmark and direct side-by-side comparison against the reference RTX A500 (4 GiB) + Core i7-13700H machine (including deep buried emitters and 16 GB stress cases), see [`examples/README.md`](examples/README.md) and run:

    python3 examples/benchmark_compare.py --suite quick

- `cases/polar/` — 30 polar-scan cases (JSON) for copper (111), silicon (001),
  and tungsten (110).
- `cases/stereographic/` — 30 stereographic-scan cases for the same three
  materials.
- `cases/manifest.csv` — manifest of all 60 cases (orientation, energy, radius,
  atom count, matrix order `n`, scan type, angular count, FP64 memory).
- `cases/probe_grid.csv` — cluster probe grid (101 rows).

Smoke test on a copper (111) polar scan (`n = 1210`, 10 atoms, `R = 3 Å`,
`150 eV`), comparing the FP64 CPU reference against `lblock_fp16_int8`,
`fp16_lu`, and `fp16_lu_refined`:

    export MSSPEC_STOCK_ROOT=/path/to/msspec_reference
    export MSSPEC_GPU_ROOT=/path/to/msspec_gpu
    CASE=cases/polar/copper_hkl_111_radius_3A_energy_150eV_depth_1_scan_polar_step_1deg.json
    mkdir -p .work/smoke
    PYTHONPATH="$MSSPEC_STOCK_ROOT/msspec_python3/src" \
      python3 -B src/run/run_case.py "$CASE" .work/smoke/reference
    for M in lblock_fp16_int8 fp16_lu fp16_lu_refined; do
      PYTHONPATH="$MSSPEC_GPU_ROOT/msspec_python3/src" MSSPEC_V2_GPU_METHOD="$M" \
        python3 -B src/run/run_case.py "$CASE" ".work/smoke/$M"
    done

## Requirements (not included)

- NVIDIA CUDA toolkit (12.x recommended) with cuBLAS, **cuBLASLt**
  (`-lcublasLt`), and cuSOLVER, plus an Ampere or newer GPU (`sm_86` default).
- MAGMA (with device and host interfaces).
- MsSpec (GPL-3.0), patched with `patches/msspec_gpu.patch`.

## Citation

If you use this software, please cite `CITATION.cff` and the associated
article:

- *Mixed-precision GPU solution of the dense multiple-scattering linear system
  in photoelectron diffraction calculations with MsSpec*, M. Benaissa, K. Hatada,
  and D. Sébilleau.
- Software archive (all versions, always resolves to latest):
  [10.5281/zenodo.24426079](https://doi.org/10.5281/zenodo.24426079).

## Licence

GNU General Public License v3.0. See `LICENSE`.
