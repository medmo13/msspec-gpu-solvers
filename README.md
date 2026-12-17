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

By exploiting a Lean-4-verified complex-symmetric optical reciprocity gauge ($\widetilde{\mathbf{M}}^{\mathsf{T}} = \widetilde{\mathbf{M}}$) together with packed lower block-column FP16/INT8 $LDL^{\mathsf{T}}$ factorization (`sym_lblock_fp16_int8`) and automatic host-streamed $\widetilde{\mathbf{M}}_{HL}$ (`stream_mhl`), partitioning angular-momentum blocks into low-$\ell$ FP16 and row-scaled high-$\ell$ INT8 representations (`lblock_fp16_int8`), or storing uniform blocked FP16 LU factors (`fp16_lu` / `fp16_lu_refined`) with optional FP64 iterative refinement, the solvers cut resident device storage to $2(1-\alpha)^2 n^2$ bytes (**$7.1\times$** less GPU memory than `fp16_lu`, **$28.5\times$** vs FP64) and reach up to $n = 64{,}614$ (`Cu(111)`, $534$ atoms, $150\;\mathrm{eV}$, equivalent to a $62.2\;\mathrm{GiB}$ FP64 matrix) on an idle $4\;\mathrm{GiB}$ GPU (`3,015 MiB` pre-run free) while harnessing Tensor-Core GEMM throughput and staying directly comparable against `cuSOLVER` and `MAGMA` baselines.

## Key Capabilities

| Solver (`MSSPEC_V2_GPU_METHOD`) | Precision & Memory Layout | Notes |
|---|---|---|
| `sym_lblock_fp16_int8` | **Reciprocity-gauged complex-symmetric ($\widetilde{\mathbf{M}}^{\mathsf{T}} = \widetilde{\mathbf{M}}$) packed lower FP16/INT8 $LDL^{\mathsf{T}}$** | Eliminates $\mathbf{A}_{LH}$ & halves $n_L^3$ work (adaptive `nb = 512/256`, adaptive Schur strips & automatic host-streamed `M_HL_i8`); resident GPU memory drops to $2(1-\alpha)^2 n^2$ bytes, fitting up to `n = 64,614` in `3,015 MiB` free VRAM (`max\|d\| <= 0.25%`, `R_P <= 1.33e-5`) |
| `sym_fp16_ldlt` | Full-matrix complex-symmetric packed lower FP16 $LDL^{\mathsf{T}}$ ($\tau_\ell = 0$) | Exact $\tau_\ell = 0$ limit (`max\|d\| <= 2.62e-3`, `1.65–2.00x` less VRAM vs `fp16_lu`) |
| `lblock_fp16_int8` | Angular-momentum partitioned $2\times 2$ block FP16 (low-$\ell$) + row-scaled INT8 (high-$\ell$) with `cuBLASLt` INT8 Tensor Core Schur updates | Cutoff controlled by `MSSPEC_V2_LBLOCK_TAU` (default `2.5e-2`) |
| `fp16_lu` / `fp16_lu_refined` | Uniform FP16-storage blocked dense LU ($4n^2$ bytes device storage) without and with FP64 iterative refinement | Aliases: `own_unrefined`, `own_refined` |
| Framework Baselines | `cusolver_refined`, `cusolver_unrefined`, `magma_refined`, `magma_unrefined`, `magma_host_refined`, `magma_host_unrefined` | Head-to-head accuracy and throughput baselines |

## Formal Verification & Dedicated Idle 4 GiB RTX A500 Benchmarks

- **Machine-Checked Lean 4 Proofs (`proofs/`):** [`ReciprocityGaugeProof.lean`](proofs/ReciprocityGaugeProof.lean) proves the complex-symmetric optical reciprocity gauge ($\widetilde{\mathbf{M}}^{\mathsf{T}} = \widetilde{\mathbf{M}}$), Schur-complement symmetry preservation, strict resident storage savings, exact streamed column-block Schur evaluation (`schur_colblock_exact`), and $2(1-\alpha)^2 n^2$ streamed GPU storage reduction (`streamed_sym_gpu_storage_strictly_less`, $\ge 7\times$ reduction vs `fp16_lu` for $\alpha \ge 0.47$), while [`SchurNeumannCertificateProof.lean`](proofs/SchurNeumannCertificateProof.lean) proves the $O(\tau^2)$ Schur–Neumann error bound and quadratic sub-$1\%$ diffraction observable certificate ($\varepsilon_{\mathrm{amp}} \le 0.0049 \Rightarrow 2\varepsilon + \varepsilon^2 < 1\%$), both with `0 sorry`.
- **Dedicated Idle 4 GiB RTX A500 Results (`20` OpenBLAS threads, `3,015 MiB` free VRAM before solver allocation):**
  - **20.9K–28.4K Surface & Deep-Buried (`d = 4–5`, polar & stereographic):** `sym_lblock_fp16_int8` lowers solver $\Delta\mathrm{VRAM}$ to `586–1,140 MiB` (`2.35–2.55x` less than `lblock_fp16_int8`, `2.92–3.44x` less than `fp16_lu`), cuts factorization + solve time to `0.862–2.247 s` (`1.22–1.37x` faster than `lblock_fp16_int8`, `2.58–3.91x` faster than optimized `fp16_lu`), and reaches `41.9x–77.2x` whole-process speed-up on large surface clusters (`71.5x–183.6x` on deep-buried emitters) vs multithreaded FP64 CPU.
  - **Extended 4 GiB Ceiling Maxima (`stream_mhl` + adaptive `nb = 512/256`):** Passes `n = 64,614` (`Cu(111)`, `534` atoms, `150 eV`, `R = 14.0 A`, `2,586 MiB` $\Delta\mathrm{VRAM}$, `14.35 s` LU / `36.21 s` wall), `n = 59,123` (`W(110)`, `420` atoms, `13.18 s` LU), `n = 58,867` (`Si(001)` `150 eV`, `562` atoms, `14.59 s` LU), and `n = 49,838` (`Si(001)` `300 eV`, `281` atoms, `10.28 s` LU).
  - **50–300 eV Accuracy (`13` clusters):** `max|d| <= 2.50e-3` (`0.25%`) and 1D Pendry $R_P \le 1.33\times 10^{-5}$.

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
  author  = {Benaissa, Mohammed},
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
