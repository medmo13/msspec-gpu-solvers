# How To: Step-by-Step Compilation and Running Guide

This guide walks through installing prerequisites, compiling **MsSpec** with the mixed-precision GPU solvers on Linux, running single calculations or your own MsSpec scripts on the GPU, and benchmarking against the reference laptop baseline.

---

## Step 1: Check Prerequisites

You need:
- **Compilers:** `gfortran` and `gcc` / `g++` (standard `build-essential` + `gfortran`)
- **NVIDIA GPU & CUDA Toolkit:** Ampere or newer (`sm_80`+) with `nvcc`, `cublas`, **`cublasLt`**, and `cusolver`
- **Python 3 packages:** `numpy`, `ase`, `matplotlib` (plus `meson` and `ninja` if using Python >= 3.12, since `f2py` uses the Meson backend)
- *(Optional)* **MAGMA** if you want to benchmark `magma_*` baselines (not needed when building with `NO_MAGMA=1`)

Check your GPU compute capability and toolchain before building:

```bash
nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version --format=csv
nvcc --version
which gfortran
python3 -c "import numpy, ase; print('numpy', numpy.__version__, 'ase', ase.__version__)"
```

Pick the matching `GPU_NVCC_FLAGS` architecture flag from `compute_cap`:

| GPU Family | Example GPUs | `compute_cap` | `GPU_NVCC_FLAGS` |
| :--- | :--- | :--- | :--- |
| Ampere | A100, RTX A500, RTX 30xx | `8.0` / `8.6` | `-arch=sm_86 -O3 -Xcompiler=-fPIC` *(default)* |
| Ada Lovelace | RTX 40xx, L4 | `8.9` | `-arch=sm_89 -O3 -Xcompiler=-fPIC` |
| Hopper | H100 | `9.0` | `-arch=sm_90 -O3 -Xcompiler=-fPIC` |
| **Blackwell** | **RTX 5070 Ti, RTX 5080, RTX 5090** | `12.0` | `-arch=sm_120 -O3 -Xcompiler=-fPIC` |
| Auto-detect local GPU | Any supported NVIDIA GPU | — | `-arch=native -O3 -Xcompiler=-fPIC` |

*(If `nvcc --version` is under `/usr/local/cuda/bin`, set `CUDA_HOME=/usr/local/cuda`. If installed from system packages under `/usr/bin/nvcc`, set `CUDA_HOME=/usr`.)*

---

## Step 2: Prepare Repositories

1. Clone this repository:
   ```bash
   git clone https://github.com/medmo13/msspec-gpu-solvers.git
   cd msspec-gpu-solvers
   ```

2. Have an **unmodified** MsSpec checkout directory (`<msspec_reference>` containing `msspec_python3/`):
   ```bash
   export MSSPEC_STOCK_ROOT=/path/to/msspec_reference
   ```
   *(If you also want to compare timing/accuracy directly against CPU MsSpec later, make sure the CPU modules inside `$MSSPEC_STOCK_ROOT` are already built with `make all PYTHON=python3 NO_VENV=1` inside its `phagen/fortran` and `spec/fortran` folders, leaving `$MSSPEC_STOCK_ROOT` unmodified by any GPU patch.)*

---

## Step 3: Compile GPU-Enabled MsSpec

`scripts/build_msspec_gpu.sh` copies `$MSSPEC_STOCK_ROOT` into a fresh output directory `$MSSPEC_GPU_ROOT`, applies `patches/msspec_gpu.patch`, wires `src/solver/{msspec_v2_gpu.cu,half_lu.cuh,lblock_lu.cuh,sym_lblock_lu.cuh}`, compiles the `phagen` and `spec` modules, and verifies the exported GPU symbols.

### Option A: CUDA-only build (`NO_MAGMA=1`, recommended for quick setup / CUDA 13.x)

No MAGMA installation is required. Keeps `sym_lblock_fp16_int8`, `sym_fp16_ldlt`, `lblock_fp16_int8`, `fp16_lu`, `fp16_lu_refined`, `cusolver_unrefined`, and `cusolver_refined`.

Example for **RTX 5070 Ti (`sm_120`)** with CUDA under `/usr/local/cuda`:

```bash
export MSSPEC_STOCK_ROOT=/path/to/msspec_reference
export MSSPEC_GPU_ROOT="$PWD/.msspec_gpu"

NO_MAGMA=1 \
GPU_NVCC_FLAGS="-arch=sm_120 -O3 -Xcompiler=-fPIC" \
CUDA_HOME=/usr/local/cuda \
  scripts/build_msspec_gpu.sh "$MSSPEC_STOCK_ROOT" "$MSSPEC_GPU_ROOT"
```

*(For another GPU, replace `-arch=sm_120` with your `sm_XX` or `-arch=native`. Note `$MSSPEC_GPU_ROOT` must not already exist; remove an old build directory before rebuilding.)*

### Option B: Full build with MAGMA

Omit `NO_MAGMA=1` (and set `MAGMA_ROOT` if MAGMA is not in standard system paths):

```bash
CUDA_HOME=/usr/local/cuda \
MAGMA_ROOT=/opt/magma \
GPU_NVCC_FLAGS="-arch=sm_86 -O3 -Xcompiler=-fPIC" \
  scripts/build_msspec_gpu.sh "$MSSPEC_STOCK_ROOT" "$MSSPEC_GPU_ROOT"
```

### Verify the compiled shared library

```bash
SO="$MSSPEC_GPU_ROOT/msspec_python3/src/msspec/spec/fortran/_phd_mi_noso_nosp_nosym.so"
ldd "$SO" | grep -E "cudart|cublas|cusolver|magma|stdc\+\+"
nm -D --defined-only "$SO" | grep msspec_v2_gpu_
```

You should see `libcublasLt`, `libcublas`, `libcusolver`, `libcudart`, and exported `msspec_v2_gpu_{begin,column,solve,upload}_` symbols.

---

## Step 4: Run MsSpec on the GPU

### 4A. Single-case smoke test (CLI)

Run one bundled test case and inspect the solver telemetry on `stderr`:

```bash
mkdir -p .work/howto_smoke
PYTHONPATH="$MSSPEC_GPU_ROOT/msspec_python3/src" \
MPLBACKEND=Agg \
MSSPEC_V2_GPU_METHOD=lblock_fp16_int8 \
  python3 -B src/run/run_case.py \
    cases/polar/copper_hkl_111_radius_3A_energy_150eV_depth_1_scan_polar_step_1deg.json \
    .work/howto_smoke/cu_lblock
```

At the end of the run, `stderr` prints exact timing and partition counters:
- `MSSPEC_V2_LBLOCK n=... nL=... nH=... alpha=... tau=... schur_s=... luL_s=... backsub_s=...` *(when `lblock_fp16_int8` is active)*
- `MSSPEC_V2_GPU method=lblock_fp16_int8 n=... nrhs=... init_wait_s=... build_s=... lu_s=... refine_iters=... refine_s=...`

Compare against FP64 CPU MsSpec (if built under `$MSSPEC_STOCK_ROOT`):

```bash
PYTHONPATH="$MSSPEC_STOCK_ROOT/msspec_python3/src" \
MPLBACKEND=Agg \
  python3 -B src/run/run_case.py \
    cases/polar/copper_hkl_111_radius_3A_energy_150eV_depth_1_scan_polar_step_1deg.json \
    .work/howto_smoke/cu_cpu

python3 -c '
import numpy as np
a = np.load(".work/howto_smoke/cu_lblock/result.npz")["cross_section_0"]
r = np.load(".work/howto_smoke/cu_cpu/result.npz")["cross_section_0"]
print("max|d| =", np.max(np.abs(a - r)) / np.max(np.abs(r)))
'
```

Expected: `max|d| ≈ 6.17e-4` (`0.06%`, well below `0.01` = `1%`).

### 4B. Using the GPU solver in your own MsSpec Python script

Any standard MsSpec PED calculation using **matrix inversion** (`algorithm="inversion"`) activates the GPU automatically when imported from `$MSSPEC_GPU_ROOT/msspec_python3/src` with `MSSPEC_V2_GPU_METHOD` set:

```bash
PYTHONPATH="$MSSPEC_GPU_ROOT/msspec_python3/src" \
MSSPEC_V2_GPU_METHOD=lblock_fp16_int8 \
  python3 your_msspec_script.py
```

Available values for `MSSPEC_V2_GPU_METHOD`:
- **`sym_lblock_fp16_int8`** — Highest 4 GiB cluster capacity and lowest VRAM: Lean-4-certified complex-symmetric optical reciprocity gauge ($\widetilde{\mathbf{M}}^{\mathsf{T}}=\widetilde{\mathbf{M}}$) + packed lower block-column FP16/INT8 $LDL^{\mathsf{T}}$ with adaptive `nb = 512/256` and automatic host-streamed `M_HL_i8` (`2.92–3.44x` less resident VRAM on `<50K`, dropping to $2(1-\alpha)^2 n^2$ GPU bytes above `~50K` to reach **`n = 64,614`** Cu(111) inside `3,015 MiB` free VRAM on an idle 4 GiB RTX A500, `max|d| <= 0.25%` across `50–300 eV`, Pendry `R_P <= 1.33e-5`).
- **`sym_fp16_ldlt`** — Full-matrix complex-symmetric packed lower FP16 $LDL^{\mathsf{T}}$ ($\tau_\ell = 0$, zero INT8 truncation).
- **`lblock_fp16_int8`** — Unsymmetric $\ell$-partitioned 2×2 block FP16/INT8 LU (`MSSPEC_V2_LBLOCK_TAU` defaults to `2.5e-2`; set `0` to fall back to uniform FP16 storage).
- **`fp16_lu`** — Uniform FP16-storage blocked LU (`4n^2` bytes) without refinement.
- **`fp16_lu_refined`** — Uniform FP16-storage LU + FP64 iterative refinement (`< 0.001%` deviation from FP64 CPU).
- **`cusolver_unrefined`**, **`cusolver_refined`** — FP32 cuSOLVER baselines (`8n^2` bytes + workspace).
- **`magma_unrefined`**, **`magma_refined`**, **`magma_host_unrefined`**, **`magma_host_refined`** — MAGMA baselines *(require building without `NO_MAGMA=1`)*.

If `MSSPEC_V2_GPU_METHOD` is **unset**, MsSpec runs its unmodified CPU Fortran matrix inversion.

---

## Step 5: Run Cross-Machine Benchmarks & Compare Results

`examples/benchmark_compare.py` runs standardized suites, samples peak VRAM, verifies accuracy (`max|d|`), compares side-by-side against Mohammed's **NVIDIA RTX A500 (4 GiB) + Core i7-13700H** baseline (`examples/rtx_a500_baseline.json`), and writes `examples/results/benchmark_report.md` and `examples/results/benchmark_report.json`:

1. **Quick suite (~1 min — small smoke, Cu surface `n=26,741`, buried Cu `depth=4, n=26,862`, and `W n=33,300`):**
   ```bash
   python3 examples/benchmark_compare.py --suite quick
   ```

2. **Full suite + CPU reference (`--with-cpu` requires `$MSSPEC_STOCK_ROOT` built for CPU):**
   ```bash
   python3 examples/benchmark_compare.py --suite full --with-cpu --repeats 3
   ```

3. **16 GB VRAM scaling suite (`W n=33,300`, `Si ~44k`, `Cu ~46k`, `W ~52k`, including cuSOLVER FP32):**
   ```bash
   python3 examples/benchmark_compare.py --suite large16g --include-cusolver
   ```

See [`examples/README.md`](examples/README.md) for the full RTX A500 reference table.

---

## Step 6: Troubleshooting

- **Error `cudaErrorNoKernelImageForDevice` or wrong GPU execution:**  
  You built with the wrong `-arch=sm_XX`. Delete `$MSSPEC_GPU_ROOT` and rebuild with the exact compute capability from Step 1 (e.g. `-arch=sm_120` for RTX 5070 Ti, or `-arch=native`).
- **Build fails with `nvcc not found`:**  
  Verify `ls "$CUDA_HOME/bin/nvcc"`. Adjust `CUDA_HOME` (`/usr/local/cuda`, `/usr/local/cuda-13.4`, or `/usr`).
- **Build fails during `f2py` (`meson` or `ninja` missing on Python >= 3.12):**  
  Install `pip install meson ninja` (or OS packages `meson ninja-build`).
- **Runtime exit code `3` with `MSSPEC_V2_GPU_FAILED magma_not_compiled`:**  
  Your build used `NO_MAGMA=1`, so `magma_*` methods are disabled. Use `lblock_fp16_int8`, `fp16_lu`, `fp16_lu_refined`, or `cusolver_*`, or rebuild without `NO_MAGMA=1`.
- **Runtime exit code `3` with `half_lu_alloc:cudaErrorMemoryAllocation` or `lblock_compute_schur`:**  
  The cluster exceeded free GPU VRAM for that method. Switch from `cusolver_*` to `fp16_lu`, from `fp16_lu` to `lblock_fp16_int8`, or to `sym_lblock_fp16_int8` (which fits up to `n = 64,614` on a 4 GiB GPU).
- **Important compiler / cluster scope note:**  
  Only the **`inversion`** algorithm (`_phd_mi_noso_nosp_nosym.so`: no spin-orbit, no spin polarization, no symmetry) is GPU-accelerated in this release.
