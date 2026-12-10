# MsSpec GPU Examples & Hardware Comparison Guide

This folder gives you turnkey examples to verify accuracy and compare your GPU/CPU performance directly against **Mohammed's reference laptop machine**:
- **GPU:** NVIDIA RTX A500 Laptop GPU (4 GiB VRAM, Ampere `sm_86`)
- **CPU:** 13th Gen Intel Core i7-13700H (20 logical CPUs)
- **Toolchain:** CUDA 12.4

---

## 1. Quick Build (RTX 5070 Ti / Blackwell / CUDA 13.x without MAGMA)

See [`../HOWTO.md`](../HOWTO.md) for the complete step-by-step installation and troubleshooting guide.

If you do not need the `magma_*` comparison baselines, pass `NO_MAGMA=1` so the solver builds with **CUDA alone** (`nvcc`, `cublas`, `cublasLt`, `cusolver`). Override `GPU_NVCC_FLAGS` for your GPU architecture (`sm_120` for RTX 5070 Ti / 5080, or `-arch=native`):

```bash
export MSSPEC_STOCK_ROOT=/path/to/unmodified_msspec
export MSSPEC_GPU_ROOT=/path/to/msspec_gpu_build

NO_MAGMA=1 \
GPU_NVCC_FLAGS="-arch=sm_120 -O3 -Xcompiler=-fPIC" \
CUDA_HOME=/usr/local/cuda \
  scripts/build_msspec_gpu.sh "$MSSPEC_STOCK_ROOT" "$MSSPEC_GPU_ROOT"
```

*(Omit `NO_MAGMA=1` and optionally set `MAGMA_ROOT=/opt/magma` if you want to include the `magma_refined`, `magma_unrefined`, and `magma_host_*` baselines.)*

---

## 2. Run Comparison Suites

### A. Quick Suite (~1 min, fits both 4 GiB and 16 GB GPUs)
Runs 4 representative clusters: small smoke (`Cu n=1210`), large surface polar (`Cu n=26741`), deep buried forward-focusing (`Cu depth=4, n=26862`), and the 4 GiB `lblock_fp16_int8` ceiling (`W n=33300`):

```bash
python3 examples/benchmark_compare.py --suite quick
```

### B. Full Cross-Machine Suite (also compares against unmodified FP64 CPU)
Adds `Si(001) n=28383`, `W(110) n=27908`, and `Cu(111) stereographic n=26741`, plus `--with-cpu` to time your CPU reference and verify `max|d|` directly against FP64 CPU:

```bash
python3 examples/benchmark_compare.py --suite full --with-cpu --repeats 3
```

### C. 16 GB VRAM Stress Suite (`n = 33,300` to `52,416`, with cuSOLVER FP32)
Tests large clusters where a 4 GiB GPU runs out of memory while your 16 GB RTX 5070 Ti unlocks higher orders (`W_33300`, `Si_44k`, `Cu_46k`, `W_52k`) and lets you compare `lblock_fp16_int8`, `fp16_lu`, and `cusolver_*`:

```bash
python3 examples/benchmark_compare.py --suite large16g --include-cusolver
```

All outputs are written to `examples/results/benchmark_report.md` and `examples/results/benchmark_report.json` (plus saved `result.npz` files for verification).

---

## 3. Mohammed's RTX A500 (4 GiB) + i7-13700H Baseline Numbers

- Surface `Cu26741`, `Si28383`, `W27908` timings are 3-repeat means (`*` marks the pre-kernel-optimization `fp16_lu_refined` baseline).
- On deep buried `Cu26862` (`depth=4`, $z_\mathrm{surf}=6.26\,\text{\AA}$, 222 atoms / 91 overlayer atoms), external CPU load was present during the CPU run, so compare GPU `t_LU`, VRAM, and `max|d|`.

| Case | $n$ | Method | `t_LU` (s) | Wall (s) | Speed-up vs CPU | Peak VRAM (MiB) | `max|d|` |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| **Cu(111) R=3 Å polar** (`smoke`) | 1,210 | `lblock_fp16_int8` | 0.013 | 0.888 | 1.38× | 391 | `6.17e-4` |
| **Cu(111) R=3 Å polar** (`smoke`) | 1,210 | `fp16_lu` / `fp16_lu_refined` | — | 0.968 / 0.989 | 1.26× / 1.23× | — | `1.35e-4` / `1.65e-6` |
| **Cu(111) R=10.5 Å polar** | 26,741 | `lblock_fp16_int8` | 1.720 | 6.892 | 39.5× | 2,553 | `1.70e-3` |
| **Cu(111) R=10.5 Å polar** | 26,741 | `fp16_lu` | 4.928 | 10.727 | 25.4× | 3,323 | `4.51e-4` |
| **Cu(111) R=10.5 Å polar** | 26,741 | `fp16_lu_refined`* / FP64 CPU | 6.073* / — | 18.921* / 272.069 | 14.4×* / 1.0× | — | `1.44e-6` / ref |
| **Si(001) R=11.5 Å 300 eV polar** | 28,383 | `lblock_fp16_int8` | 2.993 | 6.567 | 68.0× | 3,039 | `4.31e-4` |
| **Si(001) R=11.5 Å 300 eV polar** | 28,383 | `fp16_lu` | 5.795 | 9.518 | 46.9× | 3,689 | `4.84e-4` |
| **Si(001) R=11.5 Å 300 eV polar** | 28,383 | `fp16_lu_refined`* / FP64 CPU | 7.084* / — | 17.498* / 446.251 | 25.5×* / 1.0× | — | `1.90e-6` / ref |
| **W(110) R=11 Å polar** | 27,908 | `lblock_fp16_int8` | 2.276 | 6.817 | 45.1× | 2,865 | `1.56e-3` |
| **W(110) R=11 Å polar** | 27,908 | `fp16_lu` | 5.587 | 10.245 | 30.0× | 3,579 | `8.32e-4` |
| **W(110) R=11 Å polar** | 27,908 | `fp16_lu_refined`* / FP64 CPU | 9.710* / — | 28.378* / 307.508 | 10.8×* / 1.0× | — | `1.32e-6` / ref |
| **Cu(111) buried d=4 R=8.5 Å polar** | 26,862 | `lblock_fp16_int8` | 1.749 | — | — | 2,321 | `1.69e-3` |
| **Cu(111) buried d=4 R=8.5 Å polar** | 26,862 | `fp16_lu` / `fp16_lu_refined` | 4.990 / 4.957 | — | — | 3,095 / 3,095 | `1.70e-3` / `3.05e-6` |
| **Cu(111) R=10.5 Å stereo** | 26,741 | `lblock_fp16_int8` | 1.673 | 10.066 | — | 2,553 | `1.63e-3` |
| **W(110) R=11.5 Å polar** (`4 GiB max`) | 33,300 | `lblock_fp16_int8` | 3.759 | 9.460 | — | 3,727 | — |
| **Si(001) `44k` / Cu `46k` / W `52k`** | 44k–52k | all GPU methods | OOM on 4 GiB | OOM on 4 GiB | — | — | — |
