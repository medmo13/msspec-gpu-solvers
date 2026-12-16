# Solver Configuration

Select the solver via `MSSPEC_V2_GPU_METHOD`:

- `lblock_fp16_int8` (`MSSPEC_V2_LBLOCK_TAU`, default `2.5e-2`; `0` falls back to uniform FP16)
- `fp16_lu` (alias `own_unrefined`)
- `fp16_lu_refined` (alias `own_refined`)
- `cusolver_refined`, `cusolver_unrefined`, `magma_refined`, `magma_unrefined`, `magma_host_refined`, `magma_host_unrefined`

Driver environment variables (`drivers/paths.py`): `MSSPEC_STOCK_ROOT`, `MSSPEC_GPU_ROOT`, `MSSPEC_GPU_LIB`, `RESULTS_DIR`, `CASES_DIR`, `WORK_DIR` (must match `TMPDIR`).
