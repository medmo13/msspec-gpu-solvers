# Mixed-Precision LU Methods

## $2\times 2$ Angular-Momentum Block Partition (`lblock_fp16_int8`)

The scattering matrix $\mathbf{M} = \mathbf{I} - \mathbf{G}\mathbf{T}$ exhibits strong magnitude decay across angular momentum $\ell$. `lblock_lu.cuh` partitions channels at threshold `MSSPEC_V2_LBLOCK_TAU`, keeping numerically sensitive low-$\ell$ blocks in FP16 while quantising high-$\ell$ trailing blocks into row-scaled INT8 with `cuBLASLt` INT8 Tensor Core Schur-complement updates.

## Uniform FP16 LU & Iterative Refinement (`half_lu.cuh`)

Stores the complex system matrix in $4n^2$ device bytes using blocked FP16 LU factorisation, optionally paired with FP64 residual evaluation and iterative refinement (`fp16_lu_refined`).
