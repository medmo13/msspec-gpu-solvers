// FP16-storage complex LU for the V2 solver (Tier 1A + 1B + 2 optimizations).
//
// The n x n complex matrix lives in FP16 (one __half2 = 4 bytes per element, column major), i.e. half
// the memory of an FP32 matrix. Blocked right-looking LU with exact partial pivoting:
//   * Panel LU (Tier 2): binary-recursive exact-partial-pivoting LU (leaf=16, L2-resident slab=8
//     fused pivot/scal/ger/iamax + fused rank-8 update + TF32 internal Schur GEMMs) with a single
//     end-of-factor async device info check (zero cuSOLVER dependency or per-panel host syncs).
//   * In-place abig + cublasLtMatmul (Tier 1A): k_f2h_copy_l11 saves L11 (8 MiB) while writing the
//     factored panel to FP16 A; k_build_abig_from_A builds [A1 A2] directly in h.panel (eliminating
//     the 222 MiB h.wc buffer). Trailing update uses cublasLtMatmul (CUBLAS_COMPUTE_32F, 0 B ws,
//     selecting id=23/tile=23/stg=9 to avoid the GA107 n%4==0 heuristic cliff).
//   * TF32 TRSM (Tier 1B): keeps CUBLAS_TF32_TENSOR_OP_MATH active for cublasCtrsm in factor();
//     solve() runs in plain FP32 (CUBLAS_DEFAULT_MATH) reusing h.panel for U12 chunks.
//
// The stream and the cuBLAS / cuBLASLt handles are owned by the caller.
#pragma once

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>

namespace half_lu {

// FP32 complex tile (src, leading dimension lds) -> FP16 matrix (dst, leading dimension ldd); m rows, w columns
__global__ void k_f2h(const cuComplex *src, size_t lds, __half2 *dst, size_t ldd, int m, int w) {
  const size_t total = static_cast<size_t>(m) * w;
  for (size_t t = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; t < total;
       t += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const size_t i = t % m, j = t / m;
    const cuComplex v = src[i + j * lds];
    dst[i + j * ldd] = __floats2half2_rn(v.x, v.y);
  }
}

// Fused panel writeback: src (m x w FP32) -> dst (m x w FP16) AND copy top w x w into l11 (w x w FP32, ld=w)
__global__ void k_f2h_copy_l11(const cuComplex *__restrict__ src, size_t lds,
                               __half2 *__restrict__ dst, size_t ldd,
                               cuComplex *__restrict__ l11, int m, int w) {
  const size_t total = static_cast<size_t>(m) * w;
  for (size_t t = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; t < total;
       t += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const size_t i = t % m, j = t / m;
    const cuComplex v = src[i + j * lds];
    dst[i + j * ldd] = __floats2half2_rn(v.x, v.y);
    if (i < static_cast<size_t>(w)) l11[i + j * w] = v;
  }
}

// FP16 matrix -> FP32 complex tile
__global__ void k_h2f(const __half2 *src, size_t lds, cuComplex *dst, size_t ldd, int m, int w) {
  const size_t total = static_cast<size_t>(m) * w;
  for (size_t t = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; t < total;
       t += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const size_t i = t % m, j = t / m;
    const __half2 v = src[i + j * lds];
    dst[i + j * ldd] = make_cuComplex(__low2float(v), __high2float(v));
  }
}

// One thread per column: apply the cnt row interchanges (r0+i <-> piv[r0+i]) in order
__global__ void k_swap_cols(__half2 *A, size_t ld, int col0, int ncols, const int *piv, int r0, int cnt) {
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= ncols) return;
  __half2 *col = A + static_cast<size_t>(col0 + j) * ld;
  for (int i = 0; i < cnt; ++i) {
    const int a = r0 + i, b = piv[a];
    if (a != b) {
      const __half2 t = col[a];
      col[a] = col[b];
      col[b] = t;
    }
  }
}

__global__ void k_swap_rhs(cuComplex *B, size_t ldb, int nrhs, const int *piv, int r0, int cnt) {
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= nrhs) return;
  cuComplex *col = B + static_cast<size_t>(j) * ldb;
  for (int i = 0; i < cnt; ++i) {
    const int a = r0 + i, b = piv[a];
    if (a != b) {
      const cuComplex t = col[a];
      col[a] = col[b];
      col[b] = t;
    }
  }
}

// Build [A1 A2] from already-rounded FP16 L21 in A (half the read bandwidth, writes directly into h.panel).
// Bit-for-bit identical to converting from FP32 since IEEE-754 rn(-x) == -rn(x).
__global__ void k_build_abig_from_A(const __half2 *__restrict__ A21, size_t lda,
                                    int mr, int w, __half2 *__restrict__ abig) {
  const size_t total = static_cast<size_t>(mr) * w;
  for (size_t t = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; t < total;
       t += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const size_t i = t % mr, j = t / mr;
    const __half2 v = A21[i + j * lda];
    abig[i + j * mr] = v;
    abig[i + (static_cast<size_t>(w) + j) * mr] = __halves2half2(__hneg(__high2half(v)), __low2half(v));
  }
}

// Fused U12 writeback (wu -> A12 in FP16) + bbig pack (wu -> [Br; Bi] in FP16) in a single read of wu
__global__ void k_f2h_and_bbig(const cuComplex *__restrict__ u, __half2 *__restrict__ A12, size_t lda,
                               __half *__restrict__ bbig, int w, int wc) {
  const size_t total = static_cast<size_t>(w) * wc;
  for (size_t t = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; t < total;
       t += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const size_t r = t % w, j = t / w;
    const cuComplex v = u[r + j * w];
    const __half rx = __float2half_rn(v.x);
    const __half ry = __float2half_rn(v.y);
    A12[r + j * lda] = __halves2half2(rx, ry);
    bbig[r + j * 2 * static_cast<size_t>(w)] = rx;
    bbig[w + r + j * 2 * static_cast<size_t>(w)] = ry;
  }
}

// Recursive panel pivots are 1-based and local to the panel; store as absolute 0-based rows
__global__ void k_abs_piv(const int *ppiv, int *piv, int k, int cnt) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < cnt) piv[k + i] = k + ppiv[i] - 1;
}

// -------------------- Binary-recursive exact-pivot panel LU kernels --------------------

__device__ __forceinline__ unsigned long long pack_piv(float mag, int row) {
  // Larger mag wins; on tie, smaller row wins (~row is larger for smaller row).
  return (static_cast<unsigned long long>(__float_as_uint(mag)) << 32) |
         static_cast<unsigned int>(~row);
}

__global__ void k_init_iamax(const cuComplex *__restrict__ col, int m, unsigned long long *d_best) {
  __shared__ unsigned long long sbest[8];
  unsigned long long best = 0ULL;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < m; i += gridDim.x * blockDim.x) {
    const cuComplex v = col[i];
    const unsigned long long cand = pack_piv(fabsf(v.x) + fabsf(v.y), i);
    if (cand > best) best = cand;
  }
  for (int off = 16; off > 0; off >>= 1) {
    const unsigned long long o = __shfl_down_sync(0xffffffffu, best, off);
    if (o > best) best = o;
  }
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  if (lane == 0) sbest[wid] = best;
  __syncthreads();
  if (wid == 0) {
    best = (lane < (blockDim.x >> 5)) ? sbest[lane] : 0ULL;
    for (int off = 4; off > 0; off >>= 1) {
      const unsigned long long o = __shfl_down_sync(0xffffffffu, best, off);
      if (o > best) best = o;
    }
    if (lane == 0 && best > 0ULL) atomicMax(d_best, best);
  }
}

__global__ void k_pivot_extract(cuComplex *P, int ld, int j, int slab, int row_off, int global_k,
                                unsigned long long *d_best, unsigned long long *d_next_best,
                                int *d_ipiv, int *d_info, cuComplex *d_urow, cuComplex *d_inv) {
  const int tid = threadIdx.x;
  const unsigned long long b = *d_best;
  const int piv = (b == 0ULL) ? j : static_cast<int>(~static_cast<unsigned int>(b & 0xffffffffULL));
  if (tid < slab) {
    cuComplex *col = P + static_cast<size_t>(tid) * ld;
    const cuComplex vj = col[j], vp = col[piv];
    if (piv != j) {
      col[j] = vp;
      col[piv] = vj;
    }
    if (tid == j) {
      d_ipiv[j] = row_off + piv + 1;
      const float denom = vp.x * vp.x + vp.y * vp.y;
      if (denom == 0.0f) {
        *d_inv = make_cuComplex(0.0f, 0.0f);
        atomicCAS(d_info, 0, global_k + row_off + j + 1);
      } else {
        const float invd = 1.0f / denom;
        *d_inv = make_cuComplex(vp.x * invd, -vp.y * invd);
      }
      *d_next_best = 0ULL;
    } else if (tid > j) {
      d_urow[tid] = vp;
    }
  }
}

__global__ void k_scal_ger_iamax8(cuComplex *__restrict__ P, int ld, int m, int j, int slab,
                                  const cuComplex *__restrict__ d_urow, const cuComplex *__restrict__ d_inv,
                                  unsigned long long *d_next_best) {
  __shared__ cuComplex s_u[16];
  __shared__ cuComplex s_inv;
  __shared__ unsigned long long sbest[8];
  if (threadIdx.x == 0) s_inv = *d_inv;
  if (threadIdx.x < slab) s_u[threadIdx.x] = d_urow[threadIdx.x];
  __syncthreads();

  const cuComplex inv = s_inv;
  const int rem = slab - (j + 1);
  unsigned long long best = 0ULL;
  for (int i = j + 1 + blockIdx.x * blockDim.x + threadIdx.x; i < m; i += gridDim.x * blockDim.x) {
    const cuComplex aij = P[static_cast<size_t>(j) * ld + i];
    const cuComplex lij = make_cuComplex(aij.x * inv.x - aij.y * inv.y,
                                         aij.x * inv.y + aij.y * inv.x);
    P[static_cast<size_t>(j) * ld + i] = lij;
    if (rem > 0) {
      const cuComplex u1 = s_u[j + 1];
      cuComplex c1 = P[static_cast<size_t>(j + 1) * ld + i];
      c1.x -= (lij.x * u1.x - lij.y * u1.y);
      c1.y -= (lij.x * u1.y + lij.y * u1.x);
      P[static_cast<size_t>(j + 1) * ld + i] = c1;
      const unsigned long long cand = pack_piv(fabsf(c1.x) + fabsf(c1.y), i);
      if (cand > best) best = cand;
      #pragma unroll
      for (int col = j + 2; col < slab; ++col) {
        const cuComplex u = s_u[col];
        cuComplex c = P[static_cast<size_t>(col) * ld + i];
        c.x -= (lij.x * u.x - lij.y * u.y);
        c.y -= (lij.x * u.y + lij.y * u.x);
        P[static_cast<size_t>(col) * ld + i] = c;
      }
    }
  }
  if (rem > 0) {
    for (int off = 16; off > 0; off >>= 1) {
      const unsigned long long o = __shfl_down_sync(0xffffffffu, best, off);
      if (o > best) best = o;
    }
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) sbest[wid] = best;
    __syncthreads();
    if (wid == 0) {
      best = (lane < (blockDim.x >> 5)) ? sbest[lane] : 0ULL;
      for (int off = 4; off > 0; off >>= 1) {
        const unsigned long long o = __shfl_down_sync(0xffffffffu, best, off);
        if (o > best) best = o;
      }
      if (lane == 0 && best > 0ULL) atomicMax(d_next_best, best);
    }
  }
}

__global__ void k_swap_trsm_small(const cuComplex *__restrict__ L11, cuComplex *__restrict__ P12,
                                  int ld, int cur_s, int r_in, const int *__restrict__ ipiv, int row_off) {
  __shared__ cuComplex sL[8][8];
  if (threadIdx.x < cur_s * cur_s) {
    const int r = threadIdx.x % cur_s, c = threadIdx.x / cur_s;
    sL[r][c] = L11[static_cast<size_t>(c) * ld + r];
  }
  __syncthreads();
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= r_in) return;
  cuComplex *pcol = P12 + static_cast<size_t>(col) * ld;
  for (int i = 0; i < cur_s; ++i) {
    const int r1 = row_off + i;
    const int r2 = ipiv[i] - 1;
    if (r1 != r2) {
      const cuComplex t = pcol[r1];
      pcol[r1] = pcol[r2];
      pcol[r2] = t;
    }
  }
  cuComplex x[8];
  for (int i = 0; i < cur_s; ++i) {
    cuComplex v = pcol[row_off + i];
    for (int k = 0; k < i; ++k) {
      const cuComplex l = sL[i][k];
      v.x -= (l.x * x[k].x - l.y * x[k].y);
      v.y -= (l.x * x[k].y + l.y * x[k].x);
    }
    x[i] = v;
    pcol[row_off + i] = v;
  }
}

__global__ void k_rank8_update(const cuComplex *__restrict__ L21, const cuComplex *__restrict__ U12,
                               cuComplex *__restrict__ P22, int ld, int pm2, int k, int r_in) {
  __shared__ cuComplex sU[8 * 64];
  for (int idx = threadIdx.x; idx < k * r_in; idx += blockDim.x) {
    const int c = idx / k, r = idx - c * k;
    sU[c * 8 + r] = U12[static_cast<size_t>(c) * ld + r];
  }
  __syncthreads();
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= pm2) return;
  cuComplex l[8];
  #pragma unroll
  for (int t = 0; t < 8; ++t)
    l[t] = (t < k) ? L21[static_cast<size_t>(t) * ld + i] : make_cuComplex(0.f, 0.f);
  for (int c = 0; c < r_in; ++c) {
    cuComplex acc = P22[static_cast<size_t>(c) * ld + i];
    const cuComplex *u = &sU[c * 8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
      if (t < k) {
        acc.x -= (l[t].x * u[t].x - l[t].y * u[t].y);
        acc.y -= (l[t].x * u[t].y + l[t].y * u[t].x);
      }
    }
    P22[static_cast<size_t>(c) * ld + i] = acc;
  }
}

__global__ void k_swap_cols_c32(cuComplex *P, int ld, int ncols, const int *ipiv, int row_off, int klen) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= ncols) return;
  cuComplex *c = P + static_cast<size_t>(col) * ld;
  for (int i = 0; i < klen; ++i) {
    const int r1 = row_off + i;
    const int r2 = ipiv[i] - 1;
    if (r1 != r2) {
      const cuComplex t = c[r1];
      c[r1] = c[r2];
      c[r2] = t;
    }
  }
}

// ---------------------------------------------------------------------------------------

struct HalfLU {
  int n = 0, nb = 0, tc = 0;
  bool owns_A = true;
  cudaStream_t stream = nullptr;         // not owned
  cublasHandle_t blas = nullptr;         // not owned
  cublasLtHandle_t lt = nullptr;         // not owned
  cublasLtMatmulDesc_t lt_desc = nullptr;
  cublasLtMatmulPreference_t lt_pref = nullptr;
  __half2 *A = nullptr;                  // n x n FP16 storage, column major, 4 n^2 bytes
  cuComplex *panel = nullptr, *wu = nullptr, *l11 = nullptr;
  __half *bbig = nullptr;
  int *piv = nullptr, *ppiv = nullptr, *info = nullptr;
  unsigned long long *rec_best2 = nullptr;  // 16 B scratch for recursive panel LU
  cuComplex *rec_urow = nullptr;            // 128 B
  cuComplex *rec_inv = nullptr;             // 8 B
};

// Wider column tiles are faster up to n ~ 21 000; above that use 1024 to stay compact on 4 GiB GPUs.
inline int default_tc(int n) { return n <= 21000 ? 2048 : 1024; }

inline void release(HalfLU &h) {
  if (h.lt_pref) cublasLtMatmulPreferenceDestroy(h.lt_pref);
  if (h.lt_desc) cublasLtMatmulDescDestroy(h.lt_desc);
  if (h.A && h.owns_A) cudaFree(h.A);
  if (h.panel) cudaFree(h.panel);
  if (h.wu) cudaFree(h.wu);
  if (h.l11) cudaFree(h.l11);
  if (h.bbig) cudaFree(h.bbig);
  if (h.piv) cudaFree(h.piv);
  if (h.ppiv) cudaFree(h.ppiv);
  if (h.info) cudaFree(h.info);
  if (h.rec_best2) cudaFree(h.rec_best2);
  if (h.rec_urow) cudaFree(h.rec_urow);
  if (h.rec_inv) cudaFree(h.rec_inv);
  h = HalfLU{};
}

// Allocates the FP16 matrix (unless external_A is provided) and workspace on the given stream and handles.
inline bool alloc(HalfLU &h, int n, cudaStream_t stream, cublasHandle_t blas, cublasLtHandle_t lt,
                  __half2 *external_A = nullptr) {
  h = HalfLU{};
  if (lt == nullptr || blas == nullptr || n <= 0) return false;
  h.n = n;
  h.nb = std::min(1024, n);
  h.tc = std::max(h.nb, default_tc(n));
  h.stream = stream;
  h.blas = blas;
  h.lt = lt;

  const size_t N = static_cast<size_t>(n);
  bool ok = true;
  if (external_A != nullptr) {
    h.A = external_A;
    h.owns_A = false;
  } else {
    h.owns_A = true;
    ok = cudaMalloc(reinterpret_cast<void **>(&h.A), 4 * N * N) == cudaSuccess;
  }
  if (ok) {
    ok = cudaMalloc(reinterpret_cast<void **>(&h.panel), 8 * N * h.nb) == cudaSuccess &&
         cudaMalloc(reinterpret_cast<void **>(&h.wu), 8 * static_cast<size_t>(h.nb) * h.tc) == cudaSuccess &&
         cudaMalloc(reinterpret_cast<void **>(&h.l11), 8 * static_cast<size_t>(h.nb) * h.nb) == cudaSuccess &&
         cudaMalloc(reinterpret_cast<void **>(&h.bbig), 4 * static_cast<size_t>(h.nb) * h.tc) == cudaSuccess &&
         cudaMalloc(reinterpret_cast<void **>(&h.piv), 4 * N) == cudaSuccess &&
         cudaMalloc(reinterpret_cast<void **>(&h.ppiv), 4 * static_cast<size_t>(h.nb)) == cudaSuccess &&
         cudaMalloc(reinterpret_cast<void **>(&h.info), 4) == cudaSuccess &&
         cudaMalloc(reinterpret_cast<void **>(&h.rec_best2), 2 * sizeof(unsigned long long)) == cudaSuccess &&
         cudaMalloc(reinterpret_cast<void **>(&h.rec_urow), 16 * sizeof(cuComplex)) == cudaSuccess &&
         cudaMalloc(reinterpret_cast<void **>(&h.rec_inv), sizeof(cuComplex)) == cudaSuccess;
  }
  if (ok) ok = cublasSetStream(h.blas, h.stream) == CUBLAS_STATUS_SUCCESS;
  if (ok) {
    cublasOperation_t opN = CUBLAS_OP_N;
    size_t zero_ws = 0;
    ok = cublasLtMatmulDescCreate(&h.lt_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS &&
         cublasLtMatmulDescSetAttribute(h.lt_desc, CUBLASLT_MATMUL_DESC_TRANSA, &opN, sizeof(opN)) == CUBLAS_STATUS_SUCCESS &&
         cublasLtMatmulDescSetAttribute(h.lt_desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)) == CUBLAS_STATUS_SUCCESS &&
         cublasLtMatmulPreferenceCreate(&h.lt_pref) == CUBLAS_STATUS_SUCCESS &&
         cublasLtMatmulPreferenceSetAttribute(h.lt_pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                              &zero_ws, sizeof(zero_ws)) == CUBLAS_STATUS_SUCCESS;
  }

  if (!ok) {
    cudaGetLastError();
    release(h);
    return false;
  }
  return true;
}

// FP32 device tile (n rows, cols columns, leading dimension n) -> FP16 matrix columns [first_col, first_col+cols)
// Used by MSSPEC_V2_GPU_BUILD=0 (CPU build upload path).
inline void upload_tile(HalfLU &h, const cuComplex *d_tile, int first_col, int cols) {
  const size_t total = static_cast<size_t>(h.n) * cols;
  const int blocks = static_cast<int>(std::min<size_t>(4096, (total + 255) / 256));
  k_f2h<<<blocks, 256, 0, h.stream>>>(d_tile, h.n, h.A + static_cast<size_t>(first_col) * h.n, h.n, h.n, cols);
}

inline int blocks_for(size_t count) { return static_cast<int>(std::min<size_t>(4096, (count + 255) / 256)); }

// L2-resident exact-partial-pivoting LU of a slab <= 8 columns
inline void fast_slab_lu8(HalfLU &h, cuComplex *P, int ld, int pm, int slab, int row_off, int global_k) {
  int grd = std::min(128, (pm + 255) / 256);
  if (grd < 1) grd = 1;
  cudaMemsetAsync(h.rec_best2, 0, sizeof(unsigned long long), h.stream);
  k_init_iamax<<<grd, 256, 0, h.stream>>>(P, pm, &h.rec_best2[0]);
  for (int j = 0; j < slab; ++j) {
    const int cur = j & 1, nxt = cur ^ 1;
    k_pivot_extract<<<1, 32, 0, h.stream>>>(P, ld, j, slab, row_off, global_k,
                                            &h.rec_best2[cur], &h.rec_best2[nxt],
                                            h.ppiv + row_off, h.info, h.rec_urow, h.rec_inv);
    if (j + 1 < pm) {
      const int g2 = std::min(128, (pm - j - 1 + 255) / 256);
      k_scal_ger_iamax8<<<g2, 256, 0, h.stream>>>(P, ld, pm, j, slab, h.rec_urow, h.rec_inv, &h.rec_best2[nxt]);
    }
  }
}

// Binary-recursive panel LU on h.panel (m x w, ld = m).
// Produces exact partial-pivoting LU with 1-based panel-local pivots in h.ppiv[0..w-1].
inline bool rec_panel_bin(HalfLU &h, cuComplex *dP, int ld, int m, int j0, int w, int global_k) {
  constexpr int leaf_w = 16;
  constexpr int slab = 8;
  if (w <= leaf_w) {
    for (int s = 0; s < w; s += slab) {
      const int cur_s = std::min(slab, w - s);
      const int off = j0 + s;
      const int pm = m - off;
      cuComplex *Pss = dP + static_cast<size_t>(off) * ld + off;
      fast_slab_lu8(h, Pss, ld, pm, cur_s, off, global_k);
      if (s > 0) {
        k_swap_cols_c32<<<(s + 255) / 256, 256, 0, h.stream>>>(
            dP + static_cast<size_t>(j0) * ld, ld, s, h.ppiv + off, off, cur_s);
      }
      const int r_in = w - s - cur_s;
      if (r_in > 0) {
        cuComplex *P12_top = dP + static_cast<size_t>(off + cur_s) * ld;
        k_swap_trsm_small<<<(r_in + 63) / 64, 64, 0, h.stream>>>(
            Pss, P12_top, ld, cur_s, r_in, h.ppiv + off, off);
        const int pm2 = pm - cur_s;
        if (pm2 > 0) {
          k_rank8_update<<<(pm2 + 255) / 256, 256, 0, h.stream>>>(
              Pss + cur_s, P12_top + off, P12_top + off + cur_s, ld, pm2, cur_s, r_in);
        }
      }
    }
    return true;
  }

  const int w1 = w / 2;
  const int w2 = w - w1;
  if (!rec_panel_bin(h, dP, ld, m, j0, w1, global_k)) return false;

  cuComplex *Pjj = dP + static_cast<size_t>(j0) * ld + j0;
  cuComplex *P12 = dP + static_cast<size_t>(j0 + w1) * ld + j0;
  k_swap_cols_c32<<<(w2 + 255) / 256, 256, 0, h.stream>>>(
      dP + static_cast<size_t>(j0 + w1) * ld, ld, w2, h.ppiv + j0, j0, w1);

  const cuComplex one = make_cuComplex(1.f, 0.f), mone = make_cuComplex(-1.f, 0.f);
  if (cublasCtrsm(h.blas, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_UNIT,
                  w1, w2, &one, Pjj, ld, P12, ld) != CUBLAS_STATUS_SUCCESS)
    return false;

  const int pm2 = m - j0 - w1;
  if (pm2 > 0) {
    if (cublasGemmEx(h.blas, CUBLAS_OP_N, CUBLAS_OP_N, pm2, w2, w1, &mone,
                     Pjj + w1, CUDA_C_32F, ld, P12, CUDA_C_32F, ld, &one,
                     P12 + w1, CUDA_C_32F, ld,
                     CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS)
      return false;
  }

  if (!rec_panel_bin(h, dP, ld, m, j0 + w1, w2, global_k)) return false;
  k_swap_cols_c32<<<(w1 + 255) / 256, 256, 0, h.stream>>>(
      dP + static_cast<size_t>(j0) * ld, ld, w1, h.ppiv + j0 + w1, j0 + w1, w2);
  return true;
}

// Pick best zero-workspace cublasLt algorithm for FP16->FP16 COMPUTE_32F GEMM,
// avoiding the GA107 n%4==0 id=34/21/6 heuristic cliff.
struct LtAlgoCache {
  int M = -1, N = -1, K = -1, ldc = -1;
  bool valid = false;
  cublasLtMatmulAlgo_t algo{};
};

inline bool select_lt_algo(HalfLU &h, cublasLtMatrixLayout_t layA, cublasLtMatrixLayout_t layB,
                           cublasLtMatrixLayout_t layC, int M, int N, int K, int ldc, LtAlgoCache &cache) {
  if (cache.valid && cache.M == M && cache.N == N && cache.K == K && cache.ldc == ldc) return true;
  cache.M = M; cache.N = N; cache.K = K; cache.ldc = ldc; cache.valid = false;

  struct PrefCfg { int id, tile, stg; };
  static constexpr PrefCfg kPrefs[] = {
      {23, 23, 9}, {23, 24, 9}, {5, 23, 0}, {5, 23, 7}, {5, 20, 7}
  };
  for (const auto &cfg : kPrefs) {
    cublasLtMatmulAlgo_t cand{};
    if (cublasLtMatmulAlgoInit(h.lt, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16F, CUDA_R_16F,
                               CUDA_R_16F, CUDA_R_16F, cfg.id, &cand) != CUBLAS_STATUS_SUCCESS)
      continue;
    int t = cfg.tile, s = cfg.stg, sk = 1;
    cublasLtMatmulAlgoConfigSetAttribute(&cand, CUBLASLT_ALGO_CONFIG_TILE_ID, &t, sizeof(t));
    cublasLtMatmulAlgoConfigSetAttribute(&cand, CUBLASLT_ALGO_CONFIG_STAGES_ID, &s, sizeof(s));
    cublasLtMatmulAlgoConfigSetAttribute(&cand, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, sizeof(sk));
    cublasLtMatmulHeuristicResult_t chk{};
    if (cublasLtMatmulAlgoCheck(h.lt, h.lt_desc, layA, layB, layC, layC, &cand, &chk) == CUBLAS_STATUS_SUCCESS &&
        chk.state == CUBLAS_STATUS_SUCCESS && chk.workspaceSize == 0) {
      cache.algo = cand;
      cache.valid = true;
      return true;
    }
  }

  cublasLtMatmulHeuristicResult_t heur[12];
  int found = 0;
  if (cublasLtMatmulAlgoGetHeuristic(h.lt, h.lt_desc, layA, layB, layC, layC,
                                     h.lt_pref, 12, heur, &found) == CUBLAS_STATUS_SUCCESS && found > 0) {
    int pick = 0;
    for (int i = 0; i < found; ++i) {
      int aid = -1;
      cublasLtMatmulAlgoConfigGetAttribute(&heur[i].algo, CUBLASLT_ALGO_CONFIG_ID, &aid, sizeof(aid), nullptr);
      if (aid != 34 && aid != 21 && aid != 6) { pick = i; break; }
    }
    cache.algo = heur[pick].algo;
    cache.valid = true;
    return true;
  }
  return false;
}

inline bool trailing_gemm_lt(HalfLU &h, int M, int N, int K,
                             const void *dA, int lda, const void *dB, int ldb,
                             void *dC, int ldc, LtAlgoCache &cache) {
  const float fm1 = -1.f, fone = 1.f;
  cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layC = nullptr;
  bool ok = cublasLtMatrixLayoutCreate(&layA, CUDA_R_16F, M, K, lda) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatrixLayoutCreate(&layB, CUDA_R_16F, K, N, ldb) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatrixLayoutCreate(&layC, CUDA_R_16F, M, N, ldc) == CUBLAS_STATUS_SUCCESS;
  if (ok) {
    if (select_lt_algo(h, layA, layB, layC, M, N, K, ldc, cache)) {
      ok = cublasLtMatmul(h.lt, h.lt_desc, &fm1, dA, layA, dB, layB, &fone,
                          dC, layC, dC, layC, &cache.algo, nullptr, 0, h.stream) == CUBLAS_STATUS_SUCCESS;
    } else {
      // Degenerate tail fallback
      cublasSetMathMode(h.blas, CUBLAS_DEFAULT_MATH);
      ok = cublasGemmEx(h.blas, CUBLAS_OP_N, CUBLAS_OP_N, M, N, K, &fm1, dA, CUDA_R_16F, lda,
                        dB, CUDA_R_16F, ldb, &fone, dC, CUDA_R_16F, ldc, CUBLAS_COMPUTE_32F,
                        CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS;
      cublasSetMathMode(h.blas, CUBLAS_TF32_TENSOR_OP_MATH);
    }
  }
  if (layA) cublasLtMatrixLayoutDestroy(layA);
  if (layB) cublasLtMatrixLayoutDestroy(layB);
  if (layC) cublasLtMatrixLayoutDestroy(layC);
  return ok;
}

// Blocked LU of the FP16 matrix in place. Returns false on any cuBLAS status, panel info != 0, or CUDA error.
inline bool factor(HalfLU &h) {
  const int n = h.n;
  const cuComplex one = make_cuComplex(1.f, 0.f);
  cublasSetMathMode(h.blas, CUBLAS_TF32_TENSOR_OP_MATH);
  if (cudaMemsetAsync(h.info, 0, sizeof(int), h.stream) != cudaSuccess) return false;
  LtAlgoCache lt_cache;

  for (int k = 0; k < n; k += h.nb) {
    const int m = n - k, w = std::min(h.nb, m);
    __half2 *Akk = h.A + static_cast<size_t>(k) + static_cast<size_t>(k) * n;
    k_h2f<<<blocks_for(static_cast<size_t>(m) * w), 256, 0, h.stream>>>(Akk, n, h.panel, m, m, w);

    if (!rec_panel_bin(h, h.panel, m, m, 0, w, k)) return false;
    k_abs_piv<<<(w + 255) / 256, 256, 0, h.stream>>>(h.ppiv, h.piv, k, w);

    k_f2h_copy_l11<<<blocks_for(static_cast<size_t>(m) * w), 256, 0, h.stream>>>(
        h.panel, m, Akk, n, h.l11, m, w);

    const int mr = m - w;
    __half2 *abig_ptr = reinterpret_cast<__half2 *>(h.panel);
    if (mr > 0) {
      k_build_abig_from_A<<<blocks_for(static_cast<size_t>(mr) * w), 256, 0, h.stream>>>(
          Akk + w, n, mr, w, abig_ptr);
    }

    for (int c = k + w; c < n; c += h.tc) {
      const int wc = std::min(h.tc, n - c);
      __half2 *A12 = h.A + static_cast<size_t>(k) + static_cast<size_t>(c) * n;
      k_swap_cols<<<(wc + 127) / 128, 128, 0, h.stream>>>(h.A, n, c, wc, h.piv, k, w);
      k_h2f<<<blocks_for(static_cast<size_t>(w) * wc), 256, 0, h.stream>>>(A12, n, h.wu, w, w, wc);
      if (cublasCtrsm(h.blas, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_UNIT, w, wc, &one,
                      h.l11, w, h.wu, w) != CUBLAS_STATUS_SUCCESS) return false;
      if (mr > 0) {
        __half2 *A22 = h.A + static_cast<size_t>(k + w) + static_cast<size_t>(c) * n;
        k_f2h_and_bbig<<<blocks_for(static_cast<size_t>(w) * wc), 256, 0, h.stream>>>(
            h.wu, A12, n, h.bbig, w, wc);
        if (!trailing_gemm_lt(h, 2 * mr, wc, 2 * w, abig_ptr, 2 * mr, h.bbig, 2 * w, A22, 2 * n, lt_cache))
          return false;
      } else {
        k_f2h<<<blocks_for(static_cast<size_t>(w) * wc), 256, 0, h.stream>>>(h.wu, w, A12, n, w, wc);
      }
    }
  }

  int final_info = 0;
  if (cudaMemcpyAsync(&final_info, h.info, sizeof(int), cudaMemcpyDeviceToHost, h.stream) != cudaSuccess)
    return false;
  const cudaError_t e1 = cudaGetLastError();
  const cudaError_t e2 = cudaStreamSynchronize(h.stream);
  return e1 == cudaSuccess && e2 == cudaSuccess && final_info == 0;
}

// B (n x nrhs, leading dimension n, FP32 complex, device) <- A^-1 B using the FP16 factors. Plain FP32 solves.
inline bool solve(HalfLU &h, cuComplex *B, int nrhs) {
  const int n = h.n;
  const cuComplex one = make_cuComplex(1.f, 0.f), minus_one = make_cuComplex(-1.f, 0.f);
  cublasSetMathMode(h.blas, CUBLAS_DEFAULT_MATH);
  for (int k = 0; k < n; k += h.nb) {                      // forward: b <- L_k^-1 P_k b
    const int m = n - k, w = std::min(h.nb, m);
    k_swap_rhs<<<(nrhs + 63) / 64, 64, 0, h.stream>>>(B, n, nrhs, h.piv, k, w);
    const __half2 *Akk = h.A + static_cast<size_t>(k) + static_cast<size_t>(k) * n;
    k_h2f<<<blocks_for(static_cast<size_t>(m) * w), 256, 0, h.stream>>>(Akk, n, h.panel, m, m, w);
    if (cublasCtrsm(h.blas, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_UNIT, w, nrhs, &one,
                    h.panel, m, B + k, n) != CUBLAS_STATUS_SUCCESS) return false;
    if (m > w &&
        cublasCgemm(h.blas, CUBLAS_OP_N, CUBLAS_OP_N, m - w, nrhs, w, &minus_one, h.panel + w, m, B + k, n, &one,
                    B + k + w, n) != CUBLAS_STATUS_SUCCESS) return false;
  }
  const int last = ((n - 1) / h.nb) * h.nb;
  // h.panel (size n * nb complex) is idle during the U12 gemm loop.
  const size_t u12_elems = static_cast<size_t>(n) * h.nb;
  for (int k = last; k >= 0; k -= h.nb) {                  // backward: U
    const int w = std::min(h.nb, n - k), rest = n - k - w;
    if (rest > 0) {
      const int chunk = static_cast<int>(std::min<size_t>(rest, u12_elems / w));
      for (int c = 0; c < rest; c += chunk) {
        const int cw = std::min(chunk, rest - c);
        const __half2 *U12 = h.A + static_cast<size_t>(k) + static_cast<size_t>(k + w + c) * n;
        k_h2f<<<blocks_for(static_cast<size_t>(w) * cw), 256, 0, h.stream>>>(U12, n, h.panel, w, w, cw);
        if (cublasCgemm(h.blas, CUBLAS_OP_N, CUBLAS_OP_N, w, nrhs, cw, &minus_one, h.panel, w, B + k + w + c, n, &one,
                        B + k, n) != CUBLAS_STATUS_SUCCESS) return false;
      }
    }
    const __half2 *Akk = h.A + static_cast<size_t>(k) + static_cast<size_t>(k) * n;
    k_h2f<<<blocks_for(static_cast<size_t>(w) * w), 256, 0, h.stream>>>(Akk, n, h.panel, w, w, w);
    if (cublasCtrsm(h.blas, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, w, nrhs, &one,
                    h.panel, w, B + k, n) != CUBLAS_STATUS_SUCCESS) return false;
  }
  const cudaError_t e1 = cudaGetLastError();
  const cudaError_t e2 = cudaStreamSynchronize(h.stream);
  return e1 == cudaSuccess && e2 == cudaSuccess;
}

}  // namespace half_lu
