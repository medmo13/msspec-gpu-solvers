// l-Partitioned 2x2 Block Dense LU with Deep-K INT8_TN Schur Complement
// for the MsSpec V2 GPU solver (lblock_fp16_int8 only; never refined).
//
// Exploits angular-momentum |t_l| decay in the multiple-scattering operator A = I - T G_0:
//   * Partition channels into L (all emitter-atom channels + strong non-emitter |t_l| > tau)
//     and H (weak non-emitter channels |t_l| <= tau) via permutation P.
//   * Assemble directly into permuted blocks without ever allocating 4 n^2 FP16:
//       - S_LL (n_L x n_L, FP16 __half2, column-major)
//       - A_LH_h16 (n_L x n_H, FP16 __half2, column-major, scaled by d_eq_H on cols)
//       - A_HL_i8 (K_pad x n_L_pad, INT8 col-scaled, scaled by 1/d_eq_H on rows)
//       - Skip A_HH ~= I (0 bytes, saves alpha^2 assembly + alpha^3 + 3 alpha^2 (1-alpha) LU FLOPs).
//   * Compute Schur complement S_LL -= A_LH * A_HL in balanced row strips (chunked quant-transpose
//     of A_LH to keep peak VRAM well under 3.2 GiB at n=28383) using 64-aligned monolithic deep-K
//     cublasLtMatmul INT8_TN (CUDA_R_8I -> CUDA_R_32I, CUBLAS_COMPUTE_32I, 0 B workspace,
//     42-45.5 TOP/s on GA107) + fused FP32 dequant into FP16 S_LL.
//   * Free A_LH and Schur temporaries BEFORE allocating half_lu workspace for the smaller n_L x n_L
//     FP16 dense LU on S_LL (reusing S_LL in place, inheriting all Tier 1 + Tier 2 half_lu opts).
//   * Back-substitute X_H = -A_HL * X_L directly from quantized A_HL_i8 and unpermute via P^T.
//
// Environment control (single override knob):
//   MSSPEC_V2_LBLOCK_TAU    double threshold on |t_l| (default 2.5e-2; set 0 to disable lblock
//                           and fall back to uniform FP16 half_lu; e.g. 5e-3 for stricter partition).
#pragma once

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuComplex.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <type_traits>
#include <vector>

namespace lblock_lu {

static_assert(sizeof(char2) == 2, "char2 must be 2 bytes");
static_assert(std::is_signed<decltype(char2::x)>::value, "char2 components must be signed");

inline int align64(int x) { return (x + 63) & ~63; }

__device__ __forceinline__ void atomicMaxFloatPos(float *addr, float val) {
  if (val <= 0.0f) return;
  atomicMax(reinterpret_cast<int *>(addr), __float_as_int(val));
}

// Exact same scattering sum G_0 * (4 pi i * att) as v2_assemble_elem in msspec_v2_gpu.cu.
__device__ __forceinline__ cuComplex eval_scattering_g0(
    int atom, int lrow, int mrow, int gntcol,
    int lcol, int mcol, int ind,
    int nl, int ngaunt, int maxlocal,
    const cuComplex *__restrict__ ypair,
    const cuComplex *__restrict__ hpair,
    const cuComplex *__restrict__ attpair,
    const float *__restrict__ gnt) {
  const int l_stride = 2 * nl + 1;
  const int m_stride = 4 * nl + 1;
  const size_t y_atom_offset = static_cast<size_t>(atom - 1) * l_stride * m_stride;
  const size_t h_atom_offset = static_cast<size_t>(atom - 1) * l_stride;
  const int m = mcol - mrow;
  const int abs_m = abs(m);
  float sum_real = 0.0f;
  float sum_imag = 0.0f;
  for (int l = abs(lrow - lcol); l <= lrow + lcol; l += 2) {
    if (abs_m > l) continue;
    const cuComplex h = hpair[h_atom_offset + l];
    const cuComplex y = ypair[y_atom_offset + static_cast<size_t>(m + 2 * nl) * l_stride + l];
    const size_t g_index = static_cast<size_t>(l) +
        static_cast<size_t>(ngaunt + 1) *
            (static_cast<size_t>(ind - 1) + static_cast<size_t>(maxlocal) * static_cast<size_t>(gntcol - 1));
    const float coefficient = gnt[g_index];
    const float product_real = h.x * y.x - h.y * y.y;
    const float product_imag = h.x * y.y + h.y * y.x;
    float phase_real = product_real;
    float phase_imag = product_imag;
    const int lm4 = l & 3;
    if (lm4 == 1) {
      phase_real = -product_imag;
      phase_imag = product_real;
    } else if (lm4 == 2) {
      phase_real = -product_real;
      phase_imag = -product_imag;
    } else if (lm4 == 3) {
      phase_real = product_imag;
      phase_imag = -product_real;
    }
    sum_real += phase_real * coefficient;
    sum_imag += phase_imag * coefficient;
  }
  const float scale = attpair[atom - 1].x * 12.566370614359172f;
  return make_cuComplex(-sum_imag * scale, sum_real * scale);
}

// 2D-grid assembly of L-rows x nc_L L-columns directly into FP16 S_LL (n_L x n_L, col-major).
__global__ void k_assemble_LL(
    int n_L, int absorber, int nl, int ngaunt, int maxlocal,
    const int *__restrict__ L_atom, const int *__restrict__ L_l,
    const int *__restrict__ L_m, const int *__restrict__ L_gntcol,
    const cuComplex *__restrict__ L_tlk,
    const int *__restrict__ col_l, const int *__restrict__ col_m,
    const int *__restrict__ col_ind, const int *__restrict__ col_slot,
    const cuComplex *__restrict__ ypair, const cuComplex *__restrict__ hpair,
    const cuComplex *__restrict__ attpair, const float *__restrict__ gnt,
    __half2 *__restrict__ S_LL) {
  const int r_L = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (r_L >= n_L) return;
  const int j = static_cast<int>(blockIdx.y);
  const int c_L = col_slot[j];
  const int atom = L_atom[r_L];
  const size_t dst_idx = static_cast<size_t>(r_L) + static_cast<size_t>(c_L) * static_cast<size_t>(n_L);
  if (atom == absorber) {
    S_LL[dst_idx] = __floats2half2_rn(r_L == c_L ? 1.0f : 0.0f, 0.0f);
    return;
  }
  const cuComplex scat = eval_scattering_g0(
      atom, L_l[r_L], L_m[r_L], L_gntcol[r_L],
      col_l[j], col_m[j], col_ind[j],
      nl, ngaunt, maxlocal, ypair, hpair, attpair, gnt);
  const cuComplex tlk = L_tlk[r_L];
  float res_re = -(tlk.x * scat.x - tlk.y * scat.y);
  float res_im = -(tlk.x * scat.y + tlk.y * scat.x);
  if (r_L == c_L) res_re += 1.0f;
  S_LL[dst_idx] = __floats2half2_rn(res_re, res_im);
}

// 2D-grid assembly of H-rows x nc_L L-columns into FP32 staging tile d_tile_HL (n_H x nc_L, col-major),
// pre-divided by d_eq_H[q] via H_tlk_eq[q] = tlk[q] / d_eq_H[q].
__global__ void k_assemble_HL(
    int n_H, int absorber, int nl, int ngaunt, int maxlocal,
    const int *__restrict__ H_atom, const int *__restrict__ H_l,
    const int *__restrict__ H_m, const int *__restrict__ H_gntcol,
    const cuComplex *__restrict__ H_tlk_eq,
    const int *__restrict__ col_l, const int *__restrict__ col_m,
    const int *__restrict__ col_ind,
    const cuComplex *__restrict__ ypair, const cuComplex *__restrict__ hpair,
    const cuComplex *__restrict__ attpair, const float *__restrict__ gnt,
    cuComplex *__restrict__ tile_HL) {
  const int q = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (q >= n_H) return;
  const int j = static_cast<int>(blockIdx.y);
  const size_t elem = static_cast<size_t>(q) + static_cast<size_t>(j) * static_cast<size_t>(n_H);
  const int atom = H_atom[q];
  if (atom == absorber) {
    tile_HL[elem] = make_cuComplex(0.0f, 0.0f);
    return;
  }
  const cuComplex scat = eval_scattering_g0(
      atom, H_l[q], H_m[q], H_gntcol[q],
      col_l[j], col_m[j], col_ind[j],
      nl, ngaunt, maxlocal, ypair, hpair, attpair, gnt);
  const cuComplex tlk = H_tlk_eq[q];
  tile_HL[elem] = make_cuComplex(-(tlk.x * scat.x - tlk.y * scat.y),
                                 -(tlk.x * scat.y + tlk.y * scat.x));
}

// Per-column INT8 quantization of tile_HL (n_H x nc_L) directly into A_HL_i8 (K_pad x n_L_pad).
// One block (256 threads) per column j in [0, nc_L).
__global__ void k_quant_HL_cols(
    int n_H, int nc_L, int K_pad,
    const cuComplex *__restrict__ tile_HL,
    const int *__restrict__ col_slot,
    int8_t *__restrict__ A_HL_i8,
    float *__restrict__ s_HL) {
  const int j = blockIdx.x;
  if (j >= nc_L) return;
  __shared__ float sm[256];
  const cuComplex *src = tile_HL + static_cast<size_t>(j) * static_cast<size_t>(n_H);
  float mx = 0.0f;
  for (int q = threadIdx.x; q < n_H; q += blockDim.x) {
    const cuComplex v = src[q];
    mx = fmaxf(mx, fmaxf(fabsf(v.x), fabsf(v.y)));
  }
  sm[threadIdx.x] = mx;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (threadIdx.x < s) sm[threadIdx.x] = fmaxf(sm[threadIdx.x], sm[threadIdx.x + s]);
    __syncthreads();
  }
  const float max_v = sm[0];
  const int c_L = col_slot[j];
  if (threadIdx.x == 0) s_HL[c_L] = (max_v > 0.0f) ? (max_v / 127.0f) : 0.0f;
  const float inv = (max_v > 0.0f) ? (127.0f / max_v) : 0.0f;

  int8_t *dst_col = A_HL_i8 + static_cast<size_t>(c_L) * static_cast<size_t>(K_pad);
  char2 *dst_c2 = reinterpret_cast<char2 *>(dst_col);
  for (int q = threadIdx.x; q < n_H; q += blockDim.x) {
    const cuComplex v = src[q];
    const int qr = max(-127, min(127, __float2int_rn(v.x * inv)));
    const int qi = max(-127, min(127, __float2int_rn(v.y * inv)));
    dst_c2[q] = make_char2(static_cast<signed char>(qr), static_cast<signed char>(qi));
  }
  for (int p = 2 * n_H + threadIdx.x; p < K_pad; p += blockDim.x) {
    dst_col[p] = 0;
  }
}

// 2D-grid assembly of L-rows x nc_H H-columns directly into FP16 A_LH_h16 (n_L x n_H, col-major),
// pre-multiplied by d_eq_H[c_H] on columns.
__global__ void k_assemble_LH(
    int n_L, int absorber, int nl, int ngaunt, int maxlocal,
    const int *__restrict__ L_atom, const int *__restrict__ L_l,
    const int *__restrict__ L_m, const int *__restrict__ L_gntcol,
    const cuComplex *__restrict__ L_tlk,
    const int *__restrict__ col_l, const int *__restrict__ col_m,
    const int *__restrict__ col_ind, const int *__restrict__ col_slot,
    const float *__restrict__ eq_H,
    const cuComplex *__restrict__ ypair, const cuComplex *__restrict__ hpair,
    const cuComplex *__restrict__ attpair, const float *__restrict__ gnt,
    __half2 *__restrict__ A_LH_h16) {
  const int r_L = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (r_L >= n_L) return;
  const int j = static_cast<int>(blockIdx.y);
  const int c_H = col_slot[j];
  const size_t dst_idx = static_cast<size_t>(r_L) + static_cast<size_t>(c_H) * static_cast<size_t>(n_L);
  const int atom = L_atom[r_L];
  if (atom == absorber) {
    A_LH_h16[dst_idx] = __floats2half2_rn(0.0f, 0.0f);
    return;
  }
  const cuComplex scat = eval_scattering_g0(
      atom, L_l[r_L], L_m[r_L], L_gntcol[r_L],
      col_l[j], col_m[j], col_ind[j],
      nl, ngaunt, maxlocal, ypair, hpair, attpair, gnt);
  const cuComplex tlk = L_tlk[r_L];
  const float eq = eq_H[c_H];
  const float res_re = -(tlk.x * scat.x - tlk.y * scat.y) * eq;
  const float res_im = -(tlk.x * scat.y + tlk.y * scat.x) * eq;
  A_LH_h16[dst_idx] = __floats2half2_rn(res_re, res_im);
}

// Coalesced per-row max over column-major FP16 A_LH_h16 (n_L x n_H).
__global__ void k_row_max_LH(
    int n_L, int n_H, const __half2 *__restrict__ A_LH_h16, float *__restrict__ row_max) {
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= n_L) return;
  const int k0 = static_cast<int>((static_cast<size_t>(blockIdx.y) * n_H) / gridDim.y);
  const int k1 = static_cast<int>((static_cast<size_t>(blockIdx.y + 1) * n_H) / gridDim.y);
  float mx = 0.0f;
  for (int k = k0; k < k1; ++k) {
    const __half2 v = A_LH_h16[static_cast<size_t>(r) + static_cast<size_t>(k) * static_cast<size_t>(n_L)];
    mx = fmaxf(mx, fmaxf(fabsf(__low2float(v)), fabsf(__high2float(v))));
  }
  atomicMaxFloatPos(&row_max[r], mx);
}

__global__ void k_finalize_scale_LH(
    int n_L, const float *__restrict__ row_max,
    float *__restrict__ s_LH, float *__restrict__ inv_s_LH) {
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= n_L) return;
  const float mx = row_max[r];
  s_LH[r] = (mx > 0.0f) ? (mx / 127.0f) : 0.0f;
  inv_s_LH[r] = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
}

// Bank-conflict-free 32x32 shared-memory tiled quantize + transpose of A_LH_h16[i0..i0+m_rows, 0..n_H)
// into A_LH_T_i8 (K_pad x M_strip, col-major int8_t), with zero-padding in [2*n_H..K_pad) and [2*m_rows..M_strip).
//   Col 2*r   of A_LH_T_i8: (Re, -Im)  -> dot with (Re, Im) gives Re(A_LH * A_HL)
//   Col 2*r+1 of A_LH_T_i8: (Im,  Re)  -> dot with (Re, Im) gives Im(A_LH * A_HL)
__global__ void k_quant_transpose_LH_strip(
    int n_L, int n_H, int i0, int m_rows, int K_pad, int M_strip,
    const __half2 *__restrict__ A_LH_h16,
    const float *__restrict__ inv_s_LH,
    int8_t *__restrict__ A_LH_T_i8) {
  __shared__ char2 sm_re[32][33];
  __shared__ char2 sm_im[32][33];

  const int r_blk = blockIdx.x * 32;
  const int k_blk = blockIdx.y * 32;
  const int tx = threadIdx.x;
  const int r_in = r_blk + tx;
  const float inv = (r_in < m_rows) ? inv_s_LH[i0 + r_in] : 0.0f;

  #pragma unroll
  for (int s = 0; s < 4; ++s) {
    const int ty = threadIdx.y + s * 8;
    const int k_in = k_blk + ty;
    if (r_in < m_rows && k_in < n_H) {
      const __half2 v = A_LH_h16[static_cast<size_t>(i0 + r_in) +
                                 static_cast<size_t>(k_in) * static_cast<size_t>(n_L)];
      const int qa = max(-127, min(127, __float2int_rn(__low2float(v) * inv)));
      const int qb = max(-127, min(127, __float2int_rn(__high2float(v) * inv)));
      sm_re[tx][ty] = make_char2(static_cast<signed char>(qa), static_cast<signed char>(-qb));
      sm_im[tx][ty] = make_char2(static_cast<signed char>(qb), static_cast<signed char>(qa));
    } else {
      sm_re[tx][ty] = make_char2(0, 0);
      sm_im[tx][ty] = make_char2(0, 0);
    }
  }
  __syncthreads();

  const int K_half = K_pad >> 1;
  const int M_half = M_strip >> 1;
  const int k_out = k_blk + tx;
  if (k_out < K_half) {
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
      const int ty = threadIdx.y + s * 8;
      const int r_out = r_blk + ty;
      if (r_out < M_half) {
        char2 *col0 = reinterpret_cast<char2 *>(
            A_LH_T_i8 + static_cast<size_t>(2 * r_out) * static_cast<size_t>(K_pad));
        char2 *col1 = reinterpret_cast<char2 *>(
            A_LH_T_i8 + static_cast<size_t>(2 * r_out + 1) * static_cast<size_t>(K_pad));
        col0[k_out] = sm_re[ty][tx];
        col1[k_out] = sm_im[ty][tx];
      }
    }
  }
}

// Fused 2D-grid INT32 -> FP32 dequant + subtraction into FP16 S_LL[i0..i0+m_rows, c0..c0+wc).
// acc has layout M_strip x N_pad (col-major int32_t, M_strip multiple of 64 -> 8-byte aligned columns).
__global__ void k_dequant_sub_sll(
    int n_L, int i0, int m_rows, int c0, int M_strip,
    const int32_t *__restrict__ acc,
    const float *__restrict__ s_LH,
    const float *__restrict__ s_HL,
    __half2 *__restrict__ S_LL) {
  const int r = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (r >= m_rows) return;
  const int jl = static_cast<int>(blockIdx.y);
  const int i = i0 + r;
  const int j = c0 + jl;
  const int2 a2 = reinterpret_cast<const int2 *>(
      acc + static_cast<size_t>(jl) * static_cast<size_t>(M_strip))[r];
  const float sc = s_LH[i] * s_HL[j];
  const size_t idx = static_cast<size_t>(i) + static_cast<size_t>(j) * static_cast<size_t>(n_L);
  const __half2 cur = S_LL[idx];
  S_LL[idx] = __floats2half2_rn(
      __low2float(cur) - static_cast<float>(a2.x) * sc,
      __high2float(cur) - static_cast<float>(a2.y) * sc);
}

// Back-substitution X_H = -diag(eq_H) * (A_HL_tilde * X_L) directly from INT8 A_HL_i8.
// Handles up to 16 RHS columns per launch; caller loops r0 += 16 if nrhs > 16.
__global__ void k_backsub_XH(
    int n_H, int n_L, int K_pad, int nrhs_chunk, int r0,
    const int8_t *__restrict__ A_HL_i8,
    const float *__restrict__ s_HL,
    const float *__restrict__ eq_H,
    const cuComplex *__restrict__ X_L,
    cuComplex *__restrict__ X_H) {
  constexpr int JB = 64;
  constexpr int MAX_R = 16;
  __shared__ cuComplex sm_x[JB][MAX_R];

  const int q = blockIdx.x * blockDim.x + threadIdx.x;
  float acc_re[MAX_R];
  float acc_im[MAX_R];
  #pragma unroll
  for (int r = 0; r < MAX_R; ++r) {
    acc_re[r] = 0.0f;
    acc_im[r] = 0.0f;
  }

  for (int j0 = 0; j0 < n_L; j0 += JB) {
    const int jn = min(JB, n_L - j0);
    const int tot = jn * nrhs_chunk;
    for (int idx = threadIdx.x; idx < tot; idx += blockDim.x) {
      const int jl = idx % jn;
      const int rl = idx / jn;
      const int j = j0 + jl;
      const float sc = s_HL[j];
      const cuComplex xv = X_L[static_cast<size_t>(j) + static_cast<size_t>(r0 + rl) * static_cast<size_t>(n_L)];
      sm_x[jl][rl] = make_cuComplex(xv.x * sc, xv.y * sc);
    }
    __syncthreads();

    if (q < n_H) {
      for (int jl = 0; jl < jn; ++jl) {
        const char2 a8 = reinterpret_cast<const char2 *>(
            A_HL_i8 + static_cast<size_t>(j0 + jl) * static_cast<size_t>(K_pad))[q];
        const float ar = static_cast<float>(a8.x);
        const float ai = static_cast<float>(a8.y);
        for (int rl = 0; rl < nrhs_chunk; ++rl) {
          const cuComplex xs = sm_x[jl][rl];
          acc_re[rl] += ar * xs.x - ai * xs.y;
          acc_im[rl] += ar * xs.y + ai * xs.x;
        }
      }
    }
    __syncthreads();
  }

  if (q < n_H) {
    const float neg_eq = -eq_H[q];
    for (int rl = 0; rl < nrhs_chunk; ++rl) {
      X_H[static_cast<size_t>(q) + static_cast<size_t>(r0 + rl) * static_cast<size_t>(n_H)] =
          make_cuComplex(neg_eq * acc_re[rl], neg_eq * acc_im[rl]);
    }
  }
}

struct LBlockLU {
  static constexpr double kDefaultTau = 2.5e-2;
  static constexpr int kMaxStripRows = 8192;

  int n = 0, n_L = 0, n_H = 0;
  int K_pad = 0, n_L_pad = 0;
  int maxlocal = 0;
  double tau = 0.0;

  cudaStream_t stream = nullptr;   // not owned
  cublasHandle_t blas = nullptr;   // not owned
  cublasLtHandle_t lt = nullptr;   // not owned (or owned if owns_lt)
  bool owns_lt = false;

  // Host permutation tables:
  //   perm_L[r_L] = original index in [0, n)
  //   perm_H[q]   = original index in [0, n)
  //   slot[i]     = >=0 (index in L) or -(q+1) (index q in H)
  std::vector<int> perm_L;
  std::vector<int> perm_H;
  std::vector<int> slot;

  // Core block buffers:
  __half2 *S_LL = nullptr;      // n_L x n_L FP16 (4 n_L^2 bytes)
  __half2 *A_LH_h16 = nullptr;  // n_L x n_H FP16 (freed right after Schur)
  int8_t *A_HL_i8 = nullptr;    // K_pad x n_L_pad INT8 (kept through backsub)
  float *d_scale_HL = nullptr;  // n_L_pad floats
  float *d_eq_H = nullptr;      // n_H floats

  // Assembly-only buffers (freed right before Schur):
  cuComplex *d_tile_HL = nullptr;   // n_H x maxlocal FP32
  int *d_L_atom = nullptr, *d_L_l = nullptr, *d_L_m = nullptr, *d_L_gntcol = nullptr;
  cuComplex *d_L_tlk = nullptr;
  int *d_H_atom = nullptr, *d_H_l = nullptr, *d_H_m = nullptr, *d_H_gntcol = nullptr;
  cuComplex *d_H_tlk_eq = nullptr;
  int *d_col_tmp[2] = {nullptr, nullptr};  // 2 slots of 8 * maxlocal ints (matches v2_slots[2])
  int *h_col_tmp[2] = {nullptr, nullptr};  // 2 slots of 8 * maxlocal ints pinned host staging
};

inline void release_assembly_aux(LBlockLU &lb) {
  for (int s = 0; s < 2; ++s) {
    if (lb.h_col_tmp[s]) { cudaFreeHost(lb.h_col_tmp[s]); lb.h_col_tmp[s] = nullptr; }
    if (lb.d_col_tmp[s]) { cudaFree(lb.d_col_tmp[s]); lb.d_col_tmp[s] = nullptr; }
  }
  auto dfree = [](auto *&p) {
    if (p) { cudaFree(p); p = nullptr; }
  };
  dfree(lb.d_tile_HL);
  dfree(lb.d_L_atom); dfree(lb.d_L_l); dfree(lb.d_L_m); dfree(lb.d_L_gntcol); dfree(lb.d_L_tlk);
  dfree(lb.d_H_atom); dfree(lb.d_H_l); dfree(lb.d_H_m); dfree(lb.d_H_gntcol); dfree(lb.d_H_tlk_eq);
}

inline void release(LBlockLU &lb) {
  release_assembly_aux(lb);
  if (lb.S_LL) cudaFree(lb.S_LL);
  if (lb.A_LH_h16) cudaFree(lb.A_LH_h16);
  if (lb.A_HL_i8) cudaFree(lb.A_HL_i8);
  if (lb.d_scale_HL) cudaFree(lb.d_scale_HL);
  if (lb.d_eq_H) cudaFree(lb.d_eq_H);
  if (lb.owns_lt && lb.lt) cublasLtDestroy(lb.lt);
  lb = LBlockLU{};
}

// Parse MSSPEC_V2_LBLOCK_TAU from environment (default 2.5e-2 when unset/empty; 0 disables lblock).
inline double env_tau() {
  const char *s = std::getenv("MSSPEC_V2_LBLOCK_TAU");
  if (!s || !s[0]) return LBlockLU::kDefaultTau;
  char *end = nullptr;
  const double v = std::strtod(s, &end);
  return (end != s && v > 0.0) ? v : 0.0;
}

// Partition channels into L / H and allocate assembly buffers.
// Returns true with out_activated=false on trivial partition (clean fallback to half_lu).
// Returns false only on actual CUDA/cuBLASLt allocation failure.
inline bool init(
    LBlockLU &lb, int n, int maxlocal, double tau,
    const int *row_atom, const int *row_l, const int *row_m,
    const int *row_gntcol, const cuDoubleComplex *row_tlk,
    cudaStream_t stream, cublasHandle_t blas, cublasLtHandle_t ext_lt,
    bool &out_activated) {
  out_activated = false;
  release(lb);

  if (tau <= 0.0 || n <= 64) return true;

  const int emitter_atom = row_atom[0];
  std::vector<int> perm_L, perm_H, slot(n);
  perm_L.reserve(n);
  perm_H.reserve(n);

  double max_t_H = 0.0;
  for (int i = 0; i < n; ++i) {
    const double mag = std::hypot(row_tlk[i].x, row_tlk[i].y);
    if (row_atom[i] != emitter_atom && mag <= tau) {
      slot[i] = -(static_cast<int>(perm_H.size()) + 1);
      perm_H.push_back(i);
      if (mag > max_t_H) max_t_H = mag;
    } else {
      slot[i] = static_cast<int>(perm_L.size());
      perm_L.push_back(i);
    }
  }

  const int n_L = static_cast<int>(perm_L.size());
  const int n_H = static_cast<int>(perm_H.size());
  if (n_H < 32 || n_L < 32) return true;

  lb.n = n;
  lb.n_L = n_L;
  lb.n_H = n_H;
  lb.K_pad = align64(2 * n_H);
  lb.n_L_pad = align64(n_L);
  lb.maxlocal = maxlocal;
  lb.tau = tau;
  lb.stream = stream;
  lb.blas = blas;
  if (ext_lt != nullptr) {
    lb.lt = ext_lt;
    lb.owns_lt = false;
  } else {
    if (cublasLtCreate(&lb.lt) != CUBLAS_STATUS_SUCCESS) {
      release(lb);
      return false;
    }
    lb.owns_lt = true;
  }
  lb.perm_L = std::move(perm_L);
  lb.perm_H = std::move(perm_H);
  lb.slot = std::move(slot);

  std::vector<int> h_La(n_L), h_Ll(n_L), h_Lm(n_L), h_Lg(n_L);
  std::vector<cuComplex> h_Lt(n_L);
  for (int r = 0; r < n_L; ++r) {
    const int i = lb.perm_L[r];
    h_La[r] = row_atom[i];
    h_Ll[r] = row_l[i];
    h_Lm[r] = row_m[i];
    h_Lg[r] = row_gntcol[i];
    h_Lt[r] = make_cuComplex(static_cast<float>(row_tlk[i].x), static_cast<float>(row_tlk[i].y));
  }

  std::vector<int> h_Ha(n_H), h_Hl(n_H), h_Hm(n_H), h_Hg(n_H);
  std::vector<cuComplex> h_Ht_eq(n_H);
  std::vector<float> h_eq_H(n_H);
  for (int q = 0; q < n_H; ++q) {
    const int i = lb.perm_H[q];
    h_Ha[q] = row_atom[i];
    h_Hl[q] = row_l[i];
    h_Hm[q] = row_m[i];
    h_Hg[q] = row_gntcol[i];
    const double re = row_tlk[i].x, im = row_tlk[i].y;
    const double mag = std::hypot(re, im);
    if (max_t_H > 0.0 && mag > 0.0) {
      const double d = std::sqrt(mag / max_t_H);
      h_eq_H[q] = static_cast<float>(d);
      h_Ht_eq[q] = make_cuComplex(static_cast<float>(re / d), static_cast<float>(im / d));
    } else if (max_t_H > 0.0) {
      h_eq_H[q] = 0.0f;
      h_Ht_eq[q] = make_cuComplex(0.0f, 0.0f);
    } else {
      h_eq_H[q] = 1.0f;
      h_Ht_eq[q] = make_cuComplex(static_cast<float>(re), static_cast<float>(im));
    }
  }

  const size_t sll_bytes = 4ULL * static_cast<size_t>(n_L) * static_cast<size_t>(n_L);
  const size_t alh_bytes = 4ULL * static_cast<size_t>(n_L) * static_cast<size_t>(n_H);
  const size_t ahl_bytes = static_cast<size_t>(lb.K_pad) * static_cast<size_t>(lb.n_L_pad);
  const size_t thl_bytes = static_cast<size_t>(n_H) * static_cast<size_t>(maxlocal) * sizeof(cuComplex);
  const size_t col_tmp_bytes = 8ULL * static_cast<size_t>(maxlocal) * sizeof(int);

  bool ok =
      cudaMalloc(reinterpret_cast<void **>(&lb.S_LL), sll_bytes) == cudaSuccess &&
      cudaMalloc(reinterpret_cast<void **>(&lb.A_LH_h16), alh_bytes) == cudaSuccess &&
      cudaMalloc(reinterpret_cast<void **>(&lb.A_HL_i8), ahl_bytes) == cudaSuccess &&
      cudaMalloc(reinterpret_cast<void **>(&lb.d_scale_HL), static_cast<size_t>(lb.n_L_pad) * sizeof(float)) == cudaSuccess &&
      cudaMalloc(reinterpret_cast<void **>(&lb.d_eq_H), static_cast<size_t>(n_H) * sizeof(float)) == cudaSuccess &&
      cudaMalloc(reinterpret_cast<void **>(&lb.d_tile_HL), thl_bytes) == cudaSuccess &&
      cudaMalloc(reinterpret_cast<void **>(&lb.d_L_atom), static_cast<size_t>(n_L) * sizeof(int)) == cudaSuccess &&
      cudaMalloc(reinterpret_cast<void **>(&lb.d_L_l), static_cast<size_t>(n_L) * sizeof(int)) == cudaSuccess &&
      cudaMalloc(reinterpret_cast<void **>(&lb.d_L_m), static_cast<size_t>(n_L) * sizeof(int)) == cudaSuccess &&
      cudaMalloc(reinterpret_cast<void **>(&lb.d_L_gntcol), static_cast<size_t>(n_L) * sizeof(int)) == cudaSuccess &&
      cudaMalloc(reinterpret_cast<void **>(&lb.d_L_tlk), static_cast<size_t>(n_L) * sizeof(cuComplex)) == cudaSuccess &&
      cudaMalloc(reinterpret_cast<void **>(&lb.d_H_atom), static_cast<size_t>(n_H) * sizeof(int)) == cudaSuccess &&
      cudaMalloc(reinterpret_cast<void **>(&lb.d_H_l), static_cast<size_t>(n_H) * sizeof(int)) == cudaSuccess &&
      cudaMalloc(reinterpret_cast<void **>(&lb.d_H_m), static_cast<size_t>(n_H) * sizeof(int)) == cudaSuccess &&
      cudaMalloc(reinterpret_cast<void **>(&lb.d_H_gntcol), static_cast<size_t>(n_H) * sizeof(int)) == cudaSuccess &&
      cudaMalloc(reinterpret_cast<void **>(&lb.d_H_tlk_eq), static_cast<size_t>(n_H) * sizeof(cuComplex)) == cudaSuccess &&
      cudaMalloc(reinterpret_cast<void **>(&lb.d_col_tmp[0]), col_tmp_bytes) == cudaSuccess &&
      cudaMalloc(reinterpret_cast<void **>(&lb.d_col_tmp[1]), col_tmp_bytes) == cudaSuccess &&
      cudaMallocHost(reinterpret_cast<void **>(&lb.h_col_tmp[0]), col_tmp_bytes) == cudaSuccess &&
      cudaMallocHost(reinterpret_cast<void **>(&lb.h_col_tmp[1]), col_tmp_bytes) == cudaSuccess;

  if (ok) {
    ok = cudaMemcpyAsync(lb.d_eq_H, h_eq_H.data(), static_cast<size_t>(n_H) * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess &&
         cudaMemcpyAsync(lb.d_L_atom, h_La.data(), static_cast<size_t>(n_L) * sizeof(int), cudaMemcpyHostToDevice, stream) == cudaSuccess &&
         cudaMemcpyAsync(lb.d_L_l, h_Ll.data(), static_cast<size_t>(n_L) * sizeof(int), cudaMemcpyHostToDevice, stream) == cudaSuccess &&
         cudaMemcpyAsync(lb.d_L_m, h_Lm.data(), static_cast<size_t>(n_L) * sizeof(int), cudaMemcpyHostToDevice, stream) == cudaSuccess &&
         cudaMemcpyAsync(lb.d_L_gntcol, h_Lg.data(), static_cast<size_t>(n_L) * sizeof(int), cudaMemcpyHostToDevice, stream) == cudaSuccess &&
         cudaMemcpyAsync(lb.d_L_tlk, h_Lt.data(), static_cast<size_t>(n_L) * sizeof(cuComplex), cudaMemcpyHostToDevice, stream) == cudaSuccess &&
         cudaMemcpyAsync(lb.d_H_atom, h_Ha.data(), static_cast<size_t>(n_H) * sizeof(int), cudaMemcpyHostToDevice, stream) == cudaSuccess &&
         cudaMemcpyAsync(lb.d_H_l, h_Hl.data(), static_cast<size_t>(n_H) * sizeof(int), cudaMemcpyHostToDevice, stream) == cudaSuccess &&
         cudaMemcpyAsync(lb.d_H_m, h_Hm.data(), static_cast<size_t>(n_H) * sizeof(int), cudaMemcpyHostToDevice, stream) == cudaSuccess &&
         cudaMemcpyAsync(lb.d_H_gntcol, h_Hg.data(), static_cast<size_t>(n_H) * sizeof(int), cudaMemcpyHostToDevice, stream) == cudaSuccess &&
         cudaMemcpyAsync(lb.d_H_tlk_eq, h_Ht_eq.data(), static_cast<size_t>(n_H) * sizeof(cuComplex), cudaMemcpyHostToDevice, stream) == cudaSuccess;
  }
  if (ok && lb.n_L_pad > n_L) {
    const size_t pad_cols = static_cast<size_t>(lb.n_L_pad - n_L);
    ok = cudaMemsetAsync(lb.A_HL_i8 + static_cast<size_t>(n_L) * static_cast<size_t>(lb.K_pad),
                         0, pad_cols * static_cast<size_t>(lb.K_pad), stream) == cudaSuccess &&
         cudaMemsetAsync(lb.d_scale_HL + n_L, 0, pad_cols * sizeof(float), stream) == cudaSuccess;
  }
  if (ok) ok = cudaStreamSynchronize(stream) == cudaSuccess;
  if (!ok) {
    cudaGetLastError();
    release(lb);
    return false;
  }
  out_activated = true;
  return true;
}

// Assemble one atom's columns [col0, col0 + nc) directly into S_LL, A_HL_i8, and A_LH_h16 (skipping A_HH).
// Caller synchronizes slot_idx (0 or 1) before calling, matching v2_slots[slot_idx].
inline bool assemble_atom_columns(
    LBlockLU &lb, int slot_idx, int col0, int nc, int absorber, int nl, int ngaunt, int maxlocal,
    const int *h_col_l, const int *h_col_m, const int *h_col_ind,
    const cuComplex *d_ypair, const cuComplex *d_hpair,
    const cuComplex *d_attpair, const float *d_gnt) {
  int *hbuf = lb.h_col_tmp[slot_idx & 1];
  int *dbuf = lb.d_col_tmp[slot_idx & 1];

  int *l_l = hbuf;
  int *l_m = hbuf + maxlocal;
  int *l_i = hbuf + 2 * maxlocal;
  int *l_s = hbuf + 3 * maxlocal;
  int *h_l = hbuf + 4 * maxlocal;
  int *h_m = hbuf + 5 * maxlocal;
  int *h_i = hbuf + 6 * maxlocal;
  int *h_s = hbuf + 7 * maxlocal;

  int nc_L = 0, nc_H = 0;
  for (int c = 0; c < nc; ++c) {
    const int sl = lb.slot[col0 + c];
    if (sl >= 0) {
      l_l[nc_L] = h_col_l[c];
      l_m[nc_L] = h_col_m[c];
      l_i[nc_L] = h_col_ind[c];
      l_s[nc_L] = sl;
      ++nc_L;
    } else {
      h_l[nc_H] = h_col_l[c];
      h_m[nc_H] = h_col_m[c];
      h_i[nc_H] = h_col_ind[c];
      h_s[nc_H] = -sl - 1;
      ++nc_H;
    }
  }

  if (cudaMemcpyAsync(dbuf, hbuf, 8ULL * static_cast<size_t>(maxlocal) * sizeof(int),
                      cudaMemcpyHostToDevice, lb.stream) != cudaSuccess)
    return false;

  const int *d_ll = dbuf;
  const int *d_lm = dbuf + maxlocal;
  const int *d_li = dbuf + 2 * maxlocal;
  const int *d_ls = dbuf + 3 * maxlocal;
  const int *d_hl = dbuf + 4 * maxlocal;
  const int *d_hm = dbuf + 5 * maxlocal;
  const int *d_hi = dbuf + 6 * maxlocal;
  const int *d_hs = dbuf + 7 * maxlocal;

  if (nc_L > 0) {
    const dim3 gLL(static_cast<unsigned int>((lb.n_L + 255) / 256), static_cast<unsigned int>(nc_L));
    k_assemble_LL<<<gLL, 256, 0, lb.stream>>>(
        lb.n_L, absorber, nl, ngaunt, maxlocal,
        lb.d_L_atom, lb.d_L_l, lb.d_L_m, lb.d_L_gntcol, lb.d_L_tlk,
        d_ll, d_lm, d_li, d_ls, d_ypair, d_hpair, d_attpair, d_gnt, lb.S_LL);

    const dim3 gHL(static_cast<unsigned int>((lb.n_H + 255) / 256), static_cast<unsigned int>(nc_L));
    k_assemble_HL<<<gHL, 256, 0, lb.stream>>>(
        lb.n_H, absorber, nl, ngaunt, maxlocal,
        lb.d_H_atom, lb.d_H_l, lb.d_H_m, lb.d_H_gntcol, lb.d_H_tlk_eq,
        d_ll, d_lm, d_li, d_ypair, d_hpair, d_attpair, d_gnt, lb.d_tile_HL);

    k_quant_HL_cols<<<nc_L, 256, 0, lb.stream>>>(
        lb.n_H, nc_L, lb.K_pad, lb.d_tile_HL, d_ls, lb.A_HL_i8, lb.d_scale_HL);
  }

  if (nc_H > 0) {
    const dim3 gLH(static_cast<unsigned int>((lb.n_L + 255) / 256), static_cast<unsigned int>(nc_H));
    k_assemble_LH<<<gLH, 256, 0, lb.stream>>>(
        lb.n_L, absorber, nl, ngaunt, maxlocal,
        lb.d_L_atom, lb.d_L_l, lb.d_L_m, lb.d_L_gntcol, lb.d_L_tlk,
        d_hl, d_hm, d_hi, d_hs, lb.d_eq_H, d_ypair, d_hpair, d_attpair, d_gnt, lb.A_LH_h16);
  }

  return cudaGetLastError() == cudaSuccess;
}

// Helper: execute one 64-aligned INT8_TN cublasLtMatmul C_acc (M x N, INT32) = A^T (M x K) * B (K x N).
// On GA107, 64-aligned M, N, K selects id=21 (tile=24, stg=15, ws=0B) at 42-45.5 TOP/s.
inline bool run_int8_tn_gemm(
    cublasLtHandle_t lt, cublasHandle_t blas, cudaStream_t stream,
    int M, int N, int K,
    const int8_t *A_T, const int8_t *B, int32_t *C_acc,
    bool &has_cached, int &cached_M, int &cached_N, cublasLtMatmulAlgo_t &cached_algo) {
  const int32_t alpha = 1, beta = 0;
  cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
  const size_t zero_ws = 0;

  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t lA = nullptr, lB = nullptr, lC = nullptr;
  bool ok = cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32I, CUDA_R_32I) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatrixLayoutCreate(&lA, CUDA_R_8I, K, M, K) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatrixLayoutCreate(&lB, CUDA_R_8I, K, N, K) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatrixLayoutCreate(&lC, CUDA_R_32I, M, N, M) == CUBLAS_STATUS_SUCCESS;

  bool used_lt = false;
  if (ok) {
    if (!has_cached || cached_M != M || cached_N != N) {
      cublasLtMatmulPreference_t pref = nullptr;
      cublasLtMatmulHeuristicResult_t res[8];
      int found = 0;
      if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {
        cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &zero_ws, sizeof(zero_ws));
        if (cublasLtMatmulAlgoGetHeuristic(lt, op, lA, lB, lC, lC, pref, 8, res, &found) == CUBLAS_STATUS_SUCCESS) {
          for (int i = 0; i < found; ++i) {
            if (res[i].state == CUBLAS_STATUS_SUCCESS && res[i].workspaceSize == 0) {
              cached_algo = res[i].algo;
              cached_M = M;
              cached_N = N;
              has_cached = true;
              break;
            }
          }
        }
        cublasLtMatmulPreferenceDestroy(pref);
      }
    }
    if (has_cached && cached_M == M && cached_N == N) {
      cublasStatus_t st = cublasLtMatmul(
          lt, op, &alpha, A_T, lA, B, lB, &beta, C_acc, lC, C_acc, lC,
          &cached_algo, nullptr, 0, stream);
      if (st == CUBLAS_STATUS_SUCCESS) used_lt = true;
    }
  }

  if (lA) cublasLtMatrixLayoutDestroy(lA);
  if (lB) cublasLtMatrixLayoutDestroy(lB);
  if (lC) cublasLtMatrixLayoutDestroy(lC);
  if (op) cublasLtMatmulDescDestroy(op);

  if (used_lt) return true;

  return cublasGemmEx(
             blas, CUBLAS_OP_T, CUBLAS_OP_N, M, N, K,
             &alpha, A_T, CUDA_R_8I, K, B, CUDA_R_8I, K,
             &beta, C_acc, CUDA_R_32I, M,
             CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS;
}

// Compute Schur complement S_LL -= A_LH * A_HL in-place on FP16 S_LL,
// then free A_LH_h16, assembly aux buffers, and all Schur temporaries BEFORE half_lu alloc.
inline bool compute_schur(LBlockLU &lb, size_t *out_schur_peak_free = nullptr, size_t *out_total_b = nullptr) {
  release_assembly_aux(lb);

  const int n_L = lb.n_L;
  const int n_H = lb.n_H;
  const int K_pad = lb.K_pad;
  cudaStream_t stream = lb.stream;

  float *d_row_max = nullptr, *d_s_LH = nullptr, *d_inv_s_LH = nullptr;
  int8_t *d_ALH_T_i8 = nullptr;
  int32_t *d_acc = nullptr;

  auto cleanup = [&]() {
    if (d_acc) cudaFree(d_acc);
    if (d_ALH_T_i8) cudaFree(d_ALH_T_i8);
    if (d_inv_s_LH) cudaFree(d_inv_s_LH);
    if (d_s_LH) cudaFree(d_s_LH);
    if (d_row_max) cudaFree(d_row_max);
  };

  const int n_strips = std::max(1, (n_L + LBlockLU::kMaxStripRows - 1) / LBlockLU::kMaxStripRows);
  const int strip_rows_max = (n_L + n_strips - 1) / n_strips;
  const int M_strip_max = align64(2 * strip_rows_max);
  const int wc_max = std::min(1024, align64(n_L));

  bool ok =
      cudaMalloc(reinterpret_cast<void **>(&d_row_max), static_cast<size_t>(n_L) * sizeof(float)) == cudaSuccess &&
      cudaMalloc(reinterpret_cast<void **>(&d_s_LH), static_cast<size_t>(n_L) * sizeof(float)) == cudaSuccess &&
      cudaMalloc(reinterpret_cast<void **>(&d_inv_s_LH), static_cast<size_t>(n_L) * sizeof(float)) == cudaSuccess &&
      cudaMalloc(reinterpret_cast<void **>(&d_ALH_T_i8), static_cast<size_t>(K_pad) * static_cast<size_t>(M_strip_max)) == cudaSuccess &&
      cudaMalloc(reinterpret_cast<void **>(&d_acc), static_cast<size_t>(M_strip_max) * static_cast<size_t>(wc_max) * sizeof(int32_t)) == cudaSuccess;

  if (!ok) {
    cudaGetLastError();
    cleanup();
    return false;
  }

  if (out_schur_peak_free || out_total_b) {
    size_t fb = 0, tb = 0;
    if (cudaMemGetInfo(&fb, &tb) == cudaSuccess) {
      if (out_schur_peak_free) *out_schur_peak_free = fb;
      if (out_total_b) *out_total_b = tb;
    }
  }

  // 1. Per-row max & scales of A_LH_h16
  if (cudaMemsetAsync(d_row_max, 0, static_cast<size_t>(n_L) * sizeof(float), stream) != cudaSuccess) {
    cleanup();
    return false;
  }
  const int k_chunks = std::max(1, std::min(16, (n_H + 255) / 256));
  dim3 rgrid((n_L + 255) / 256, k_chunks);
  k_row_max_LH<<<rgrid, 256, 0, stream>>>(n_L, n_H, lb.A_LH_h16, d_row_max);
  k_finalize_scale_LH<<<(n_L + 255) / 256, 256, 0, stream>>>(n_L, d_row_max, d_s_LH, d_inv_s_LH);
  if (cudaGetLastError() != cudaSuccess) {
    cleanup();
    return false;
  }

  // 2. Strip-wise quant-transpose + 64-aligned deep-K INT8_TN GEMM + FP16 S_LL update
  bool has_cached_full = false, has_cached_tail = false;
  int cm_full = 0, cn_full = 0, cm_tail = 0, cn_tail = 0;
  cublasLtMatmulAlgo_t algo_full{}, algo_tail{};

  for (int s = 0; s < n_strips; ++s) {
    const int i0 = s * strip_rows_max;
    const int m_rows = std::min(strip_rows_max, n_L - i0);
    if (m_rows <= 0) break;
    const int M_strip = align64(2 * m_rows);

    dim3 tgrid((M_strip / 2 + 31) / 32, (K_pad / 2 + 31) / 32);
    dim3 tblock(32, 8);
    k_quant_transpose_LH_strip<<<tgrid, tblock, 0, stream>>>(
        n_L, n_H, i0, m_rows, K_pad, M_strip, lb.A_LH_h16, d_inv_s_LH, d_ALH_T_i8);
    if (cudaGetLastError() != cudaSuccess) {
      cleanup();
      return false;
    }

    for (int c0 = 0; c0 < n_L; c0 += wc_max) {
      const int wc = std::min(wc_max, n_L - c0);
      const int N_pad = align64(wc);
      const int8_t *B_tile = lb.A_HL_i8 + static_cast<size_t>(c0) * static_cast<size_t>(K_pad);

      bool is_full = (N_pad == wc_max);
      bool gemm_ok = is_full
          ? run_int8_tn_gemm(lb.lt, lb.blas, stream, M_strip, N_pad, K_pad,
                             d_ALH_T_i8, B_tile, d_acc,
                             has_cached_full, cm_full, cn_full, algo_full)
          : run_int8_tn_gemm(lb.lt, lb.blas, stream, M_strip, N_pad, K_pad,
                             d_ALH_T_i8, B_tile, d_acc,
                             has_cached_tail, cm_tail, cn_tail, algo_tail);
      if (!gemm_ok) {
        cleanup();
        return false;
      }

      const dim3 dgrid(static_cast<unsigned int>((m_rows + 255) / 256), static_cast<unsigned int>(wc));
      k_dequant_sub_sll<<<dgrid, 256, 0, stream>>>(
          n_L, i0, m_rows, c0, M_strip, d_acc, d_s_LH, lb.d_scale_HL, lb.S_LL);
      if (cudaGetLastError() != cudaSuccess) {
        cleanup();
        return false;
      }
    }
  }

  const cudaError_t sync_err = cudaStreamSynchronize(stream);
  cleanup();
  if (lb.A_LH_h16) {
    cudaFree(lb.A_LH_h16);
    lb.A_LH_h16 = nullptr;
  }
  return sync_err == cudaSuccess;
}

// Back-substitute X_H = -A_HL * X_L (device FP32 X_L: n_L x nrhs -> device FP32 X_H: n_H x nrhs).
inline bool backsub_XH(LBlockLU &lb, const cuComplex *d_X_L, cuComplex *d_X_H, int nrhs) {
  const int grid = (lb.n_H + 127) / 128;
  for (int r0 = 0; r0 < nrhs; r0 += 16) {
    const int rchunk = std::min(16, nrhs - r0);
    k_backsub_XH<<<grid, 128, 0, lb.stream>>>(
        lb.n_H, lb.n_L, lb.K_pad, rchunk, r0,
        lb.A_HL_i8, lb.d_scale_HL, lb.d_eq_H, d_X_L, d_X_H);
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  return cudaStreamSynchronize(lb.stream) == cudaSuccess;
}

}  // namespace lblock_lu
