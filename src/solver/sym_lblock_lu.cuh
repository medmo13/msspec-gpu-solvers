// Complex-Symmetric Optical Reciprocity (U^H / P / sqrt(T)) + Packed Lower
// Block-Column FP16/INT8 LDL^T Solver (sym_lblock_fp16_int8 and sym_fp16_ldlt)
// for the MsSpec V2 GPU solver (no iterative refinement; target < 1% accuracy
// at ~2x lower VRAM, ~2x less assembly, and ~2x fewer factorization FLOPs).
//
// Exploits exact optical reciprocity symmetry of MsSpec A = I - T G_0:
//   M_tilde = P T^{-1/2} (U A U^H) T^{1/2} P^{-1}  ==>  M_tilde^T == M_tilde
// where U transforms each (atom, l) multiplet to real spherical harmonics,
// P = diag(i^l), and T^{1/2} = diag(sqrt(t_l)).
//
// Channels are partitioned into L (emitter + |t_l| > tau) and H (|t_l| <= tau)
// while preserving original channel order within L and H so every (atom, l)
// multiplet stays contiguous inside its partition:
//   * Assemble ONLY nc_L columns per atom (skip all nc_H columns completely):
//       - Lower triangle of M_tilde_LL (r_L > c_L) -> packed block-column FP16 S_LL_lower
//       - Full M_tilde_HL -> col-scaled INT8 M_HL_i8 (no A_LH_h16 buffer needed)
//   * When n_H > 0, compute symmetric Schur S_LL_lower -= M_HL_i8^T * M_HL_i8
//     directly from M_HL_i8 using 64-aligned INT8_TN cublasLtMatmul on lower tiles only.
//   * Factor S_LL_lower = L D L^T (block size nb=512, aligned packed block-columns)
//     via FP32 block diagonal inverses D_k^{-1} + Tensor-Core cublasLtMatmul trailing
//     updates L_{21} A_{21}^T on lower trailing block-columns J > K.
//   * Solve L Y = B_L, Z = D^{-1} Y, L^T X_L = Z, X_H = B_H - M_HL_i8 X_L,
//     and transform back X = U^H T^{1/2} P^{-1} X_tilde.
//   * Setting tau == 0 disables H compression (n_H = 0, n_L = n), giving the
//     exact full-system symmetric solver sym_fp16_ldlt (~2x less VRAM/FLOPs than fp16_lu).
#pragma once

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuComplex.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "half_lu.cuh"
#include "lblock_lu.cuh"

namespace sym_lblock_lu {

inline int align8(int x) { return (x + 7) & ~7; }
inline int align64(int x) { return (x + 63) & ~63; }

__device__ __forceinline__ cuComplex cmul(cuComplex a, cuComplex b) {
  return make_cuComplex(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

// Compute Z = U * G0 * U^H element (r, c) from staged raw G0 buffer G_raw[row * ld_raw + c]
// for row multiplet partner pr and column multiplet partner pc.
// Must match verify_real_msspec_sym.py real-harmonic unitary U:
//   Z_{l,0}  = Y_{l,0}
//   Z_{l,+m} = (Y_{l,-m} + (-1)^m Y_{l,+m}) / sqrt(2)
//   Z_{l,-m} = i (Y_{l,-m} - (-1)^m Y_{l,+m}) / sqrt(2)
__device__ __forceinline__ cuComplex eval_real_harmonic_entry(
    int r, int pr, int mr,
    int c, int pc, int mc,
    int r_off, int ld_raw,
    const cuComplex *__restrict__ G_raw) {
  constexpr float kInvSqrt2 = 0.7071067811865475244f;
  const int row_r = r - r_off;
  const int row_p = pr - r_off;

  auto row_u = [&](int col_j) -> cuComplex {
    const cuComplex g_r = G_raw[static_cast<size_t>(row_r) + static_cast<size_t>(col_j) * ld_raw];
    if (mr == 0) return g_r;
    const cuComplex g_p = G_raw[static_cast<size_t>(row_p) + static_cast<size_t>(col_j) * ld_raw];
    const float sgn = ((abs(mr) & 1) != 0) ? -1.0f : 1.0f;
    if (mr > 0) {
      // pos row = (g_neg + sgn * g_pos) / sqrt(2); here pr is neg, r is pos
      return make_cuComplex((g_p.x + sgn * g_r.x) * kInvSqrt2,
                            (g_p.y + sgn * g_r.y) * kInvSqrt2);
    } else {
      // neg row = i * (g_neg - sgn * g_pos) / sqrt(2); here r is neg, pr is pos
      const float dx = g_r.x - sgn * g_p.x;
      const float dy = g_r.y - sgn * g_p.y;
      return make_cuComplex(-dy * kInvSqrt2, dx * kInvSqrt2);
    }
  };

  const cuComplex y_c = row_u(c);
  if (mc == 0) return y_c;
  const cuComplex y_pc = row_u(pc);
  const float sgnc = ((abs(mc) & 1) != 0) ? -1.0f : 1.0f;
  if (mc > 0) {
    // pos col of U^H: conj(U_pos) = (y_neg + sgnc * y_pos) / sqrt(2); here pc is neg, c is pos
    return make_cuComplex((y_pc.x + sgnc * y_c.x) * kInvSqrt2,
                          (y_pc.y + sgnc * y_c.y) * kInvSqrt2);
  } else {
    // neg col of U^H: conj(U_neg) = -i * (y_neg - sgnc * y_pos) / sqrt(2); here c is neg, pc is pos
    const float dx = y_c.x - sgnc * y_pc.x;
    const float dy = y_c.y - sgnc * y_pc.y;
    return make_cuComplex(dy * kInvSqrt2, -dx * kInvSqrt2);
  }
}

// Initialize packed block-column lower FP16 matrix S_LL_lower to identity.
__global__ void k_init_sym_lower_eye(
    int n_L, int nb, int N_b,
    const size_t *__restrict__ blk_off,
    const int *__restrict__ blk_ld,
    __half2 *__restrict__ S_LL_lower) {
  const int c = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
  if (c >= n_L) return;
  const int J = c / nb;
  const int jc = c - J * nb;
  const size_t off = blk_off[J] + static_cast<size_t>(jc) * static_cast<size_t>(blk_ld[J]);
  const int ldJ = blk_ld[J];
  const __half2 hzero = __floats2half2_rn(0.0f, 0.0f);
  const __half2 hone = __floats2half2_rn(1.0f, 0.0f);
  for (int row = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); row < ldJ;
       row += static_cast<int>(gridDim.x * blockDim.x)) {
    S_LL_lower[off + row] = (row == jc) ? hone : hzero;
  }
}

// Pass 1 (LL): Evaluate raw G_0 for rows [r_start, n_L) x nc_L L-columns.
__global__ void k_raw_G0_LL(
    int n_L, int r_start, int absorber, int nl, int ngaunt, int maxlocal,
    const int *__restrict__ L_atom, const int *__restrict__ L_l,
    const int *__restrict__ L_m, const int *__restrict__ L_gntcol,
    const int *__restrict__ col_l, const int *__restrict__ col_m,
    const int *__restrict__ col_ind,
    const cuComplex *__restrict__ ypair, const cuComplex *__restrict__ hpair,
    const cuComplex *__restrict__ attpair, const float *__restrict__ gnt,
    cuComplex *__restrict__ d_tile_raw) {
  const int m_eval = n_L - r_start;
  const int row = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (row >= m_eval) return;
  const int r_L = r_start + row;
  const int j = static_cast<int>(blockIdx.y);
  const int atom = L_atom[r_L];
  const size_t dst = static_cast<size_t>(row) + static_cast<size_t>(j) * static_cast<size_t>(m_eval);
  if (atom == absorber) {
    d_tile_raw[dst] = make_cuComplex(0.0f, 0.0f);
    return;
  }
  d_tile_raw[dst] = lblock_lu::eval_scattering_g0(
      atom, L_l[r_L], L_m[r_L], L_gntcol[r_L],
      col_l[j], col_m[j], col_ind[j],
      nl, ngaunt, maxlocal, ypair, hpair, attpair, gnt);
}

// Pass 2 (LL): Apply real-harmonic U * G0 * U^H and gauge weights (-P_r * s_r) * (s_c / P_c),
// storing strictly lower-block-column entries (r_L > c_L) into packed FP16 S_LL_lower.
__global__ void k_apply_U_sym_LL_lower(
    int n_L, int r_start, int nb, int absorber,
    const int *__restrict__ L_atom, const int *__restrict__ L_m,
    const int *__restrict__ L_partner, const cuComplex *__restrict__ L_wleft,
    const int *__restrict__ col_m, const int *__restrict__ col_partner,
    const int *__restrict__ col_slot, const cuComplex *__restrict__ L_wright,
    const cuComplex *__restrict__ d_tile_raw,
    const size_t *__restrict__ blk_off, const int *__restrict__ blk_ld,
    __half2 *__restrict__ S_LL_lower) {
  const int m_eval = n_L - r_start;
  const int row = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (row >= m_eval) return;
  const int r_L = r_start + row;
  if (L_atom[r_L] == absorber) return;

  const int j = static_cast<int>(blockIdx.y);
  const int c_L = col_slot[j];
  if (r_L <= c_L) return;

  const cuComplex ug = eval_real_harmonic_entry(
      r_L, L_partner[r_L], L_m[r_L],
      j, col_partner[j], col_m[j],
      r_start, m_eval, d_tile_raw);
  const cuComplex wl = L_wleft[r_L];
  const cuComplex wr = L_wright[c_L];
  const cuComplex val = cmul(cmul(wl, wr), ug);

  const int J = c_L / nb;
  const int jc = c_L - J * nb;
  const int row_in_blk = r_L - J * nb;
  const size_t dst = blk_off[J] + static_cast<size_t>(row_in_blk) +
                     static_cast<size_t>(jc) * static_cast<size_t>(blk_ld[J]);
  S_LL_lower[dst] = __floats2half2_rn(val.x, val.y);
}

// Pass 1 (HL): Evaluate raw G_0 for all n_H H-rows x nc_L L-columns.
__global__ void k_raw_G0_HL(
    int n_H, int absorber, int nl, int ngaunt, int maxlocal,
    const int *__restrict__ H_atom, const int *__restrict__ H_l,
    const int *__restrict__ H_m, const int *__restrict__ H_gntcol,
    const int *__restrict__ col_l, const int *__restrict__ col_m,
    const int *__restrict__ col_ind,
    const cuComplex *__restrict__ ypair, const cuComplex *__restrict__ hpair,
    const cuComplex *__restrict__ attpair, const float *__restrict__ gnt,
    cuComplex *__restrict__ d_tile_raw) {
  const int q = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (q >= n_H) return;
  const int j = static_cast<int>(blockIdx.y);
  const int atom = H_atom[q];
  const size_t dst = static_cast<size_t>(q) + static_cast<size_t>(j) * static_cast<size_t>(n_H);
  if (atom == absorber) {
    d_tile_raw[dst] = make_cuComplex(0.0f, 0.0f);
    return;
  }
  d_tile_raw[dst] = lblock_lu::eval_scattering_g0(
      atom, H_l[q], H_m[q], H_gntcol[q],
      col_l[j], col_m[j], col_ind[j],
      nl, ngaunt, maxlocal, ypair, hpair, attpair, gnt);
}

// Pass 2 (HL): Apply U * G0 * U^H and gauge weights (-P_q * s_q) * (s_c / P_c) -> d_tile_HL.
__global__ void k_apply_U_sym_HL(
    int n_H, int absorber,
    const int *__restrict__ H_atom, const int *__restrict__ H_m,
    const int *__restrict__ H_partner, const cuComplex *__restrict__ H_wleft,
    const int *__restrict__ col_m, const int *__restrict__ col_partner,
    const int *__restrict__ col_slot, const cuComplex *__restrict__ L_wright,
    const cuComplex *__restrict__ d_tile_raw,
    cuComplex *__restrict__ d_tile_HL) {
  const int q = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (q >= n_H) return;
  const int j = static_cast<int>(blockIdx.y);
  const size_t dst = static_cast<size_t>(q) + static_cast<size_t>(j) * static_cast<size_t>(n_H);
  if (H_atom[q] == absorber) {
    d_tile_HL[dst] = make_cuComplex(0.0f, 0.0f);
    return;
  }
  const int c_L = col_slot[j];
  const cuComplex ug = eval_real_harmonic_entry(
      q, H_partner[q], H_m[q],
      j, col_partner[j], col_m[j],
      0, n_H, d_tile_raw);
  const cuComplex wl = H_wleft[q];
  const cuComplex wr = L_wright[c_L];
  d_tile_HL[dst] = cmul(cmul(wl, wr), ug);
}

// Per-column INT8 quantization of tile_HL (n_H x nc_L) into dense local buffer d_M_HL_col (K_pad x nc_L),
// writing scale factors into d_scale_HL[col_slot[j]]. Used when stream_mhl == true.
__global__ void k_quant_HL_cols_contig(
    int n_H, int nc_L, int K_pad,
    const cuComplex *__restrict__ tile_HL,
    const int *__restrict__ col_slot,
    int8_t *__restrict__ d_M_HL_col,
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

  int8_t *dst_col = d_M_HL_col + static_cast<size_t>(j) * static_cast<size_t>(K_pad);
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

// Pack M_HL^T strip (i0 .. i0+m_rows-1) directly from INT8 M_HL_i8 (K_pad x n_L_pad)
// into d_MLT_i8 (K_pad x M_strip, col-major int8_t), with zero transposition or requantization.
//   Col 2*r   of d_MLT_i8: (Re, -Im) -> dot with (Re, Im) gives Re(M_HL^T * M_HL)
//   Col 2*r+1 of d_MLT_i8: (Im,  Re) -> dot with (Re, Im) gives Im(M_HL^T * M_HL)
__global__ void k_pack_MLT_strip_from_MHL(
    int n_H, int i0, int m_rows, int K_pad, int M_strip,
    const int8_t *__restrict__ M_HL_i8,
    int8_t *__restrict__ d_MLT_i8) {
  const int r = static_cast<int>(blockIdx.y);
  const int k2 = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int n_pairs = K_pad / 2;
  if (k2 >= n_pairs) return;

  if (r < m_rows) {
    const int i = i0 + r;
    const char2 *src = reinterpret_cast<const char2 *>(
        M_HL_i8 + static_cast<size_t>(i) * static_cast<size_t>(K_pad));
    char2 *dst0 = reinterpret_cast<char2 *>(
        d_MLT_i8 + static_cast<size_t>(2 * r) * static_cast<size_t>(K_pad));
    char2 *dst1 = reinterpret_cast<char2 *>(
        d_MLT_i8 + static_cast<size_t>(2 * r + 1) * static_cast<size_t>(K_pad));
    if (k2 < n_H) {
      const char2 v = src[k2];
      const int neg_y = max(-127, -static_cast<int>(v.y));
      dst0[k2] = make_char2(v.x, static_cast<signed char>(neg_y));
      dst1[k2] = make_char2(v.y, v.x);
    } else {
      dst0[k2] = make_char2(0, 0);
      dst1[k2] = make_char2(0, 0);
    }
  } else {
    // Zero-pad extra strip columns [2*m_rows .. M_strip)
    const int c_out = 2 * m_rows + (r - m_rows);
    if (c_out < M_strip) {
      char2 *dst = reinterpret_cast<char2 *>(
          d_MLT_i8 + static_cast<size_t>(c_out) * static_cast<size_t>(K_pad));
      dst[k2] = make_char2(0, 0);
    }
  }
}

// Dequantize acc (M_strip x N_pad, col-major int32) and subtract from lower triangle (i >= j)
// of packed block-column FP16 S_LL_lower. Uses d_scale_HL on both i and j (exact symmetry!).
__global__ void k_dequant_sub_sym_sll(
    int n_L, int nb, int i0, int m_rows, int c0, int wc, int M_strip,
    const int32_t *__restrict__ acc,
    const float *__restrict__ s_HL,
    const size_t *__restrict__ blk_off,
    const int *__restrict__ blk_ld,
    __half2 *__restrict__ S_LL_lower) {
  const int r = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (r >= m_rows) return;
  const int jl = static_cast<int>(blockIdx.y);
  if (jl >= wc) return;
  const int i = i0 + r;
  const int j = c0 + jl;
  if (i < j) return;

  const int2 a2 = reinterpret_cast<const int2 *>(
      acc + static_cast<size_t>(jl) * static_cast<size_t>(M_strip))[r];
  const float sc = s_HL[i] * s_HL[j];
  const int J = j / nb;
  const int jc = j - J * nb;
  const int row_in_blk = i - J * nb;
  const size_t idx = blk_off[J] + static_cast<size_t>(row_in_blk) +
                     static_cast<size_t>(jc) * static_cast<size_t>(blk_ld[J]);
  const __half2 cur = S_LL_lower[idx];
  S_LL_lower[idx] = __floats2half2_rn(
      __low2float(cur) - static_cast<float>(a2.x) * sc,
      __high2float(cur) - static_cast<float>(a2.y) * sc);
}

// Extract symmetric diagonal block A_{K,K} (w x w) from packed lower FP16 block K into FP32 d_Dk.
__global__ void k_extract_sym_diag_f32(
    int w, int ld_K, const __half2 *__restrict__ src_blk, cuComplex *__restrict__ d_Dk) {
  const size_t total = static_cast<size_t>(w) * static_cast<size_t>(w);
  for (size_t t = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; t < total;
       t += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const int r = static_cast<int>(t % static_cast<size_t>(w));
    const int c = static_cast<int>(t / static_cast<size_t>(w));
    const int rr = (r >= c) ? r : c;
    const int cc = (r >= c) ? c : r;
    const __half2 v = src_blk[static_cast<size_t>(rr) + static_cast<size_t>(cc) * static_cast<size_t>(ld_K)];
    d_Dk[t] = make_cuComplex(__low2float(v), __high2float(v));
  }
}

__global__ void k_set_eye_c32(int w, cuComplex *__restrict__ M) {
  const size_t total = static_cast<size_t>(w) * static_cast<size_t>(w);
  for (size_t t = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; t < total;
       t += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const int r = static_cast<int>(t % static_cast<size_t>(w));
    const int c = static_cast<int>(t / static_cast<size_t>(w));
    M[t] = (r == c) ? make_cuComplex(1.0f, 0.0f) : make_cuComplex(0.0f, 0.0f);
  }
}

// Extract FP16 subdiagonal panel A_{21} (mr x w, col-major ld_K) -> FP32 d_A21 (mr x w, ld=mr)
// AND simultaneously pack d_bbig_all (2*w x mr __half, col-major ld=2*w) from A_{21}^T!
__global__ void k_extract_A21_and_bbigT(
    int mr, int w, int ld_K,
    const __half2 *__restrict__ src_A21,
    cuComplex *__restrict__ d_A21,
    __half *__restrict__ d_bbig_all) {
  const size_t total = static_cast<size_t>(mr) * static_cast<size_t>(w);
  for (size_t t = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; t < total;
       t += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const int i = static_cast<int>(t % static_cast<size_t>(mr));
    const int col = static_cast<int>(t / static_cast<size_t>(mr));
    const __half2 v = src_A21[static_cast<size_t>(i) + static_cast<size_t>(col) * static_cast<size_t>(ld_K)];
    const __half rx = __low2half(v);
    const __half ry = __high2half(v);
    d_A21[t] = make_cuComplex(__half2float(rx), __half2float(ry));
    // Column i of bbig_all (2*w x mr): [Re(A21[i, 0..w-1]), Im(A21[i, 0..w-1])]
    const size_t b_col = static_cast<size_t>(i) * static_cast<size_t>(2 * w);
    d_bbig_all[b_col + col] = rx;
    d_bbig_all[b_col + w + col] = ry;
  }
}

// Write FP32 d_L21 (mr x w) back to FP16 S_LL_lower (ld=ld_K) AND pack d_abig (2*mr_pad x 2*w __half, ld=2*mr_pad).
__global__ void k_store_L21_and_build_abig(
    int mr, int mr_pad, int w, int ld_K,
    const cuComplex *__restrict__ d_L21,
    __half2 *__restrict__ dst_L21,
    __half2 *__restrict__ d_abig_h2) {
  const size_t total = static_cast<size_t>(mr_pad) * static_cast<size_t>(w);
  for (size_t t = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; t < total;
       t += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const int i = static_cast<int>(t % static_cast<size_t>(mr_pad));
    const int j = static_cast<int>(t / static_cast<size_t>(mr_pad));
    if (i < mr) {
      const cuComplex v = d_L21[static_cast<size_t>(i) + static_cast<size_t>(j) * static_cast<size_t>(mr)];
      const __half rx = __float2half_rn(v.x);
      const __half ry = __float2half_rn(v.y);
      const __half2 h2 = __halves2half2(rx, ry);
      dst_L21[static_cast<size_t>(i) + static_cast<size_t>(j) * static_cast<size_t>(ld_K)] = h2;
      d_abig_h2[static_cast<size_t>(i) + static_cast<size_t>(j) * static_cast<size_t>(mr_pad)] = h2;
      d_abig_h2[static_cast<size_t>(i) + static_cast<size_t>(w + j) * static_cast<size_t>(mr_pad)] =
          __halves2half2(__hneg(ry), rx);
    } else {
      const __half2 z = __floats2half2_rn(0.0f, 0.0f);
      d_abig_h2[static_cast<size_t>(i) + static_cast<size_t>(j) * static_cast<size_t>(mr_pad)] = z;
      d_abig_h2[static_cast<size_t>(i) + static_cast<size_t>(w + j) * static_cast<size_t>(mr_pad)] = z;
    }
  }
}

// Convert FP16 L21 (mr x w, ld=ld_K) -> contiguous FP32 buffer (mr x w, ld=mr) during solve().
__global__ void k_h2f_L21(
    int mr, int w, int ld_K, const __half2 *__restrict__ src, cuComplex *__restrict__ dst) {
  const size_t total = static_cast<size_t>(mr) * static_cast<size_t>(w);
  for (size_t t = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; t < total;
       t += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const int i = static_cast<int>(t % static_cast<size_t>(mr));
    const int j = static_cast<int>(t / static_cast<size_t>(mr));
    const __half2 v = src[static_cast<size_t>(i) + static_cast<size_t>(j) * static_cast<size_t>(ld_K)];
    dst[t] = make_cuComplex(__low2float(v), __high2float(v));
  }
}

// Back-substitute X_H_tilde = B_H_tilde - M_HL_tilde * X_L_tilde from INT8 M_HL_chunk (n_H x jChunk).
// Note: M_HL_i8 already carries the negative off-diagonal sign (-P_H s_H U G0 U^H s_L P_L^{-1}).
__global__ void k_backsub_sym_XH(
    int n_H, int n_L, int j0_global, int jChunk, int K_pad, int nrhs_chunk, int r0, int accum,
    const int8_t *__restrict__ M_HL_chunk,
    const float *__restrict__ s_HL,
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

  for (int j0 = 0; j0 < jChunk; j0 += JB) {
    const int jn = min(JB, jChunk - j0);
    const int tot = jn * nrhs_chunk;
    for (int idx = threadIdx.x; idx < tot; idx += blockDim.x) {
      const int jl = idx % jn;
      const int rl = idx / jn;
      const int j = j0_global + j0 + jl;
      const float sc = s_HL[j];
      const cuComplex xv = X_L[static_cast<size_t>(j) + static_cast<size_t>(r0 + rl) * static_cast<size_t>(n_L)];
      sm_x[jl][rl] = make_cuComplex(xv.x * sc, xv.y * sc);
    }
    __syncthreads();

    if (q < n_H) {
      for (int jl = 0; jl < jn; ++jl) {
        const char2 a8 = reinterpret_cast<const char2 *>(
            M_HL_chunk + static_cast<size_t>(j0 + jl) * static_cast<size_t>(K_pad))[q];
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
    for (int rl = 0; rl < nrhs_chunk; ++rl) {
      const size_t dst = static_cast<size_t>(q) + static_cast<size_t>(r0 + rl) * static_cast<size_t>(n_H);
      if (accum) {
        const cuComplex cur = X_H[dst];
        X_H[dst] = make_cuComplex(cur.x - acc_re[rl], cur.y - acc_im[rl]);
      } else {
        X_H[dst] = make_cuComplex(-acc_re[rl], -acc_im[rl]);
      }
    }
  }
}

// ---------------------------------------------------------------------------------------
// M-OZAKI2-CRT-SCHUR: Exact modular RNS INT8-IMMA Schur complement + 10/8-bit q16 backsub

enum SymSchurMode {
  SYM_SCHUR_INT8_1 = 0,
  SYM_SCHUR_OZAKI2_CRT3 = 1,
  SYM_SCHUR_OZAKI2_CRT4 = 2
};

inline SymSchurMode env_schur_mode() {
  const char *s = std::getenv("MSSPEC_V2_SCHUR_MODE");
  if (s && std::strcmp(s, "ozaki2_crt3") == 0) return SYM_SCHUR_OZAKI2_CRT3;
  if (s && std::strcmp(s, "ozaki2_crt4") == 0) return SYM_SCHUR_OZAKI2_CRT4;
  return SYM_SCHUR_INT8_1;
}

__device__ __forceinline__ signed char rns_centered_i8(int v, int m, int half_m) {
  int r = v % m;
  if (r < 0) r += m;
  if (r > half_m) r -= m;
  return static_cast<signed char>(r);
}

__device__ __forceinline__ double crt_reconstruct_double(
    int n_mods, int32_t c0, int32_t c1, int32_t c2, int32_t c3) {
  if (n_mods == 3) {
    const uint64_t r0 = static_cast<uint64_t>(((static_cast<int64_t>(c0) % 251LL) + 251LL) % 251LL);
    const uint64_t r1 = static_cast<uint64_t>(((static_cast<int64_t>(c1) % 253LL) + 253LL) % 253LL);
    const uint64_t r2 = static_cast<uint64_t>(((static_cast<int64_t>(c2) % 255LL) + 255LL) % 255LL);
    const uint64_t u = (r0 * 10128855ULL + r1 * 4032315ULL + r2 * 2032096ULL) % 16193265ULL;
    const int64_t s = (u > 8096632ULL) ? (static_cast<int64_t>(u) - 16193265LL) : static_cast<int64_t>(u);
    return static_cast<double>(s);
  }
  const uint64_t r0 = static_cast<uint64_t>(((static_cast<int64_t>(c0) % 247LL) + 247LL) % 247LL);
  const uint64_t r1 = static_cast<uint64_t>(((static_cast<int64_t>(c1) % 251LL) + 251LL) % 251LL);
  const uint64_t r2 = static_cast<uint64_t>(((static_cast<int64_t>(c2) % 253LL) + 253LL) % 253LL);
  const uint64_t r3 = static_cast<uint64_t>(((static_cast<int64_t>(c3) % 255LL) + 255LL) % 255LL);
  const uint64_t u = (r0 * 3853997070ULL + r1 * 2374345545ULL +
                      r2 * 1833871260ULL + r3 * 3936995491ULL) % 3999736455ULL;
  const int64_t s = (u > 1999868227ULL) ? (static_cast<int64_t>(u) - 3999736455LL) : static_cast<int64_t>(u);
  return static_cast<double>(s);
}

__global__ void k_quant_HL_cols_q16_contig(
    int n_H, int nc_L, int K_pad, int q_max,
    const cuComplex *__restrict__ tile_HL,
    const int *__restrict__ col_slot,
    int16_t *__restrict__ d_M_HL_q16_col,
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
  const float fq = static_cast<float>(q_max);
  const int c_L = col_slot[j];
  if (threadIdx.x == 0) s_HL[c_L] = (max_v > 0.0f) ? (max_v / fq) : 0.0f;
  const float inv = (max_v > 0.0f) ? (fq / max_v) : 0.0f;

  int16_t *dst_col = d_M_HL_q16_col + static_cast<size_t>(j) * static_cast<size_t>(K_pad);
  short2 *dst_s2 = reinterpret_cast<short2 *>(dst_col);
  for (int q = threadIdx.x; q < n_H; q += blockDim.x) {
    const cuComplex v = src[q];
    const int qr = max(-q_max, min(q_max, __float2int_rn(v.x * inv)));
    const int qi = max(-q_max, min(q_max, __float2int_rn(v.y * inv)));
    dst_s2[q] = make_short2(static_cast<int16_t>(qr), static_cast<int16_t>(qi));
  }
  for (int p = 2 * n_H + threadIdx.x; p < K_pad; p += blockDim.x) {
    dst_col[p] = 0;
  }
}

__global__ void k_quant_HL_cols_q16(
    int n_H, int nc_L, int K_pad, int q_max,
    const cuComplex *__restrict__ tile_HL,
    const int *__restrict__ col_slot,
    int16_t *__restrict__ M_HL_q16,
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
  const float fq = static_cast<float>(q_max);
  const int c_L = col_slot[j];
  if (threadIdx.x == 0) s_HL[c_L] = (max_v > 0.0f) ? (max_v / fq) : 0.0f;
  const float inv = (max_v > 0.0f) ? (fq / max_v) : 0.0f;

  int16_t *dst_col = M_HL_q16 + static_cast<size_t>(c_L) * static_cast<size_t>(K_pad);
  short2 *dst_s2 = reinterpret_cast<short2 *>(dst_col);
  for (int q = threadIdx.x; q < n_H; q += blockDim.x) {
    const cuComplex v = src[q];
    const int qr = max(-q_max, min(q_max, __float2int_rn(v.x * inv)));
    const int qi = max(-q_max, min(q_max, __float2int_rn(v.y * inv)));
    dst_s2[q] = make_short2(static_cast<int16_t>(qr), static_cast<int16_t>(qi));
  }
  for (int p = 2 * n_H + threadIdx.x; p < K_pad; p += blockDim.x) {
    dst_col[p] = 0;
  }
}

__global__ void k_extract_rns_cols_q16(
    int n_H, int c_start, int wc, int N_pad, int K_pad, int modulus,
    const int16_t *__restrict__ src_q16,
    int8_t *__restrict__ dst_rns) {
  const int jl = static_cast<int>(blockIdx.y);
  if (jl >= N_pad) return;
  const int k2 = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int n_pairs = K_pad / 2;
  if (k2 >= n_pairs) return;
  char2 *dst = reinterpret_cast<char2 *>(dst_rns + static_cast<size_t>(jl) * static_cast<size_t>(K_pad));
  if (jl < wc && k2 < n_H) {
    const int half_m = modulus >> 1;
    const short2 v = reinterpret_cast<const short2 *>(
        src_q16 + static_cast<size_t>(c_start + jl) * static_cast<size_t>(K_pad))[k2];
    dst[k2] = make_char2(rns_centered_i8(v.x, modulus, half_m),
                         rns_centered_i8(v.y, modulus, half_m));
  } else {
    dst[k2] = make_char2(0, 0);
  }
}

__global__ void k_pack_MLT_rns_strip_q16(
    int n_H, int i0, int m_rows, int K_pad, int M_strip, int modulus,
    const int16_t *__restrict__ src_q16,
    int8_t *__restrict__ d_MLT_rns) {
  const int r = static_cast<int>(blockIdx.y);
  const int k2 = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int n_pairs = K_pad / 2;
  if (k2 >= n_pairs) return;
  if (r < m_rows) {
    const int i = i0 + r;
    char2 *dst0 = reinterpret_cast<char2 *>(
        d_MLT_rns + static_cast<size_t>(2 * r) * static_cast<size_t>(K_pad));
    char2 *dst1 = reinterpret_cast<char2 *>(
        d_MLT_rns + static_cast<size_t>(2 * r + 1) * static_cast<size_t>(K_pad));
    if (k2 < n_H) {
      const int half_m = modulus >> 1;
      const short2 v = reinterpret_cast<const short2 *>(
          src_q16 + static_cast<size_t>(i) * static_cast<size_t>(K_pad))[k2];
      const signed char rx = rns_centered_i8(v.x, modulus, half_m);
      const signed char ry = rns_centered_i8(v.y, modulus, half_m);
      dst0[k2] = make_char2(rx, static_cast<signed char>(-ry));
      dst1[k2] = make_char2(ry, rx);
    } else {
      dst0[k2] = make_char2(0, 0);
      dst1[k2] = make_char2(0, 0);
    }
  } else {
    const int c_out = 2 * m_rows + (r - m_rows);
    if (c_out < M_strip) {
      char2 *dst = reinterpret_cast<char2 *>(
          d_MLT_rns + static_cast<size_t>(c_out) * static_cast<size_t>(K_pad));
      dst[k2] = make_char2(0, 0);
    }
  }
}

__global__ void k_crt_dequant_sub_sym_sll(
    int n_L, int nb, int i0, int m_rows, int c0, int wc, int M_strip, int n_mods,
    const int32_t *__restrict__ acc0,
    const int32_t *__restrict__ acc1,
    const int32_t *__restrict__ acc2,
    const int32_t *__restrict__ acc3,
    const float *__restrict__ s_HL,
    const size_t *__restrict__ blk_off,
    const int *__restrict__ blk_ld,
    __half2 *__restrict__ S_LL_lower) {
  const int r = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (r >= m_rows) return;
  const int jl = static_cast<int>(blockIdx.y);
  if (jl >= wc) return;
  const int i = i0 + r;
  const int j = c0 + jl;
  if (i < j) return;

  const size_t off = (static_cast<size_t>(jl) * static_cast<size_t>(M_strip)) / 2ULL + static_cast<size_t>(r);
  const int2 a0 = reinterpret_cast<const int2 *>(acc0)[off];
  const int2 a1 = reinterpret_cast<const int2 *>(acc1)[off];
  const int2 a2 = reinterpret_cast<const int2 *>(acc2)[off];
  const int2 a3 = (n_mods == 4) ? reinterpret_cast<const int2 *>(acc3)[off] : make_int2(0, 0);

  const double vx = crt_reconstruct_double(n_mods, a0.x, a1.x, a2.x, a3.x);
  const double vy = crt_reconstruct_double(n_mods, a0.y, a1.y, a2.y, a3.y);
  const double sc = static_cast<double>(s_HL[i]) * static_cast<double>(s_HL[j]);

  const int J = j / nb;
  const int jc = j - J * nb;
  const int row_in_blk = i - J * nb;
  const size_t idx = blk_off[J] + static_cast<size_t>(row_in_blk) +
                     static_cast<size_t>(jc) * static_cast<size_t>(blk_ld[J]);
  const __half2 cur = S_LL_lower[idx];
  S_LL_lower[idx] = __floats2half2_rn(
      __low2float(cur) - static_cast<float>(vx * sc),
      __high2float(cur) - static_cast<float>(vy * sc));
}

__global__ void k_backsub_sym_XH_q16(
    int n_H, int n_L, int j0_global, int jChunk, int K_pad, int nrhs_chunk, int r0, int accum,
    const int16_t *__restrict__ M_HL_q16_chunk,
    const float *__restrict__ s_HL,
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

  for (int j0 = 0; j0 < jChunk; j0 += JB) {
    const int jn = min(JB, jChunk - j0);
    const int tot = jn * nrhs_chunk;
    for (int idx = threadIdx.x; idx < tot; idx += blockDim.x) {
      const int jl = idx % jn;
      const int rl = idx / jn;
      const int j = j0_global + j0 + jl;
      const float sc = s_HL[j];
      const cuComplex xv = X_L[static_cast<size_t>(j) + static_cast<size_t>(r0 + rl) * static_cast<size_t>(n_L)];
      sm_x[jl][rl] = make_cuComplex(xv.x * sc, xv.y * sc);
    }
    __syncthreads();

    if (q < n_H) {
      for (int jl = 0; jl < jn; ++jl) {
        const short2 a16 = reinterpret_cast<const short2 *>(
            M_HL_q16_chunk + static_cast<size_t>(j0 + jl) * static_cast<size_t>(K_pad))[q];
        const float ar = static_cast<float>(a16.x);
        const float ai = static_cast<float>(a16.y);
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
    for (int rl = 0; rl < nrhs_chunk; ++rl) {
      const size_t dst = static_cast<size_t>(q) + static_cast<size_t>(r0 + rl) * static_cast<size_t>(n_H);
      if (accum) {
        const cuComplex cur = X_H[dst];
        X_H[dst] = make_cuComplex(cur.x - acc_re[rl], cur.y - acc_im[rl]);
      } else {
        X_H[dst] = make_cuComplex(-acc_re[rl], -acc_im[rl]);
      }
    }
  }
}

// ---------------------------------------------------------------------------------------

struct SymLBlockLU {
  static constexpr int kMaxStripRows = 2048;

  int n = 0, n_L = 0, n_H = 0;
  int nb = 512;
  int N_b = 0;
  int K_pad = 0, n_L_pad = 0;
  int maxlocal = 0;
  double tau = 0.0;
  size_t sym_elems = 0;
  bool stream_mhl = false;
  SymSchurMode schur_mode = SYM_SCHUR_INT8_1;
  int q_max = 127;

  cudaStream_t stream = nullptr;         // not owned
  cublasHandle_t blas = nullptr;         // not owned
  cublasLtHandle_t lt = nullptr;         // not owned (or owned if owns_lt)
  cudaStream_t stream_panel = nullptr;   // optional persistent look-ahead stream (not owned)
  cublasHandle_t blas_panel = nullptr;   // optional persistent look-ahead blas handle (not owned)
  bool owns_lt = false;

  // Host channel tables & symmetry transform descriptors:
  std::vector<int> perm_L;
  std::vector<int> perm_H;
  std::vector<int> slot;
  std::vector<int> orig_m;
  std::vector<int> orig_partner;
  std::vector<cuDoubleComplex> orig_P_over_s;
  std::vector<cuDoubleComplex> orig_s_over_P;

  // Block-column lower layout descriptors:
  std::vector<size_t> h_blk_off;
  std::vector<int> h_blk_ld;
  size_t *d_blk_off = nullptr;
  int *d_blk_ld = nullptr;

  // Core matrix buffers:
  __half2 *S_LL_lower = nullptr;   // packed lower block-column FP16 (~0.5 n_L^2 * 4B)
  int8_t *M_HL_i8 = nullptr;       // K_pad x n_L_pad INT8 (offloaded to host before factor when needed)
  int8_t *h_M_HL_i8 = nullptr;     // optional host backup when freed before factor_sym_ldlt
  int16_t *M_HL_q16 = nullptr;     // K_pad x n_L_pad signed 9/11-bit q16 for Ozaki-II RNS Schur
  int16_t *h_M_HL_q16 = nullptr;   // optional host q16 backup when stream_mhl == true
  size_t m_hl_bytes = 0;           // byte size of M_HL_i8 or M_HL_q16
  float *d_scale_HL = nullptr;     // n_L_pad floats

  // Factorization & solve buffers (allocated in factor_sym_ldlt, kept through solve):
  std::vector<size_t> h_Dinv_off;
  cuComplex *d_Dinv_all = nullptr; // sum w_K^2 * 8B FP32

  // Assembly-only buffers (freed right before Schur / factor):
  cuComplex *d_tile_raw = nullptr;
  cuComplex *d_tile_HL = nullptr;
  int8_t *d_M_HL_col = nullptr;       // K_pad * maxlocal staging buffer when stream_mhl == true
  int16_t *d_M_HL_q16_col = nullptr;  // q16 staging buffer when stream_mhl == true && schur_mode != INT8_1
  int *d_L_atom = nullptr, *d_L_l = nullptr, *d_L_m = nullptr, *d_L_gntcol = nullptr;
  int *d_L_partner = nullptr;
  cuComplex *d_L_wleft = nullptr, *d_L_wright = nullptr;
  int *d_H_atom = nullptr, *d_H_l = nullptr, *d_H_m = nullptr, *d_H_gntcol = nullptr;
  int *d_H_partner = nullptr;
  cuComplex *d_H_wleft = nullptr;
  int *d_col_tmp[2] = {nullptr, nullptr};  // 2 slots of 10 * maxlocal ints
  int *h_col_tmp[2] = {nullptr, nullptr};
};

inline void release_assembly_aux(SymLBlockLU &slb) {
  for (int s = 0; s < 2; ++s) {
    if (slb.h_col_tmp[s]) { cudaFreeHost(slb.h_col_tmp[s]); slb.h_col_tmp[s] = nullptr; }
    if (slb.d_col_tmp[s]) { cudaFree(slb.d_col_tmp[s]); slb.d_col_tmp[s] = nullptr; }
  }
  auto dfree = [](auto *&p) {
    if (p) { cudaFree(p); p = nullptr; }
  };
  dfree(slb.d_tile_raw);
  dfree(slb.d_tile_HL);
  dfree(slb.d_M_HL_col);
  dfree(slb.d_M_HL_q16_col);
  dfree(slb.d_L_atom); dfree(slb.d_L_l); dfree(slb.d_L_m); dfree(slb.d_L_gntcol);
  dfree(slb.d_L_partner); dfree(slb.d_L_wleft); dfree(slb.d_L_wright);
  dfree(slb.d_H_atom); dfree(slb.d_H_l); dfree(slb.d_H_m); dfree(slb.d_H_gntcol);
  dfree(slb.d_H_partner); dfree(slb.d_H_wleft);
}

inline void release_factor_bufs(SymLBlockLU &slb) {
  if (slb.S_LL_lower) { cudaFree(slb.S_LL_lower); slb.S_LL_lower = nullptr; }
  if (slb.d_Dinv_all) { cudaFree(slb.d_Dinv_all); slb.d_Dinv_all = nullptr; }
  if (slb.d_blk_off) { cudaFree(slb.d_blk_off); slb.d_blk_off = nullptr; }
  if (slb.d_blk_ld) { cudaFree(slb.d_blk_ld); slb.d_blk_ld = nullptr; }
}

inline void release(SymLBlockLU &slb) {
  release_assembly_aux(slb);
  release_factor_bufs(slb);
  if (slb.M_HL_i8) cudaFree(slb.M_HL_i8);
  if (slb.h_M_HL_i8) std::free(slb.h_M_HL_i8);
  if (slb.M_HL_q16) cudaFree(slb.M_HL_q16);
  if (slb.h_M_HL_q16) std::free(slb.h_M_HL_q16);
  if (slb.d_scale_HL) cudaFree(slb.d_scale_HL);
  if (slb.owns_lt && slb.lt) cublasLtDestroy(slb.lt);
  slb = SymLBlockLU{};
}

// Compute exact multiplet partner table (atom, l, -m) for original indices 0..n-1.
// Also verifies row_atom is monotonically non-decreasing (standard MsSpec channel order).
inline bool build_partner_table(
    int n, const int *row_atom, const int *row_l, const int *row_m,
    std::vector<int> &out_partner) {
  out_partner.assign(n, -1);
  for (int i = 0; i < n; ++i) {
    if (i > 0 && row_atom[i] < row_atom[i - 1]) return false;
  }
  int a0 = 0;
  while (a0 < n) {
    int a1 = a0 + 1;
    while (a1 < n && row_atom[a1] == row_atom[a0]) ++a1;
    // Match (row_l, -row_m) within atom range [a0, a1)
    for (int i = a0; i < a1; ++i) {
      if (out_partner[i] >= 0) continue;
      if (row_m[i] == 0) {
        out_partner[i] = i;
        continue;
      }
      int found = -1;
      for (int j = a0; j < a1; ++j) {
        if (row_l[j] == row_l[i] && row_m[j] == -row_m[i]) {
          found = j;
          break;
        }
      }
      if (found < 0) return false;
      out_partner[i] = found;
      out_partner[found] = i;
    }
    a0 = a1;
  }
  return true;
}

inline cuDoubleComplex i_pow_double(int l) {
  switch (l & 3) {
    case 0: return make_cuDoubleComplex(1.0, 0.0);
    case 1: return make_cuDoubleComplex(0.0, 1.0);
    case 2: return make_cuDoubleComplex(-1.0, 0.0);
    default: return make_cuDoubleComplex(0.0, -1.0);
  }
}

// Initialize SymLBlockLU partition & allocate packed lower FP16 + INT8 + assembly staging buffers.
// tau == 0.0 activates full-system symmetric mode (n_H = 0, n_L = n, sym_fp16_ldlt).
inline bool init(
    SymLBlockLU &slb, int n, int maxlocal, double tau,
    const int *row_atom, const int *row_l, const int *row_m,
    const int *row_gntcol, const cuDoubleComplex *row_tlk,
    cudaStream_t stream, cublasHandle_t blas, cublasLtHandle_t ext_lt,
    bool &out_activated,
    cudaStream_t stream_panel = nullptr, cublasHandle_t blas_panel = nullptr) {
  out_activated = false;
  release(slb);
  if (n <= 0 || maxlocal <= 0) return true;

  std::vector<int> orig_partner;
  if (!build_partner_table(n, row_atom, row_l, row_m, orig_partner)) return true;

  const int emitter_atom = row_atom[0];
  std::vector<int> perm_L, perm_H, slot(n);
  perm_L.reserve(n);
  perm_H.reserve(n);

  for (int i = 0; i < n; ++i) {
    const double mag = std::hypot(row_tlk[i].x, row_tlk[i].y);
    if (tau > 0.0 && row_atom[i] != emitter_atom && mag <= tau) {
      slot[i] = -(static_cast<int>(perm_H.size()) + 1);
      perm_H.push_back(i);
    } else {
      slot[i] = static_cast<int>(perm_L.size());
      perm_L.push_back(i);
    }
  }

  // Verify every multiplet partner shares the same partition (always true since |t_l| depends only on (atom, l)).
  for (int i = 0; i < n; ++i) {
    const int p = orig_partner[i];
    if ((slot[i] >= 0) != (slot[p] >= 0)) return true;
  }

  const int n_L = static_cast<int>(perm_L.size());
  const int n_H = static_cast<int>(perm_H.size());
  if (n_L <= 0) return true;

  slb.n = n;
  slb.n_L = n_L;
  slb.n_H = n_H;
  slb.maxlocal = maxlocal;
  slb.tau = tau;
  slb.schur_mode = env_schur_mode();
  slb.q_max = (slb.schur_mode == SYM_SCHUR_OZAKI2_CRT4) ? 1023
            : ((slb.schur_mode == SYM_SCHUR_OZAKI2_CRT3) ? 255 : 127);
  slb.K_pad = (n_H > 0) ? align64(2 * n_H) : 0;
  slb.n_L_pad = align64(n_L);
  slb.stream = stream;
  slb.blas = blas;
  slb.stream_panel = stream_panel;
  slb.blas_panel = blas_panel;
  if (ext_lt != nullptr) {
    slb.lt = ext_lt;
    slb.owns_lt = false;
  } else {
    if (cublasLtCreate(&slb.lt) != CUBLAS_STATUS_SUCCESS) return false;
    slb.owns_lt = true;
  }

  slb.perm_L = std::move(perm_L);
  slb.perm_H = std::move(perm_H);
  slb.slot = std::move(slot);
  slb.orig_m.assign(row_m, row_m + n);
  slb.orig_partner = std::move(orig_partner);

  // Build exact complex reciprocity gauge scalars: P_over_s = i^l / sqrt(tlk), s_over_P = sqrt(tlk) / i^l.
  slb.orig_P_over_s.resize(n);
  slb.orig_s_over_P.resize(n);
  std::vector<cuComplex> h_orig_wleft(n), h_orig_wright(n);
  for (int i = 0; i < n; ++i) {
    std::complex<double> t(row_tlk[i].x, row_tlk[i].y);
    if (std::abs(t) < 1.0e-30) t = std::complex<double>(1.0e-30, 0.0);
    const std::complex<double> s = std::sqrt(t);
    const cuDoubleComplex pd = i_pow_double(row_l[i]);
    const std::complex<double> P(pd.x, pd.y);
    const std::complex<double> ps = P / s;
    const std::complex<double> sp = s / P;
    const std::complex<double> wl = -(P * s);   // -i^l * sqrt(t)
    const std::complex<double> wr = sp;         // sqrt(t) / i^l
    slb.orig_P_over_s[i] = make_cuDoubleComplex(ps.real(), ps.imag());
    slb.orig_s_over_P[i] = make_cuDoubleComplex(sp.real(), sp.imag());
    h_orig_wleft[i] = make_cuComplex(static_cast<float>(wl.real()), static_cast<float>(wl.imag()));
    h_orig_wright[i] = make_cuComplex(static_cast<float>(wr.real()), static_cast<float>(wr.imag()));
  }

  // Build packed block-column lower layout with runtime adaptive block size nb in {1024, 512, 256}
  // and automatic host-streamed M_HL_i8 (stream_mhl) when resident storage exceeds free VRAM.
  auto calc_sym_elems = [&](int cand_nb, std::vector<size_t> &offs, std::vector<int> &lds) -> size_t {
    const int nb_cnt = (n_L + cand_nb - 1) / cand_nb;
    offs.resize(nb_cnt);
    lds.resize(nb_cnt);
    size_t acc = 0;
    for (int J = 0; J < nb_cnt; ++J) {
      const int c_J = J * cand_nb;
      const int w_J = std::min(cand_nb, n_L - c_J);
      const int ld_J = align8(n_L - c_J);
      offs[J] = acc;
      lds[J] = ld_J;
      acc += static_cast<size_t>(ld_J) * static_cast<size_t>(w_J);
    }
    return acc;
  };

  size_t free_b = 0, total_b = 0;
  cudaMemGetInfo(&free_b, &total_b);
  const size_t raw_rows = static_cast<size_t>(std::max(n_L, n_H));
  const size_t elem_bytes = (slb.schur_mode == SYM_SCHUR_INT8_1) ? sizeof(int8_t) : sizeof(int16_t);
  const size_t m_hl_bytes = (n_H > 0) ? (static_cast<size_t>(slb.K_pad) * static_cast<size_t>(slb.n_L_pad) * elem_bytes) : 0;
  const size_t aux_est =
      (raw_rows + static_cast<size_t>(n_H)) * static_cast<size_t>(maxlocal) * sizeof(cuComplex) +
      (static_cast<size_t>(n_L) + static_cast<size_t>(n_H)) * 48ULL + (64ULL << 20);

  std::vector<size_t> blk_off_tmp;
  std::vector<int> blk_ld_tmp;
  int chosen_nb = 512;
  const char *env_nb = std::getenv("MSSPEC_V2_SYM_NB");
  int req_nb = 512;
  if (env_nb) {
    if (std::strcmp(env_nb, "256") == 0) req_nb = 256;
    else if (std::strcmp(env_nb, "512") == 0) req_nb = 512;
    else if (std::strcmp(env_nb, "768") == 0) req_nb = 768;
    else if (std::strcmp(env_nb, "1024") == 0) req_nb = 1024;
  }
  const int nb_cands[3] = {req_nb, (req_nb > 512) ? 512 : 256, 256};
  chosen_nb = 256;
  for (int ci = 0; ci < 3; ++ci) {
    const int cand = nb_cands[ci];
    const size_t s_nb = calc_sym_elems(cand, blk_off_tmp, blk_ld_tmp) * sizeof(__half2);
    const size_t ws_nb = static_cast<size_t>(std::max(0, n_L - cand)) * static_cast<size_t>(cand) * 36ULL;
    if (s_nb + ws_nb + (96ULL << 20) <= free_b || cand == 256) {
      chosen_nb = cand;
      break;
    }
  }

  const int nb = chosen_nb;
  const int N_b = (n_L + nb - 1) / nb;
  slb.nb = nb;
  slb.N_b = N_b;
  slb.sym_elems = calc_sym_elems(nb, slb.h_blk_off, slb.h_blk_ld);
  slb.m_hl_bytes = m_hl_bytes;
  const size_t sll_bytes = slb.sym_elems * sizeof(__half2);
  slb.stream_mhl = (n_H > 0) && (sll_bytes + m_hl_bytes + aux_est > free_b);

  bool ok =
      cudaMalloc(reinterpret_cast<void **>(&slb.S_LL_lower), sll_bytes) == cudaSuccess &&
      cudaMalloc(reinterpret_cast<void **>(&slb.d_blk_off), static_cast<size_t>(N_b) * sizeof(size_t)) == cudaSuccess &&
      cudaMalloc(reinterpret_cast<void **>(&slb.d_blk_ld), static_cast<size_t>(N_b) * sizeof(int)) == cudaSuccess &&
      cudaMalloc(reinterpret_cast<void **>(&slb.d_tile_raw), raw_rows * static_cast<size_t>(maxlocal) * sizeof(cuComplex)) == cudaSuccess &&
      cudaMalloc(reinterpret_cast<void **>(&slb.d_L_atom), static_cast<size_t>(n_L) * sizeof(int)) == cudaSuccess &&
      cudaMalloc(reinterpret_cast<void **>(&slb.d_L_l), static_cast<size_t>(n_L) * sizeof(int)) == cudaSuccess &&
      cudaMalloc(reinterpret_cast<void **>(&slb.d_L_m), static_cast<size_t>(n_L) * sizeof(int)) == cudaSuccess &&
      cudaMalloc(reinterpret_cast<void **>(&slb.d_L_gntcol), static_cast<size_t>(n_L) * sizeof(int)) == cudaSuccess &&
      cudaMalloc(reinterpret_cast<void **>(&slb.d_L_partner), static_cast<size_t>(n_L) * sizeof(int)) == cudaSuccess &&
      cudaMalloc(reinterpret_cast<void **>(&slb.d_L_wleft), static_cast<size_t>(n_L) * sizeof(cuComplex)) == cudaSuccess &&
      cudaMalloc(reinterpret_cast<void **>(&slb.d_L_wright), static_cast<size_t>(n_L) * sizeof(cuComplex)) == cudaSuccess;

  if (ok && n_H > 0) {
    if (slb.schur_mode == SYM_SCHUR_INT8_1) {
      if (slb.stream_mhl) {
        slb.h_M_HL_i8 = static_cast<int8_t *>(std::calloc(m_hl_bytes, 1));
        ok = (slb.h_M_HL_i8 != nullptr) &&
             cudaMalloc(reinterpret_cast<void **>(&slb.d_M_HL_col),
                        static_cast<size_t>(slb.K_pad) * static_cast<size_t>(maxlocal)) == cudaSuccess;
      } else {
        ok = cudaMalloc(reinterpret_cast<void **>(&slb.M_HL_i8), m_hl_bytes) == cudaSuccess;
      }
    } else {
      if (slb.stream_mhl) {
        slb.h_M_HL_q16 = static_cast<int16_t *>(std::calloc(m_hl_bytes, 1));
        ok = (slb.h_M_HL_q16 != nullptr) &&
             cudaMalloc(reinterpret_cast<void **>(&slb.d_M_HL_q16_col),
                        static_cast<size_t>(slb.K_pad) * static_cast<size_t>(maxlocal) * sizeof(int16_t)) == cudaSuccess;
      } else {
        ok = cudaMalloc(reinterpret_cast<void **>(&slb.M_HL_q16), m_hl_bytes) == cudaSuccess;
      }
    }
    ok = ok &&
        cudaMalloc(reinterpret_cast<void **>(&slb.d_scale_HL), static_cast<size_t>(slb.n_L_pad) * sizeof(float)) == cudaSuccess &&
        cudaMalloc(reinterpret_cast<void **>(&slb.d_tile_HL), static_cast<size_t>(n_H) * static_cast<size_t>(maxlocal) * sizeof(cuComplex)) == cudaSuccess &&
        cudaMalloc(reinterpret_cast<void **>(&slb.d_H_atom), static_cast<size_t>(n_H) * sizeof(int)) == cudaSuccess &&
        cudaMalloc(reinterpret_cast<void **>(&slb.d_H_l), static_cast<size_t>(n_H) * sizeof(int)) == cudaSuccess &&
        cudaMalloc(reinterpret_cast<void **>(&slb.d_H_m), static_cast<size_t>(n_H) * sizeof(int)) == cudaSuccess &&
        cudaMalloc(reinterpret_cast<void **>(&slb.d_H_gntcol), static_cast<size_t>(n_H) * sizeof(int)) == cudaSuccess &&
        cudaMalloc(reinterpret_cast<void **>(&slb.d_H_partner), static_cast<size_t>(n_H) * sizeof(int)) == cudaSuccess &&
        cudaMalloc(reinterpret_cast<void **>(&slb.d_H_wleft), static_cast<size_t>(n_H) * sizeof(cuComplex)) == cudaSuccess;
  }

  for (int s = 0; s < 2 && ok; ++s) {
    ok = cudaMallocHost(reinterpret_cast<void **>(&slb.h_col_tmp[s]), 10ULL * static_cast<size_t>(maxlocal) * sizeof(int)) == cudaSuccess &&
         cudaMalloc(reinterpret_cast<void **>(&slb.d_col_tmp[s]), 10ULL * static_cast<size_t>(maxlocal) * sizeof(int)) == cudaSuccess;
  }

  if (ok) {
    std::vector<int> h_La(n_L), h_Ll(n_L), h_Lm(n_L), h_Lg(n_L), h_Lp(n_L);
    std::vector<cuComplex> h_Lwl(n_L), h_Lwr(n_L);
    for (int i = 0; i < n_L; ++i) {
      const int orig = slb.perm_L[i];
      h_La[i] = row_atom[orig];
      h_Ll[i] = row_l[orig];
      h_Lm[i] = row_m[orig];
      h_Lg[i] = row_gntcol[orig];
      h_Lp[i] = slb.slot[slb.orig_partner[orig]];
      h_Lwl[i] = h_orig_wleft[orig];
      h_Lwr[i] = h_orig_wright[orig];
    }

    ok = cudaMemcpyAsync(slb.d_blk_off, slb.h_blk_off.data(), static_cast<size_t>(N_b) * sizeof(size_t), cudaMemcpyHostToDevice, stream) == cudaSuccess &&
         cudaMemcpyAsync(slb.d_blk_ld, slb.h_blk_ld.data(), static_cast<size_t>(N_b) * sizeof(int), cudaMemcpyHostToDevice, stream) == cudaSuccess &&
         cudaMemcpyAsync(slb.d_L_atom, h_La.data(), static_cast<size_t>(n_L) * sizeof(int), cudaMemcpyHostToDevice, stream) == cudaSuccess &&
         cudaMemcpyAsync(slb.d_L_l, h_Ll.data(), static_cast<size_t>(n_L) * sizeof(int), cudaMemcpyHostToDevice, stream) == cudaSuccess &&
         cudaMemcpyAsync(slb.d_L_m, h_Lm.data(), static_cast<size_t>(n_L) * sizeof(int), cudaMemcpyHostToDevice, stream) == cudaSuccess &&
         cudaMemcpyAsync(slb.d_L_gntcol, h_Lg.data(), static_cast<size_t>(n_L) * sizeof(int), cudaMemcpyHostToDevice, stream) == cudaSuccess &&
         cudaMemcpyAsync(slb.d_L_partner, h_Lp.data(), static_cast<size_t>(n_L) * sizeof(int), cudaMemcpyHostToDevice, stream) == cudaSuccess &&
         cudaMemcpyAsync(slb.d_L_wleft, h_Lwl.data(), static_cast<size_t>(n_L) * sizeof(cuComplex), cudaMemcpyHostToDevice, stream) == cudaSuccess &&
         cudaMemcpyAsync(slb.d_L_wright, h_Lwr.data(), static_cast<size_t>(n_L) * sizeof(cuComplex), cudaMemcpyHostToDevice, stream) == cudaSuccess;

    if (ok && n_H > 0) {
      std::vector<int> h_Ha(n_H), h_Hl(n_H), h_Hm(n_H), h_Hg(n_H), h_Hp(n_H);
      std::vector<cuComplex> h_Hwl(n_H);
      for (int q = 0; q < n_H; ++q) {
        const int orig = slb.perm_H[q];
        h_Ha[q] = row_atom[orig];
        h_Hl[q] = row_l[orig];
        h_Hm[q] = row_m[orig];
        h_Hg[q] = row_gntcol[orig];
        h_Hp[q] = -slb.slot[slb.orig_partner[orig]] - 1;
        h_Hwl[q] = h_orig_wleft[orig];
      }
      ok = cudaMemcpyAsync(slb.d_H_atom, h_Ha.data(), static_cast<size_t>(n_H) * sizeof(int), cudaMemcpyHostToDevice, stream) == cudaSuccess &&
           cudaMemcpyAsync(slb.d_H_l, h_Hl.data(), static_cast<size_t>(n_H) * sizeof(int), cudaMemcpyHostToDevice, stream) == cudaSuccess &&
           cudaMemcpyAsync(slb.d_H_m, h_Hm.data(), static_cast<size_t>(n_H) * sizeof(int), cudaMemcpyHostToDevice, stream) == cudaSuccess &&
           cudaMemcpyAsync(slb.d_H_gntcol, h_Hg.data(), static_cast<size_t>(n_H) * sizeof(int), cudaMemcpyHostToDevice, stream) == cudaSuccess &&
           cudaMemcpyAsync(slb.d_H_partner, h_Hp.data(), static_cast<size_t>(n_H) * sizeof(int), cudaMemcpyHostToDevice, stream) == cudaSuccess &&
           cudaMemcpyAsync(slb.d_H_wleft, h_Hwl.data(), static_cast<size_t>(n_H) * sizeof(cuComplex), cudaMemcpyHostToDevice, stream) == cudaSuccess;
      if (ok && slb.n_L_pad > n_L) {
        const size_t pad_cols = static_cast<size_t>(slb.n_L_pad - n_L);
        if (slb.M_HL_i8) {
          ok = cudaMemsetAsync(slb.M_HL_i8 + static_cast<size_t>(n_L) * static_cast<size_t>(slb.K_pad),
                               0, pad_cols * static_cast<size_t>(slb.K_pad), stream) == cudaSuccess;
        }
        if (ok && slb.M_HL_q16) {
          ok = cudaMemsetAsync(slb.M_HL_q16 + static_cast<size_t>(n_L) * static_cast<size_t>(slb.K_pad),
                               0, pad_cols * static_cast<size_t>(slb.K_pad) * sizeof(int16_t), stream) == cudaSuccess;
        }
        ok = ok && cudaMemsetAsync(slb.d_scale_HL + n_L, 0, pad_cols * sizeof(float), stream) == cudaSuccess;
      }
    }
  }

  if (ok) {
    dim3 b_eye(256, 1);
    dim3 g_eye(static_cast<unsigned int>((n_L + 255) / 256), static_cast<unsigned int>(n_L));
    k_init_sym_lower_eye<<<g_eye, b_eye, 0, stream>>>(
        n_L, nb, N_b, slb.d_blk_off, slb.d_blk_ld, slb.S_LL_lower);
    ok = cudaGetLastError() == cudaSuccess && cudaStreamSynchronize(stream) == cudaSuccess;
  }

  if (!ok) {
    cudaGetLastError();
    release(slb);
    return false;
  }
  out_activated = true;
  return true;
}

inline bool has_L_cols(const SymLBlockLU &slb, int col0, int nc) {
  for (int c = 0; c < nc; ++c) {
    if (slb.slot[col0 + c] >= 0) return true;
  }
  return false;
}

// Assemble ONLY nc_L columns of atom into lower S_LL_lower and INT8 M_HL_i8 (skips all nc_H columns!).
inline bool assemble_atom_columns(
    SymLBlockLU &slb, int slot_idx, int col0, int nc, int absorber, int nl, int ngaunt, int maxlocal,
    const int *h_col_l, const int *h_col_m, const int *h_col_ind,
    const cuComplex *d_ypair, const cuComplex *d_hpair,
    const cuComplex *d_attpair, const float *d_gnt) {
  int *hbuf = slb.h_col_tmp[slot_idx & 1];
  int *dbuf = slb.d_col_tmp[slot_idx & 1];

  int *l_l = hbuf;
  int *l_m = hbuf + maxlocal;
  int *l_i = hbuf + 2 * maxlocal;
  int *l_s = hbuf + 3 * maxlocal;
  int *l_p = hbuf + 4 * maxlocal;

  int nc_L = 0;
  int c_L_max = -1;
  int c_to_local[512];  // maxlocal <= 512 in practice; guard below
  std::vector<int> c_to_local_heap;
  int *cmap = (nc <= 512) ? c_to_local : (c_to_local_heap.resize(nc), c_to_local_heap.data());
  for (int c = 0; c < nc; ++c) {
    const int sl = slb.slot[col0 + c];
    if (sl >= 0) {
      cmap[c] = nc_L;
      l_l[nc_L] = h_col_l[c];
      l_m[nc_L] = h_col_m[c];
      l_i[nc_L] = h_col_ind[c];
      l_s[nc_L] = sl;
      if (sl > c_L_max) c_L_max = sl;
      ++nc_L;
    } else {
      cmap[c] = -1;
    }
  }
  if (nc_L == 0) return true;  // All channels of this atom lie in H -> zero assembly work!

  // Map column multiplet partner in local 0..nc_L-1 coordinates
  int l_loc_idx = 0;
  for (int c = 0; c < nc; ++c) {
    if (cmap[c] < 0) continue;
    const int p_orig = slb.orig_partner[col0 + c];
    const int p_c = p_orig - col0;
    if (p_c < 0 || p_c >= nc || cmap[p_c] < 0) return false;
    l_p[l_loc_idx] = cmap[p_c];
    ++l_loc_idx;
  }

  if (cudaMemcpyAsync(dbuf, hbuf, 5ULL * static_cast<size_t>(maxlocal) * sizeof(int),
                      cudaMemcpyHostToDevice, slb.stream) != cudaSuccess)
    return false;

  const int *d_ll = dbuf;
  const int *d_lm = dbuf + maxlocal;
  const int *d_li = dbuf + 2 * maxlocal;
  const int *d_ls = dbuf + 3 * maxlocal;
  const int *d_lp = dbuf + 4 * maxlocal;

  // LL lower block: only rows r_L > c_L_max (since all L channels of absorber lie in [c_L_min..c_L_max])
  const int r_start = c_L_max + 1;
  const int m_eval = slb.n_L - r_start;
  if (m_eval > 0) {
    const dim3 gLL(static_cast<unsigned int>((m_eval + 255) / 256), static_cast<unsigned int>(nc_L));
    k_raw_G0_LL<<<gLL, 256, 0, slb.stream>>>(
        slb.n_L, r_start, absorber, nl, ngaunt, maxlocal,
        slb.d_L_atom, slb.d_L_l, slb.d_L_m, slb.d_L_gntcol,
        d_ll, d_lm, d_li, d_ypair, d_hpair, d_attpair, d_gnt, slb.d_tile_raw);
    k_apply_U_sym_LL_lower<<<gLL, 256, 0, slb.stream>>>(
        slb.n_L, r_start, slb.nb, absorber,
        slb.d_L_atom, slb.d_L_m, slb.d_L_partner, slb.d_L_wleft,
        d_lm, d_lp, d_ls, slb.d_L_wright, slb.d_tile_raw,
        slb.d_blk_off, slb.d_blk_ld, slb.S_LL_lower);
  }

  // HL block: all n_H rows x nc_L cols -> d_tile_HL -> INT8 M_HL_i8 (or host h_M_HL_i8)
  if (slb.n_H > 0) {
    const dim3 gHL(static_cast<unsigned int>((slb.n_H + 255) / 256), static_cast<unsigned int>(nc_L));
    k_raw_G0_HL<<<gHL, 256, 0, slb.stream>>>(
        slb.n_H, absorber, nl, ngaunt, maxlocal,
        slb.d_H_atom, slb.d_H_l, slb.d_H_m, slb.d_H_gntcol,
        d_ll, d_lm, d_li, d_ypair, d_hpair, d_attpair, d_gnt, slb.d_tile_raw);
    k_apply_U_sym_HL<<<gHL, 256, 0, slb.stream>>>(
        slb.n_H, absorber,
        slb.d_H_atom, slb.d_H_m, slb.d_H_partner, slb.d_H_wleft,
        d_lm, d_lp, d_ls, slb.d_L_wright, slb.d_tile_raw, slb.d_tile_HL);
    if (slb.schur_mode != SYM_SCHUR_INT8_1) {
      if (slb.stream_mhl) {
        k_quant_HL_cols_q16_contig<<<nc_L, 256, 0, slb.stream>>>(
            slb.n_H, nc_L, slb.K_pad, slb.q_max, slb.d_tile_HL, d_ls, slb.d_M_HL_q16_col, slb.d_scale_HL);
        bool contig = true;
        for (int k = 0; k < nc_L; ++k) {
          if (l_s[k] != l_s[0] + k) { contig = false; break; }
        }
        if (contig) {
          if (cudaMemcpyAsync(slb.h_M_HL_q16 + static_cast<size_t>(l_s[0]) * static_cast<size_t>(slb.K_pad),
                              slb.d_M_HL_q16_col,
                              static_cast<size_t>(nc_L) * static_cast<size_t>(slb.K_pad) * sizeof(int16_t),
                              cudaMemcpyDeviceToHost, slb.stream) != cudaSuccess)
            return false;
        } else {
          for (int k = 0; k < nc_L; ++k) {
            if (cudaMemcpyAsync(slb.h_M_HL_q16 + static_cast<size_t>(l_s[k]) * static_cast<size_t>(slb.K_pad),
                                slb.d_M_HL_q16_col + static_cast<size_t>(k) * static_cast<size_t>(slb.K_pad),
                                static_cast<size_t>(slb.K_pad) * sizeof(int16_t),
                                cudaMemcpyDeviceToHost, slb.stream) != cudaSuccess)
              return false;
          }
        }
      } else {
        k_quant_HL_cols_q16<<<nc_L, 256, 0, slb.stream>>>(
            slb.n_H, nc_L, slb.K_pad, slb.q_max, slb.d_tile_HL, d_ls, slb.M_HL_q16, slb.d_scale_HL);
      }
    } else if (slb.stream_mhl) {
      k_quant_HL_cols_contig<<<nc_L, 256, 0, slb.stream>>>(
          slb.n_H, nc_L, slb.K_pad, slb.d_tile_HL, d_ls, slb.d_M_HL_col, slb.d_scale_HL);
      bool contig = true;
      for (int k = 0; k < nc_L; ++k) {
        if (l_s[k] != l_s[0] + k) { contig = false; break; }
      }
      if (contig) {
        if (cudaMemcpyAsync(slb.h_M_HL_i8 + static_cast<size_t>(l_s[0]) * static_cast<size_t>(slb.K_pad),
                            slb.d_M_HL_col, static_cast<size_t>(nc_L) * static_cast<size_t>(slb.K_pad),
                            cudaMemcpyDeviceToHost, slb.stream) != cudaSuccess)
          return false;
      } else {
        for (int k = 0; k < nc_L; ++k) {
          if (cudaMemcpyAsync(slb.h_M_HL_i8 + static_cast<size_t>(l_s[k]) * static_cast<size_t>(slb.K_pad),
                              slb.d_M_HL_col + static_cast<size_t>(k) * static_cast<size_t>(slb.K_pad),
                              static_cast<size_t>(slb.K_pad),
                              cudaMemcpyDeviceToHost, slb.stream) != cudaSuccess)
            return false;
        }
      }
    } else {
      lblock_lu::k_quant_HL_cols<<<nc_L, 256, 0, slb.stream>>>(
          slb.n_H, nc_L, slb.K_pad, slb.d_tile_HL, d_ls, slb.M_HL_i8, slb.d_scale_HL);
    }
  }

  return cudaGetLastError() == cudaSuccess;
}

// Compute symmetric Schur complement S_LL_lower -= M_HL^T * M_HL directly from INT8 M_HL_i8,
// evaluating ONLY lower-triangular column chunks (c0 < i0 + m_rows).
inline bool compute_sym_schur(
    SymLBlockLU &slb, size_t *out_schur_peak_free = nullptr, size_t *out_total_b = nullptr) {
  release_assembly_aux(slb);
  if (slb.n_H <= 0) return true;

  const int n_L = slb.n_L;
  const int n_H = slb.n_H;
  const int K_pad = slb.K_pad;
  cudaStream_t stream = slb.stream;
  const bool ozaki_rns = (slb.schur_mode != SYM_SCHUR_INT8_1);
  const int n_mods = (slb.schur_mode == SYM_SCHUR_OZAKI2_CRT3) ? 3 : ((slb.schur_mode == SYM_SCHUR_OZAKI2_CRT4) ? 4 : 1);
  static constexpr int kMods3[3] = {251, 253, 255};
  static constexpr int kMods4[4] = {247, 251, 253, 255};
  const int *mods = (n_mods == 3) ? kMods3 : kMods4;

  size_t free_b = 0, total_b = 0;
  cudaMemGetInfo(&free_b, &total_b);
  const size_t strip_budget = (free_b > (64ULL << 20)) ? (free_b * 7ULL) / 10ULL : (32ULL << 20);
  int strip_rows_max = 256;
  int wc_max = std::min(512, align64(n_L));
  bool found_cfg = false;
  for (int cand_wc : {(slb.stream_mhl && !ozaki_rns) ? 2048 : 1024, 1024, 512, 256}) {
    const int wc_eff = std::min(cand_wc, align64(n_L));
    for (int cand_sr : {SymLBlockLU::kMaxStripRows, 1024, 512, 256, 128}) {
      const int sr_eff = std::min(cand_sr, n_L);
      const int m_pad = align64(2 * sr_eff);
      size_t stream_extra = 0;
      if (ozaki_rns) {
        stream_extra = static_cast<size_t>(K_pad) * static_cast<size_t>(align64(wc_eff));
        if (slb.stream_mhl) {
          stream_extra += static_cast<size_t>(K_pad) * (static_cast<size_t>(wc_eff) + static_cast<size_t>(sr_eff)) * sizeof(int16_t);
        }
      } else if (slb.stream_mhl) {
        stream_extra = static_cast<size_t>(K_pad) * (static_cast<size_t>(wc_eff) + static_cast<size_t>(sr_eff));
      }
      const size_t need = stream_extra +
                          static_cast<size_t>(K_pad) * static_cast<size_t>(m_pad) +
                          static_cast<size_t>(n_mods) * static_cast<size_t>(m_pad) * static_cast<size_t>(wc_eff) * sizeof(int32_t);
      if (need <= strip_budget) {
        strip_rows_max = cand_sr;
        wc_max = wc_eff;
        found_cfg = true;
        break;
      }
    }
    if (found_cfg) break;
  }

  const int n_strips = (n_L + strip_rows_max - 1) / strip_rows_max;
  const int strip_cap = (n_L + n_strips - 1) / n_strips;
  const int M_strip_max = align64(2 * strip_cap);
  const int N_pad_max = align64(wc_max);

  int8_t *d_MLT_i8 = nullptr, *d_B_col = nullptr, *d_A_strip = nullptr;
  int8_t *d_B_rns[4] = {nullptr, nullptr, nullptr, nullptr};
  int16_t *d_B_q16 = nullptr, *d_A_q16 = nullptr;
  int32_t *d_acc = nullptr;
  int32_t *d_acc_rns[4] = {nullptr, nullptr, nullptr, nullptr};
  auto cleanup = [&]() {
    if (d_acc) cudaFree(d_acc);
    for (int m = 0; m < 4; ++m) if (d_acc_rns[m]) cudaFree(d_acc_rns[m]);
    for (int m = 0; m < 4; ++m) if (d_B_rns[m]) cudaFree(d_B_rns[m]);
    if (d_MLT_i8) cudaFree(d_MLT_i8);
    if (d_A_strip) cudaFree(d_A_strip);
    if (d_B_col) cudaFree(d_B_col);
    if (d_A_q16) cudaFree(d_A_q16);
    if (d_B_q16) cudaFree(d_B_q16);
  };

  bool ok =
      cudaMalloc(reinterpret_cast<void **>(&d_MLT_i8), static_cast<size_t>(K_pad) * static_cast<size_t>(M_strip_max)) == cudaSuccess;
  bool hoist_rns_b = false;
  if (ok && ozaki_rns) {
    ok = cudaMalloc(reinterpret_cast<void **>(&d_B_rns[0]), static_cast<size_t>(K_pad) * static_cast<size_t>(N_pad_max)) == cudaSuccess;
    if (ok) {
      hoist_rns_b = true;
      for (int m = 1; m < n_mods; ++m) {
        if (cudaMalloc(reinterpret_cast<void **>(&d_B_rns[m]),
                       static_cast<size_t>(K_pad) * static_cast<size_t>(N_pad_max)) != cudaSuccess) {
          cudaGetLastError();
          for (int pm = 1; pm < m; ++pm) {
            cudaFree(d_B_rns[pm]);
            d_B_rns[pm] = nullptr;
          }
          hoist_rns_b = false;
          break;
        }
      }
    }
    for (int m = 0; m < n_mods && ok; ++m) {
      ok = cudaMalloc(reinterpret_cast<void **>(&d_acc_rns[m]),
                      static_cast<size_t>(M_strip_max) * static_cast<size_t>(N_pad_max) * sizeof(int32_t)) == cudaSuccess;
    }
    if (ok && slb.stream_mhl) {
      ok = cudaMalloc(reinterpret_cast<void **>(&d_B_q16),
                      static_cast<size_t>(K_pad) * static_cast<size_t>(wc_max) * sizeof(int16_t)) == cudaSuccess &&
           cudaMalloc(reinterpret_cast<void **>(&d_A_q16),
                      static_cast<size_t>(K_pad) * static_cast<size_t>(strip_cap) * sizeof(int16_t)) == cudaSuccess;
    }
  } else if (ok) {
    ok = cudaMalloc(reinterpret_cast<void **>(&d_acc),
                    static_cast<size_t>(M_strip_max) * static_cast<size_t>(N_pad_max) * sizeof(int32_t)) == cudaSuccess;
    if (ok && slb.stream_mhl) {
      ok = cudaMalloc(reinterpret_cast<void **>(&d_B_col), static_cast<size_t>(K_pad) * static_cast<size_t>(N_pad_max)) == cudaSuccess &&
           cudaMalloc(reinterpret_cast<void **>(&d_A_strip), static_cast<size_t>(K_pad) * static_cast<size_t>(strip_cap)) == cudaSuccess;
    }
  }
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

  bool has_cached_full = false, has_cached_tail = false;
  int cm_full = 0, cn_full = 0, cm_tail = 0, cn_tail = 0;
  cublasLtMatmulAlgo_t algo_full{}, algo_tail{};

  if (ozaki_rns) {
    const int n_pairs = K_pad / 2;
    for (int c0 = 0; c0 < n_L; c0 += wc_max) {
      const int wc = std::min(wc_max, n_L - c0);
      const int N_pad = align64(wc);
      const int16_t *B_q16_ptr = slb.M_HL_q16;
      int B_cstart = c0;
      if (slb.stream_mhl) {
        if (cudaMemcpyAsync(d_B_q16,
                            slb.h_M_HL_q16 + static_cast<size_t>(c0) * static_cast<size_t>(K_pad),
                            static_cast<size_t>(wc) * static_cast<size_t>(K_pad) * sizeof(int16_t),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess) {
          cleanup();
          return false;
        }
        B_q16_ptr = d_B_q16;
        B_cstart = 0;
      }

      const dim3 bgrid((n_pairs + 255) / 256, N_pad);
      if (hoist_rns_b) {
        for (int m_idx = 0; m_idx < n_mods; ++m_idx) {
          k_extract_rns_cols_q16<<<bgrid, 256, 0, stream>>>(
              n_H, B_cstart, wc, N_pad, K_pad, mods[m_idx], B_q16_ptr, d_B_rns[m_idx]);
        }
        if (cudaGetLastError() != cudaSuccess) {
          cleanup();
          return false;
        }
      }

      for (int i0 = c0; i0 < n_L; i0 += strip_cap) {
        const int m_rows = std::min(strip_cap, n_L - i0);
        if (m_rows <= 0) break;
        const int M_strip = align64(2 * m_rows);
        const int16_t *A_q16_ptr = slb.M_HL_q16;
        int A_istart = i0;
        if (slb.stream_mhl) {
          if (cudaMemcpyAsync(d_A_q16,
                              slb.h_M_HL_q16 + static_cast<size_t>(i0) * static_cast<size_t>(K_pad),
                              static_cast<size_t>(m_rows) * static_cast<size_t>(K_pad) * sizeof(int16_t),
                              cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            cleanup();
            return false;
          }
          A_q16_ptr = d_A_q16;
          A_istart = 0;
        }

        const int n_col_blocks = m_rows + std::max(0, M_strip - 2 * m_rows);
        const dim3 pgrid((n_pairs + 255) / 256, n_col_blocks);
        const bool is_full = (N_pad == wc_max);

        for (int m_idx = 0; m_idx < n_mods; ++m_idx) {
          const int mod_val = mods[m_idx];
          int8_t *d_B_cur = hoist_rns_b ? d_B_rns[m_idx] : d_B_rns[0];
          if (!hoist_rns_b) {
            k_extract_rns_cols_q16<<<bgrid, 256, 0, stream>>>(
                n_H, B_cstart, wc, N_pad, K_pad, mod_val, B_q16_ptr, d_B_cur);
          }
          k_pack_MLT_rns_strip_q16<<<pgrid, 256, 0, stream>>>(
              n_H, A_istart, m_rows, K_pad, M_strip, mod_val, A_q16_ptr, d_MLT_i8);
          if (cudaGetLastError() != cudaSuccess) {
            cleanup();
            return false;
          }
          const bool gemm_ok = is_full
              ? lblock_lu::run_int8_tn_gemm(slb.lt, slb.blas, stream, M_strip, N_pad, K_pad,
                                            d_MLT_i8, d_B_cur, d_acc_rns[m_idx],
                                            has_cached_full, cm_full, cn_full, algo_full)
              : lblock_lu::run_int8_tn_gemm(slb.lt, slb.blas, stream, M_strip, N_pad, K_pad,
                                            d_MLT_i8, d_B_cur, d_acc_rns[m_idx],
                                            has_cached_tail, cm_tail, cn_tail, algo_tail);
          if (!gemm_ok) {
            cleanup();
            return false;
          }
        }

        const dim3 dgrid(static_cast<unsigned int>((m_rows + 255) / 256), static_cast<unsigned int>(wc));
        k_crt_dequant_sub_sym_sll<<<dgrid, 256, 0, stream>>>(
            n_L, slb.nb, i0, m_rows, c0, wc, M_strip, n_mods,
            d_acc_rns[0], d_acc_rns[1], d_acc_rns[2], (n_mods == 4) ? d_acc_rns[3] : nullptr,
            slb.d_scale_HL, slb.d_blk_off, slb.d_blk_ld, slb.S_LL_lower);
        if (cudaGetLastError() != cudaSuccess) {
          cleanup();
          return false;
        }
      }
    }
  } else if (slb.stream_mhl) {
    for (int c0 = 0; c0 < n_L; c0 += wc_max) {
      const int wc = std::min(wc_max, n_L - c0);
      const int N_pad = align64(wc);
      if (cudaMemcpyAsync(d_B_col, slb.h_M_HL_i8 + static_cast<size_t>(c0) * static_cast<size_t>(K_pad),
                          static_cast<size_t>(N_pad) * static_cast<size_t>(K_pad),
                          cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        cleanup();
        return false;
      }
      for (int i0 = c0; i0 < n_L; i0 += strip_cap) {
        const int m_rows = std::min(strip_cap, n_L - i0);
        if (m_rows <= 0) break;
        const int M_strip = align64(2 * m_rows);
        if (cudaMemcpyAsync(d_A_strip, slb.h_M_HL_i8 + static_cast<size_t>(i0) * static_cast<size_t>(K_pad),
                            static_cast<size_t>(m_rows) * static_cast<size_t>(K_pad),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess) {
          cleanup();
          return false;
        }
        const int n_pairs = K_pad / 2;
        const int n_col_blocks = m_rows + std::max(0, M_strip - 2 * m_rows);
        dim3 pgrid((n_pairs + 255) / 256, n_col_blocks);
        k_pack_MLT_strip_from_MHL<<<pgrid, 256, 0, stream>>>(
            n_H, 0, m_rows, K_pad, M_strip, d_A_strip, d_MLT_i8);
        if (cudaGetLastError() != cudaSuccess) {
          cleanup();
          return false;
        }

        const bool is_full = (N_pad == wc_max);
        const bool gemm_ok = is_full
            ? lblock_lu::run_int8_tn_gemm(slb.lt, slb.blas, stream, M_strip, N_pad, K_pad,
                                          d_MLT_i8, d_B_col, d_acc,
                                          has_cached_full, cm_full, cn_full, algo_full)
            : lblock_lu::run_int8_tn_gemm(slb.lt, slb.blas, stream, M_strip, N_pad, K_pad,
                                          d_MLT_i8, d_B_col, d_acc,
                                          has_cached_tail, cm_tail, cn_tail, algo_tail);
        if (!gemm_ok) {
          cleanup();
          return false;
        }

        const dim3 dgrid(static_cast<unsigned int>((m_rows + 255) / 256), static_cast<unsigned int>(wc));
        k_dequant_sub_sym_sll<<<dgrid, 256, 0, stream>>>(
            n_L, slb.nb, i0, m_rows, c0, wc, M_strip,
            d_acc, slb.d_scale_HL, slb.d_blk_off, slb.d_blk_ld, slb.S_LL_lower);
        if (cudaGetLastError() != cudaSuccess) {
          cleanup();
          return false;
        }
      }
    }
  } else {
    for (int s = 0; s < n_strips; ++s) {
      const int i0 = s * strip_cap;
      const int m_rows = std::min(strip_cap, n_L - i0);
      if (m_rows <= 0) break;
      const int M_strip = align64(2 * m_rows);

      const int n_pairs = K_pad / 2;
      const int n_col_blocks = m_rows + std::max(0, M_strip - 2 * m_rows);
      dim3 pgrid((n_pairs + 255) / 256, n_col_blocks);
      k_pack_MLT_strip_from_MHL<<<pgrid, 256, 0, stream>>>(
          n_H, i0, m_rows, K_pad, M_strip, slb.M_HL_i8, d_MLT_i8);
      if (cudaGetLastError() != cudaSuccess) {
        cleanup();
        return false;
      }

      for (int c0 = 0; c0 < i0 + m_rows; c0 += wc_max) {
        const int wc = std::min(wc_max, std::min(n_L, i0 + m_rows) - c0);
        const int N_pad = align64(wc);
        const int8_t *B_tile = slb.M_HL_i8 + static_cast<size_t>(c0) * static_cast<size_t>(K_pad);

        bool is_full = (N_pad == wc_max);
        bool gemm_ok = is_full
            ? lblock_lu::run_int8_tn_gemm(slb.lt, slb.blas, stream, M_strip, N_pad, K_pad,
                                          d_MLT_i8, B_tile, d_acc,
                                          has_cached_full, cm_full, cn_full, algo_full)
            : lblock_lu::run_int8_tn_gemm(slb.lt, slb.blas, stream, M_strip, N_pad, K_pad,
                                          d_MLT_i8, B_tile, d_acc,
                                          has_cached_tail, cm_tail, cn_tail, algo_tail);
        if (!gemm_ok) {
          cleanup();
          return false;
        }

        const dim3 dgrid(static_cast<unsigned int>((m_rows + 255) / 256), static_cast<unsigned int>(wc));
        k_dequant_sub_sym_sll<<<dgrid, 256, 0, stream>>>(
            n_L, slb.nb, i0, m_rows, c0, wc, M_strip,
            d_acc, slb.d_scale_HL, slb.d_blk_off, slb.d_blk_ld, slb.S_LL_lower);
        if (cudaGetLastError() != cudaSuccess) {
          cleanup();
          return false;
        }
      }
    }
  }

  const cudaError_t sync_err = cudaStreamSynchronize(stream);
  cleanup();
  if (sync_err != cudaSuccess) return false;

  // Offload M_HL_i8 or M_HL_q16 to host RAM when remaining VRAM cannot hold factor_sym_ldlt (~36 * n_L * nb + 64 MiB).
  if (slb.n_H > 0 && (slb.M_HL_i8 || slb.M_HL_q16)) {
    size_t fb_after = 0, tb_after = 0;
    if (cudaMemGetInfo(&fb_after, &tb_after) == cudaSuccess) {
      const size_t max_mr_est = static_cast<size_t>(std::max(0, n_L - slb.nb));
      const size_t factor_ws_est = max_mr_est * static_cast<size_t>(slb.nb) * 36ULL + (64ULL << 20);
      if (fb_after < factor_ws_est) {
        if (slb.M_HL_q16) {
          slb.m_hl_bytes = static_cast<size_t>(slb.K_pad) * static_cast<size_t>(slb.n_L_pad) * sizeof(int16_t);
          slb.h_M_HL_q16 = static_cast<int16_t *>(std::malloc(slb.m_hl_bytes));
          if (!slb.h_M_HL_q16) return false;
          if (cudaMemcpy(slb.h_M_HL_q16, slb.M_HL_q16, slb.m_hl_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
            std::free(slb.h_M_HL_q16);
            slb.h_M_HL_q16 = nullptr;
            return false;
          }
          cudaFree(slb.M_HL_q16);
          slb.M_HL_q16 = nullptr;
        } else if (slb.M_HL_i8) {
          slb.m_hl_bytes = static_cast<size_t>(slb.K_pad) * static_cast<size_t>(slb.n_L_pad);
          slb.h_M_HL_i8 = static_cast<int8_t *>(std::malloc(slb.m_hl_bytes));
          if (!slb.h_M_HL_i8) return false;
          if (cudaMemcpy(slb.h_M_HL_i8, slb.M_HL_i8, slb.m_hl_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
            std::free(slb.h_M_HL_i8);
            slb.h_M_HL_i8 = nullptr;
            return false;
          }
          cudaFree(slb.M_HL_i8);
          slb.M_HL_i8 = nullptr;
        }
      }
    }
  }
  return true;
}

// Dual-precision cublasLt trailing GEMM helper supporting FP16-accumulate Tensor Cores (17.44 TFLOP/s on sm_86)
// with seamless fallback to FP32-accumulate cublasLt/cublasGemmEx when requested or on odd tails.
inline bool select_lt_algo_16f(
    cublasLtHandle_t lt, cublasLtMatmulDesc_t desc_16f, cublasLtMatmulPreference_t pref,
    cublasLtMatrixLayout_t layA, cublasLtMatrixLayout_t layB, cublasLtMatrixLayout_t layC,
    int M, int N, int K, int ldc, half_lu::LtAlgoCache &cache) {
  if (cache.valid && cache.M == M && cache.N == N && cache.K == K && cache.ldc == ldc) return true;
  cache.M = M; cache.N = N; cache.K = K; cache.ldc = ldc; cache.valid = false;
  cublasLtMatmulHeuristicResult_t heur[12];
  int found = 0;
  if (cublasLtMatmulAlgoGetHeuristic(lt, desc_16f, layA, layB, layC, layC,
                                     pref, 12, heur, &found) == CUBLAS_STATUS_SUCCESS && found > 0) {
    for (int i = 0; i < found; ++i) {
      if (heur[i].workspaceSize == 0) {
        cache.algo = heur[i].algo;
        cache.valid = true;
        return true;
      }
    }
  }
  return false;
}

inline bool trailing_gemm_lt_mode(
    half_lu::HalfLU &hl, cublasLtMatmulDesc_t desc_16f, bool use_16f,
    int M, int N, int K, const void *dA, int lda, const void *dB, int ldb,
    void *dC, int ldc, half_lu::LtAlgoCache &cache) {
  if (!use_16f) {
    return half_lu::trailing_gemm_lt(hl, M, N, K, dA, lda, dB, ldb, dC, ldc, cache);
  }
  const __half hm1 = __float2half(-1.0f);
  const __half hone = __float2half(1.0f);
  if (desc_16f != nullptr) {
    cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layC = nullptr;
    const bool lay_ok =
        cublasLtMatrixLayoutCreate(&layA, CUDA_R_16F, M, K, lda) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&layB, CUDA_R_16F, K, N, ldb) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&layC, CUDA_R_16F, M, N, ldc) == CUBLAS_STATUS_SUCCESS;
    bool lt_ok = false;
    bool tried_lt = false;
    if (lay_ok && select_lt_algo_16f(hl.lt, desc_16f, hl.lt_pref, layA, layB, layC, M, N, K, ldc, cache)) {
      tried_lt = true;
      lt_ok = cublasLtMatmul(hl.lt, desc_16f, &hm1, dA, layA, dB, layB, &hone,
                             dC, layC, dC, layC, &cache.algo, nullptr, 0, hl.stream) == CUBLAS_STATUS_SUCCESS;
    }
    if (layA) cublasLtMatrixLayoutDestroy(layA);
    if (layB) cublasLtMatrixLayoutDestroy(layB);
    if (layC) cublasLtMatrixLayoutDestroy(layC);
    if (tried_lt) return lt_ok;
  }
  cublasSetMathMode(hl.blas, CUBLAS_DEFAULT_MATH);
  return cublasGemmEx(hl.blas, CUBLAS_OP_N, CUBLAS_OP_N, M, N, K,
                      &hm1, dA, CUDA_R_16F, lda,
                      dB, CUDA_R_16F, ldb,
                      &hone, dC, CUDA_R_16F, ldc,
                      CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS;
}

// Factor packed lower FP16 matrix S_LL_lower = L D L^T using runtime block size slb.nb:
//   * Invert diagonal block D_K in FP32 via exact partial-pivoted panel LU + 2 TRSMs (0 cuSOLVER VRAM)
//   * Compute L_{21} = A_{21} * D_K^{-1} in FP32 / TF32
//   * Trailing symmetric update S_{J,J:} -= L_{21, J:} * A_{21, J}^T via FP16-16F Tensor Cores (17.44 TFLOP/s)
//   * Dual-stream look-ahead overlaps next panel (K+1) on stream_panel with J>=K+2 trailing Tensor Cores on stream_tc
inline bool factor_sym_ldlt(SymLBlockLU &slb) {
  release_assembly_aux(slb);
  const int n_L = slb.n_L;
  const int nb = slb.nb;
  const int N_b = slb.N_b;
  cudaStream_t stream_tc = slb.stream;

  const char *fp16_acc_env = std::getenv("MSSPEC_V2_SYM_FP16_ACC");
  const bool use_16f = (fp16_acc_env != nullptr && fp16_acc_env[0] == '1') && (n_L >= 4096);

  slb.h_Dinv_off.resize(N_b);
  size_t dinv_elems = 0;
  for (int K = 0; K < N_b; ++K) {
    const int w = std::min(nb, n_L - K * nb);
    slb.h_Dinv_off[K] = dinv_elems;
    dinv_elems += static_cast<size_t>(w) * static_cast<size_t>(w);
  }
  const int max_mr = std::max(0, n_L - nb);
  const int max_mr_pad = (max_mr > 0) ? align8(max_mr) : 0;

  size_t free_b = 0, total_b = 0;
  cudaMemGetInfo(&free_b, &total_b);
  const size_t single_panel_bytes =
      dinv_elems * sizeof(cuComplex) +
      static_cast<size_t>(nb) * static_cast<size_t>(nb) * sizeof(cuComplex) +
      (static_cast<size_t>(max_mr) * static_cast<size_t>(nb) * 20ULL) +
      (static_cast<size_t>(max_mr_pad) * static_cast<size_t>(nb) * 8ULL);
  const bool dual_stream = (N_b >= 4) && (max_mr > 0) &&
                           (free_b > 2ULL * single_panel_bytes + (128ULL << 20));
  const int n_bufs = dual_stream ? 2 : 1;

  half_lu::HalfLU hl{};
  hl.n = n_L;
  hl.nb = nb;
  hl.stream = stream_tc;
  hl.blas = slb.blas;
  hl.lt = slb.lt;

  cudaStream_t stream_panel = stream_tc;
  cublasHandle_t blas_panel = slb.blas;
  bool owns_panel_stream = false;
  bool owns_panel_blas = false;
  cudaEvent_t ev_next_ready = nullptr;
  cudaEvent_t ev_panel_done[2] = {nullptr, nullptr};
  cudaEvent_t ev_tc_done[2] = {nullptr, nullptr};
  bool ev_tc_recorded[2] = {false, false};

  cuComplex *d_Dk = nullptr, *d_A21[2] = {nullptr, nullptr}, *d_L21[2] = {nullptr, nullptr};
  __half2 *d_abig[2] = {nullptr, nullptr};
  __half *d_bbig_all[2] = {nullptr, nullptr};
  int *d_piv = nullptr;
  cublasLtMatmulDesc_t lt_desc_16f = nullptr;

  auto cleanup_ws = [&]() {
    if (dual_stream) {
      for (int i = 0; i < 2; ++i) {
        if (ev_panel_done[i]) cudaEventDestroy(ev_panel_done[i]);
        if (ev_tc_done[i]) cudaEventDestroy(ev_tc_done[i]);
      }
      if (ev_next_ready) cudaEventDestroy(ev_next_ready);
      if (owns_panel_blas && blas_panel && blas_panel != slb.blas) cublasDestroy(blas_panel);
      if (owns_panel_stream && stream_panel && stream_panel != stream_tc) cudaStreamDestroy(stream_panel);
    }
    for (int i = 0; i < 2; ++i) {
      if (d_bbig_all[i]) cudaFree(d_bbig_all[i]);
      if (d_abig[i]) cudaFree(d_abig[i]);
      if (d_L21[i]) cudaFree(d_L21[i]);
      if (d_A21[i]) cudaFree(d_A21[i]);
    }
    if (d_Dk) cudaFree(d_Dk);
    if (d_piv) cudaFree(d_piv);
    if (hl.rec_best2) cudaFree(hl.rec_best2);
    if (hl.rec_urow) cudaFree(hl.rec_urow);
    if (hl.rec_inv) cudaFree(hl.rec_inv);
    if (hl.ppiv) cudaFree(hl.ppiv);
    if (hl.info) cudaFree(hl.info);
    if (lt_desc_16f) cublasLtMatmulDescDestroy(lt_desc_16f);
    if (hl.lt_pref) cublasLtMatmulPreferenceDestroy(hl.lt_pref);
    if (hl.lt_desc) cublasLtMatmulDescDestroy(hl.lt_desc);
  };

  cublasOperation_t opN = CUBLAS_OP_N;
  const size_t zero_ws = 0;
  bool ok =
      cudaMalloc(reinterpret_cast<void **>(&slb.d_Dinv_all), dinv_elems * sizeof(cuComplex)) == cudaSuccess &&
      cudaMalloc(reinterpret_cast<void **>(&d_Dk), static_cast<size_t>(nb) * static_cast<size_t>(nb) * sizeof(cuComplex)) == cudaSuccess &&
      cudaMalloc(reinterpret_cast<void **>(&d_piv), static_cast<size_t>(nb) * sizeof(int)) == cudaSuccess &&
      cudaMalloc(reinterpret_cast<void **>(&hl.ppiv), static_cast<size_t>(nb) * sizeof(int)) == cudaSuccess &&
      cudaMalloc(reinterpret_cast<void **>(&hl.info), sizeof(int)) == cudaSuccess &&
      cudaMalloc(reinterpret_cast<void **>(&hl.rec_best2), 2 * sizeof(unsigned long long)) == cudaSuccess &&
      cudaMalloc(reinterpret_cast<void **>(&hl.rec_urow), 16 * sizeof(cuComplex)) == cudaSuccess &&
      cudaMalloc(reinterpret_cast<void **>(&hl.rec_inv), sizeof(cuComplex)) == cudaSuccess &&
      cublasLtMatmulDescCreate(&hl.lt_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS &&
      cublasLtMatmulDescSetAttribute(hl.lt_desc, CUBLASLT_MATMUL_DESC_TRANSA, &opN, sizeof(opN)) == CUBLAS_STATUS_SUCCESS &&
      cublasLtMatmulDescSetAttribute(hl.lt_desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)) == CUBLAS_STATUS_SUCCESS &&
      cublasLtMatmulDescCreate(&lt_desc_16f, CUBLAS_COMPUTE_16F, CUDA_R_16F) == CUBLAS_STATUS_SUCCESS &&
      cublasLtMatmulDescSetAttribute(lt_desc_16f, CUBLASLT_MATMUL_DESC_TRANSA, &opN, sizeof(opN)) == CUBLAS_STATUS_SUCCESS &&
      cublasLtMatmulDescSetAttribute(lt_desc_16f, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)) == CUBLAS_STATUS_SUCCESS &&
      cublasLtMatmulPreferenceCreate(&hl.lt_pref) == CUBLAS_STATUS_SUCCESS &&
      cublasLtMatmulPreferenceSetAttribute(hl.lt_pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &zero_ws, sizeof(zero_ws)) == CUBLAS_STATUS_SUCCESS;

  for (int i = 0; i < n_bufs && ok && max_mr > 0; ++i) {
    ok =
        cudaMalloc(reinterpret_cast<void **>(&d_A21[i]), static_cast<size_t>(max_mr) * static_cast<size_t>(nb) * sizeof(cuComplex)) == cudaSuccess &&
        cudaMalloc(reinterpret_cast<void **>(&d_L21[i]), static_cast<size_t>(max_mr) * static_cast<size_t>(nb) * sizeof(cuComplex)) == cudaSuccess &&
        cudaMalloc(reinterpret_cast<void **>(&d_abig[i]), 2ULL * static_cast<size_t>(max_mr_pad) * static_cast<size_t>(nb) * sizeof(__half2)) == cudaSuccess &&
        cudaMalloc(reinterpret_cast<void **>(&d_bbig_all[i]), 2ULL * static_cast<size_t>(nb) * static_cast<size_t>(max_mr) * sizeof(__half)) == cudaSuccess;
  }

  if (ok && dual_stream) {
    if (slb.stream_panel != nullptr && slb.blas_panel != nullptr) {
      stream_panel = slb.stream_panel;
      blas_panel = slb.blas_panel;
    } else {
      ok = cudaStreamCreateWithFlags(&stream_panel, cudaStreamNonBlocking) == cudaSuccess &&
           cublasCreate(&blas_panel) == CUBLAS_STATUS_SUCCESS &&
           cublasSetStream(blas_panel, stream_panel) == CUBLAS_STATUS_SUCCESS;
      owns_panel_stream = true;
      owns_panel_blas = true;
    }
    if (ok) {
      ok = cudaEventCreateWithFlags(&ev_next_ready, cudaEventDisableTiming) == cudaSuccess &&
           cudaEventCreateWithFlags(&ev_panel_done[0], cudaEventDisableTiming) == cudaSuccess &&
           cudaEventCreateWithFlags(&ev_panel_done[1], cudaEventDisableTiming) == cudaSuccess &&
           cudaEventCreateWithFlags(&ev_tc_done[0], cudaEventDisableTiming) == cudaSuccess &&
           cudaEventCreateWithFlags(&ev_tc_done[1], cudaEventDisableTiming) == cudaSuccess;
    }
  }

  if (ok) {
    ok = cudaMemsetAsync(hl.info, 0, sizeof(int), stream_panel) == cudaSuccess;
  }

  if (!ok) {
    cudaGetLastError();
    cleanup_ws();
    return false;
  }

  const cuComplex one = make_cuComplex(1.0f, 0.0f);
  const cuComplex zero = make_cuComplex(0.0f, 0.0f);
  std::vector<half_lu::LtAlgoCache> lt_cache_J(N_b);
  half_lu::HalfLU hl_panel = hl;
  hl_panel.stream = stream_panel;
  hl_panel.blas = blas_panel;

  auto run_panel = [&](int K, int slot) -> bool {
    const int k0 = K * nb;
    const int w = std::min(nb, n_L - k0);
    const int ld_K = slb.h_blk_ld[K];
    __half2 *blk_K = slb.S_LL_lower + slb.h_blk_off[K];
    cuComplex *d_Dinv_K = slb.d_Dinv_all + slb.h_Dinv_off[K];

    const size_t ww = static_cast<size_t>(w) * static_cast<size_t>(w);
    k_extract_sym_diag_f32<<<half_lu::blocks_for(ww), 256, 0, stream_panel>>>(w, ld_K, blk_K, d_Dk);
    if (!half_lu::rec_panel_bin(hl_panel, d_Dk, w, w, 0, w, k0)) return false;
    half_lu::k_abs_piv<<<(w + 255) / 256, 256, 0, stream_panel>>>(hl_panel.ppiv, d_piv, 0, w);
    k_set_eye_c32<<<half_lu::blocks_for(ww), 256, 0, stream_panel>>>(w, d_Dinv_K);
    half_lu::k_swap_rhs<<<(w + 127) / 128, 128, 0, stream_panel>>>(d_Dinv_K, w, w, d_piv, 0, w);

    cublasSetMathMode(blas_panel, CUBLAS_DEFAULT_MATH);
    if (cublasCtrsm(blas_panel, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_UNIT,
                    w, w, &one, d_Dk, w, d_Dinv_K, w) != CUBLAS_STATUS_SUCCESS ||
        cublasCtrsm(blas_panel, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT,
                    w, w, &one, d_Dk, w, d_Dinv_K, w) != CUBLAS_STATUS_SUCCESS) {
      return false;
    }

    const int mr = n_L - k0 - w;
    if (mr <= 0) return true;

    const int mr_pad = align8(mr);
    __half2 *blk_A21 = blk_K + w;
    const size_t mrw = static_cast<size_t>(mr) * static_cast<size_t>(w);
    k_extract_A21_and_bbigT<<<half_lu::blocks_for(mrw), 256, 0, stream_panel>>>(
        mr, w, ld_K, blk_A21, d_A21[slot], d_bbig_all[slot]);

    if (cublasGemmEx(blas_panel, CUBLAS_OP_N, CUBLAS_OP_N, mr, w, w, &one,
                     d_A21[slot], CUDA_C_32F, mr, d_Dinv_K, CUDA_C_32F, w, &zero,
                     d_L21[slot], CUDA_C_32F, mr,
                     CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
      return false;
    }

    const size_t mrpw = static_cast<size_t>(mr_pad) * static_cast<size_t>(w);
    k_store_L21_and_build_abig<<<half_lu::blocks_for(mrpw), 256, 0, stream_panel>>>(
        mr, mr_pad, w, ld_K, d_L21[slot], blk_A21, d_abig[slot]);
    return cudaGetLastError() == cudaSuccess;
  };

  auto run_trailing_J = [&](int K, int J, int slot) -> bool {
    const int k0 = K * nb;
    const int w = std::min(nb, n_L - k0);
    const int mr = n_L - k0 - w;
    const int mr_pad = align8(mr);
    const int c_J = J * nb;
    const int h_J = n_L - c_J;
    const int w_J = std::min(nb, h_J);
    const int off_J = c_J - (k0 + w);
    const __half *A_ptr = reinterpret_cast<const __half *>(d_abig[slot]) + 2 * static_cast<size_t>(off_J);
    const __half *B_ptr = d_bbig_all[slot] + 2 * static_cast<size_t>(w) * static_cast<size_t>(off_J);
    __half *C_ptr = reinterpret_cast<__half *>(slb.S_LL_lower + slb.h_blk_off[J]);
    return trailing_gemm_lt_mode(
        hl, lt_desc_16f, use_16f, 2 * h_J, w_J, 2 * w,
        A_ptr, 2 * mr_pad, B_ptr, 2 * w, C_ptr, 2 * slb.h_blk_ld[J], lt_cache_J[J]);
  };

  cublasSetStream(slb.blas, stream_tc);
  if (dual_stream) {
    if (!run_panel(0, 0) || cudaEventRecord(ev_panel_done[0], stream_panel) != cudaSuccess) {
      cleanup_ws();
      return false;
    }
    for (int K = 0; K < N_b; ++K) {
      const int slot = K & 1;
      const int nxt = (K + 1) & 1;
      if (cudaStreamWaitEvent(stream_tc, ev_panel_done[slot], 0) != cudaSuccess) {
        cleanup_ws();
        return false;
      }
      if (K + 1 >= N_b) break;

      // Step 1: Execute J = K+1 on stream_tc so panel K+1 data becomes ready first
      if (!run_trailing_J(K, K + 1, slot) || cudaEventRecord(ev_next_ready, stream_tc) != cudaSuccess) {
        cleanup_ws();
        return false;
      }

      // Step 2: Concurrently launch look-ahead panel K+1 on stream_panel (CUDA + TF32)
      if (cudaStreamWaitEvent(stream_panel, ev_next_ready, 0) != cudaSuccess ||
          (ev_tc_recorded[nxt] && cudaStreamWaitEvent(stream_panel, ev_tc_done[nxt], 0) != cudaSuccess) ||
          !run_panel(K + 1, nxt) ||
          cudaEventRecord(ev_panel_done[nxt], stream_panel) != cudaSuccess) {
        cleanup_ws();
        return false;
      }

      // Step 3: Concurrently sweep remaining trailing updates J >= K+2 on 17.44 TFLOP/s FP16-16F Tensor Cores
      for (int J = K + 2; J < N_b; ++J) {
        if (!run_trailing_J(K, J, slot)) {
          cleanup_ws();
          return false;
        }
      }
      if (cudaEventRecord(ev_tc_done[slot], stream_tc) != cudaSuccess) {
        cleanup_ws();
        return false;
      }
      ev_tc_recorded[slot] = true;
    }
  } else {
    for (int K = 0; K < N_b; ++K) {
      if (!run_panel(K, 0)) {
        cleanup_ws();
        return false;
      }
      for (int J = K + 1; J < N_b; ++J) {
        if (!run_trailing_J(K, J, 0)) {
          cleanup_ws();
          return false;
        }
      }
    }
  }

  cublasSetMathMode(slb.blas, CUBLAS_DEFAULT_MATH);
  int host_info = 0;
  const bool synced =
      cudaMemcpyAsync(&host_info, hl_panel.info, sizeof(int), cudaMemcpyDeviceToHost, stream_panel) == cudaSuccess &&
      cudaStreamSynchronize(stream_panel) == cudaSuccess &&
      cudaStreamSynchronize(stream_tc) == cudaSuccess;
  cleanup_ws();
  return synced && host_info == 0;
}

// Forward L, diagonal D^{-1}, and backward L^T solve for dev_XL (n_L x nrhs, FP32 in-place).
inline bool solve_sym_lblock(SymLBlockLU &slb, cuComplex *dev_XL, int nrhs) {
  const int n_L = slb.n_L;
  const int nb = slb.nb;
  const int N_b = slb.N_b;
  cudaStream_t stream = slb.stream;
  cublasSetStream(slb.blas, stream);
  cublasSetMathMode(slb.blas, CUBLAS_DEFAULT_MATH);

  const int max_mr = std::max(0, n_L - nb);
  cuComplex *d_yk = nullptr, *d_tile_solve = nullptr;
  auto free_solve_ws = [&]() {
    if (d_tile_solve) cudaFree(d_tile_solve);
    if (d_yk) cudaFree(d_yk);
  };
  if (cudaMalloc(reinterpret_cast<void **>(&d_yk),
                 static_cast<size_t>(nb) * static_cast<size_t>(nrhs) * sizeof(cuComplex)) != cudaSuccess)
    return false;
  if (max_mr > 0 &&
      cudaMalloc(reinterpret_cast<void **>(&d_tile_solve),
                 static_cast<size_t>(max_mr) * static_cast<size_t>(nb) * sizeof(cuComplex)) != cudaSuccess) {
    free_solve_ws();
    return false;
  }

  const cuComplex one = make_cuComplex(1.0f, 0.0f);
  const cuComplex mone = make_cuComplex(-1.0f, 0.0f);
  const cuComplex zero = make_cuComplex(0.0f, 0.0f);

  // 1. Forward substitution: L * Y = B_L
  for (int K = 0; K < N_b - 1; ++K) {
    const int k0 = K * nb;
    const int w = std::min(nb, n_L - k0);
    const int mr = n_L - k0 - w;
    if (mr <= 0) continue;
    const int ld_K = slb.h_blk_ld[K];
    const __half2 *blk_A21 = slb.S_LL_lower + slb.h_blk_off[K] + w;
    const size_t mrw = static_cast<size_t>(mr) * static_cast<size_t>(w);
    k_h2f_L21<<<half_lu::blocks_for(mrw), 256, 0, stream>>>(mr, w, ld_K, blk_A21, d_tile_solve);
    if (cublasGemmEx(slb.blas, CUBLAS_OP_N, CUBLAS_OP_N, mr, nrhs, w, &mone,
                     d_tile_solve, CUDA_C_32F, mr,
                     dev_XL + k0, CUDA_C_32F, n_L, &one,
                     dev_XL + k0 + w, CUDA_C_32F, n_L,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
      free_solve_ws();
      return false;
    }
  }

  // 2. Block diagonal multiply: Z_K = D_K^{-1} * Y_K
  for (int K = 0; K < N_b; ++K) {
    const int k0 = K * nb;
    const int w = std::min(nb, n_L - k0);
    const cuComplex *d_Dinv_K = slb.d_Dinv_all + slb.h_Dinv_off[K];
    if (cudaMemcpy2DAsync(d_yk, static_cast<size_t>(w) * sizeof(cuComplex),
                          dev_XL + k0, static_cast<size_t>(n_L) * sizeof(cuComplex),
                          static_cast<size_t>(w) * sizeof(cuComplex), static_cast<size_t>(nrhs),
                          cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
      free_solve_ws();
      return false;
    }
    if (cublasGemmEx(slb.blas, CUBLAS_OP_N, CUBLAS_OP_N, w, nrhs, w, &one,
                     d_Dinv_K, CUDA_C_32F, w, d_yk, CUDA_C_32F, w, &zero,
                     dev_XL + k0, CUDA_C_32F, n_L,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
      free_solve_ws();
      return false;
    }
  }

  // 3. Backward substitution: L^T * X_L = Z  (UNCONJUGATED transpose CUBLAS_OP_T!)
  for (int K = N_b - 2; K >= 0; --K) {
    const int k0 = K * nb;
    const int w = std::min(nb, n_L - k0);
    const int mr = n_L - k0 - w;
    if (mr <= 0) continue;
    const int ld_K = slb.h_blk_ld[K];
    const __half2 *blk_A21 = slb.S_LL_lower + slb.h_blk_off[K] + w;
    const size_t mrw = static_cast<size_t>(mr) * static_cast<size_t>(w);
    k_h2f_L21<<<half_lu::blocks_for(mrw), 256, 0, stream>>>(mr, w, ld_K, blk_A21, d_tile_solve);
    if (cublasGemmEx(slb.blas, CUBLAS_OP_T, CUBLAS_OP_N, w, nrhs, mr, &mone,
                     d_tile_solve, CUDA_C_32F, mr,
                     dev_XL + k0 + w, CUDA_C_32F, n_L, &one,
                     dev_XL + k0, CUDA_C_32F, n_L,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
      free_solve_ws();
      return false;
    }
  }

  const cudaError_t sync_err = cudaStreamSynchronize(stream);
  free_solve_ws();
  return sync_err == cudaSuccess;
}

// INT8 back-substitution: dev_XH = -M_HL_tilde * dev_XL (caller adds B_H_tilde).
// Automatically uploads full M_HL_i8 if it fits after release_factor_bufs(), or streams in column chunks.
inline bool backsub_XH(SymLBlockLU &slb, const cuComplex *dev_XL, cuComplex *dev_XH, int nrhs) {
  if (slb.n_H <= 0) return true;
  const int grid = (slb.n_H + 127) / 128;

  if (slb.schur_mode != SYM_SCHUR_INT8_1) {
    if (!slb.M_HL_q16 && slb.h_M_HL_q16) {
      size_t free_b = 0, total_b = 0;
      cudaMemGetInfo(&free_b, &total_b);
      if (slb.m_hl_bytes + (64ULL << 20) <= free_b) {
        if (cudaMalloc(reinterpret_cast<void **>(&slb.M_HL_q16), slb.m_hl_bytes) != cudaSuccess)
          return false;
        if (cudaMemcpyAsync(slb.M_HL_q16, slb.h_M_HL_q16, slb.m_hl_bytes,
                            cudaMemcpyHostToDevice, slb.stream) != cudaSuccess)
          return false;
      } else {
        const int chunk_cols = 2048;
        int16_t *d_chunk = nullptr;
        if (cudaMalloc(reinterpret_cast<void **>(&d_chunk),
                       static_cast<size_t>(chunk_cols) * static_cast<size_t>(slb.K_pad) * sizeof(int16_t)) != cudaSuccess)
          return false;
        for (int c0 = 0; c0 < slb.n_L; c0 += chunk_cols) {
          const int jc = std::min(chunk_cols, slb.n_L - c0);
          if (cudaMemcpyAsync(d_chunk,
                              slb.h_M_HL_q16 + static_cast<size_t>(c0) * static_cast<size_t>(slb.K_pad),
                              static_cast<size_t>(jc) * static_cast<size_t>(slb.K_pad) * sizeof(int16_t),
                              cudaMemcpyHostToDevice, slb.stream) != cudaSuccess) {
            cudaFree(d_chunk);
            return false;
          }
          const int accum = (c0 > 0) ? 1 : 0;
          for (int r0 = 0; r0 < nrhs; r0 += 16) {
            const int rchunk = std::min(16, nrhs - r0);
            k_backsub_sym_XH_q16<<<grid, 128, 0, slb.stream>>>(
                slb.n_H, slb.n_L, c0, jc, slb.K_pad, rchunk, r0, accum,
                d_chunk, slb.d_scale_HL, dev_XL, dev_XH);
            if (cudaGetLastError() != cudaSuccess) {
              cudaFree(d_chunk);
              return false;
            }
          }
        }
        const bool ok = cudaStreamSynchronize(slb.stream) == cudaSuccess;
        cudaFree(d_chunk);
        return ok;
      }
    }
    for (int r0 = 0; r0 < nrhs; r0 += 16) {
      const int rchunk = std::min(16, nrhs - r0);
      k_backsub_sym_XH_q16<<<grid, 128, 0, slb.stream>>>(
          slb.n_H, slb.n_L, 0, slb.n_L, slb.K_pad, rchunk, r0, 0,
          slb.M_HL_q16, slb.d_scale_HL, dev_XL, dev_XH);
      if (cudaGetLastError() != cudaSuccess) return false;
    }
    return cudaStreamSynchronize(slb.stream) == cudaSuccess;
  }

  if (!slb.M_HL_i8 && slb.h_M_HL_i8) {
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    if (slb.m_hl_bytes + (64ULL << 20) <= free_b) {
      if (cudaMalloc(reinterpret_cast<void **>(&slb.M_HL_i8), slb.m_hl_bytes) != cudaSuccess)
        return false;
      if (cudaMemcpyAsync(slb.M_HL_i8, slb.h_M_HL_i8, slb.m_hl_bytes,
                          cudaMemcpyHostToDevice, slb.stream) != cudaSuccess)
        return false;
    } else {
      const int chunk_cols = 4096;
      int8_t *d_chunk = nullptr;
      if (cudaMalloc(reinterpret_cast<void **>(&d_chunk),
                     static_cast<size_t>(chunk_cols) * static_cast<size_t>(slb.K_pad)) != cudaSuccess)
        return false;
      for (int c0 = 0; c0 < slb.n_L; c0 += chunk_cols) {
        const int jc = std::min(chunk_cols, slb.n_L - c0);
        if (cudaMemcpyAsync(d_chunk,
                            slb.h_M_HL_i8 + static_cast<size_t>(c0) * static_cast<size_t>(slb.K_pad),
                            static_cast<size_t>(jc) * static_cast<size_t>(slb.K_pad),
                            cudaMemcpyHostToDevice, slb.stream) != cudaSuccess) {
          cudaFree(d_chunk);
          return false;
        }
        const int accum = (c0 > 0) ? 1 : 0;
        for (int r0 = 0; r0 < nrhs; r0 += 16) {
          const int rchunk = std::min(16, nrhs - r0);
          k_backsub_sym_XH<<<grid, 128, 0, slb.stream>>>(
              slb.n_H, slb.n_L, c0, jc, slb.K_pad, rchunk, r0, accum,
              d_chunk, slb.d_scale_HL, dev_XL, dev_XH);
          if (cudaGetLastError() != cudaSuccess) {
            cudaFree(d_chunk);
            return false;
          }
        }
      }
      const bool ok = cudaStreamSynchronize(slb.stream) == cudaSuccess;
      cudaFree(d_chunk);
      return ok;
    }
  }

  for (int r0 = 0; r0 < nrhs; r0 += 16) {
    const int rchunk = std::min(16, nrhs - r0);
    k_backsub_sym_XH<<<grid, 128, 0, slb.stream>>>(
        slb.n_H, slb.n_L, 0, slb.n_L, slb.K_pad, rchunk, r0, 0,
        slb.M_HL_i8, slb.d_scale_HL, dev_XL, dev_XH);
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  return cudaStreamSynchronize(slb.stream) == cudaSuccess;
}

}  // namespace sym_lblock_lu
