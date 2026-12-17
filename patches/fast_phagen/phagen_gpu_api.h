#ifndef PHAGEN_GPU_API_H
#define PHAGEN_GPU_API_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Execution precision modes for PHAGEN fast CPU and CUDA pipelines:
 *   0 = double ('double'): 100% FP64 reference accuracy
 *   1 = mixed  ('mixed') : mixed FP64/FP32 (< 1e-5 default parity)
 *   2 = single ('single'): FP32 compute path bypassing 1:64 Ampere FP64 bottleneck */
enum {
    PHAGEN_PRECISION_DOUBLE = 0,
    PHAGEN_PRECISION_MIXED  = 1,
    PHAGEN_PRECISION_SINGLE = 2
};

/* Returns 1 if compiled with CUDA support, 0 for CPU-only stub build. */
int phagen_gpu_is_built(void);

/* Returns 1 if at least one CUDA device is usable and queries free/total VRAM.
 * Returns 0 on failure (must clear any sticky CUDA error if no GPU exists).
 * free_bytes and total_bytes may be NULL. */
int phagen_gpu_device_available(size_t *free_bytes, size_t *total_bytes);

/* GPU Mattheiss overlapped Coulomb potential & charge density (MOLPOT).
 * Evaluates all physical prototype centers c = 0 .. n_centers-1 (outer sphere
 * is handled separately on CPU).
 *
 * Species radial tables have stride 441 (0-based indices j = 0 .. 440):
 *   sp_rad      [n_species * 441] : radial mesh R(j, sp) in Bohr (R[0] = 0.0)
 *   sp_rv       [n_species * 441] : isolated-atom R * V_coulomb(R)
 *   sp_ro       [n_species * 441] : isolated-atom 4 * pi * R^2 * rho(R)
 *   sp_snlo_rv  [n_species * 441] : MINTEGR(sp_rv, sp_rad)
 *   sp_snlo_roq [n_species * 441] : MINTEGR(sp_ro / sp_rad, sp_rad)
 *
 * Per-center CSR neighbor shells (sorted so Zone 1 precedes Zone 3):
 *   center_sp         [n_centers]     : species index in [0, n_species)
 *   center_imax       [n_centers]     : point count IMAX in [1, 441] (j = 0..imax-1)
 *   center_tail_slope [n_centers]     : Zone-2 scalar sum_{b in Z2}(mult * C_rv / d)
 *   center_nbr_off    [n_centers + 1] : CSR start/end offset in nbr_* arrays
 *   center_z1_end     [n_centers]     : end offset of Zone-1 shells for center c
 *                                       (center_nbr_off[c] <= z1_end <= center_nbr_off[c+1]).
 *                                       [off, z1_end) evaluates ALPHA0 on both snlo_rv
 *                                       and snlo_roq; [z1_end, off_next) evaluates
 *                                       ALPHA0 on snlo_rv only (Zone 3, alpha_ro == 0).
 *   nbr_sp            [nnbr_total]    : neighbor species index in [0, n_species)
 *   nbr_dist          [nnbr_total]    : neighbor distance d in Bohr (> 1e-5)
 *   nbr_mult          [nnbr_total]    : shell multiplicity NA(i, c)
 *
 * MINTERP 0-based boundaries matching phagen_scf.f bit-for-bit:
 *   x < rad[1] -> 0.0; x == rad[1] -> zint[1];
 *   x > rad[439] -> zint[440]; x == rad[439] -> zint[439];
 *   else idx = max j in [1..438] with rad[j] <= x; if x == rad[idx] -> zint[idx];
 *   if idx >= 40 && (idx % 40) == 0 (ISCALE==0):
 *     nodes [idx-2, idx, idx+1, idx+2], H = rad[idx+1]-rad[idx], p = (x-rad[idx])/H
 *   else if (idx % 40) == 39 && idx < 439 (ISCALE==1):
 *     nodes [idx-3, idx-1, idx+1, idx+2], H = rad[idx+2]-rad[idx+1], p = (x-rad[idx-1])/H
 *   else:
 *     nodes [idx-1, idx, idx+1, idx+2], H = rad[idx+1]-rad[idx], p = (x-rad[idx])/H
 *   4-pt Lagrange weights:
 *     c0 = -p*(p-1)*(p-2)/6, c1 = (p*p-1)*(p-2)/2,
 *     c2 = -p*(p+1)*(p-2)/2, c3 = p*(p*p-1)/6.
 *
 * Accumulation per center c:
 *   j = 0:
 *     out_zpalph[c*441 + 0] = sp_rv[sp_a*441 + 0]
 *     out_rototl[c*441 + 0] = sp_ro[sp_a*441 + 0]
 *   j = 1 .. imax-1:
 *     out_zpalph[c*441 + j] = sum_alpha_rv + center_tail_slope[c] * r_j + sp_rv[sp_a*441 + j]
 *     out_rototl[c*441 + j] = sum_alpha_roq * r_j + sp_ro[sp_a*441 + j]
 *
 * vram_limit_bytes: 0 = auto (85% of free VRAM).
 * Returns 0 on success, non-zero on error/OOM (caller falls back to CPU).
 */
int phagen_gpu_molpot(
    int n_species,
    const double *sp_rad,
    const double *sp_rv,
    const double *sp_ro,
    const double *sp_snlo_rv,
    const double *sp_snlo_roq,
    int n_centers,
    const int *center_sp,
    const int *center_imax,
    const double *center_tail_slope,
    const int *center_nbr_off,
    const int *center_z1_end,
    const int *nbr_sp,
    const double *nbr_dist,
    const int *nbr_mult,
    double *out_zpalph,
    double *out_rototl,
    size_t vram_limit_bytes,
    int precision_mode);

/* POD grid descriptors mirroring SpatialGrid::Cell / MacroCell for Hunt #10 GPU 2-pass CSR. */
struct PhagenGridCell {
    int start;
    int end;
    int has_nonzero_crv;
    int _pad;
    double minx, maxx, miny, maxy, minz, maxz;
    double q_sum, q_abs, cx, cy, cz, rho;
    double px, py, pz, mxx, mxy, mxz, myy, myz, mzz, tr_m;
};

struct PhagenGridMacroCell {
    int child_off;
    int child_cnt;
    int has_nonzero_crv;
    int _pad;
    double minx, maxx, miny, maxy, minz, maxz;
    double q_sum, q_abs, cx, cy, cz, rho;
    double px, py, pz, mxx, mxy, mxz, myy, myz, mzz, tr_m;
};

/* Fused GPU 2-pass CSR neighbor-list builder + MOLPOT evaluator (skip_sort / mult=1 environments).
 * Builds Zone-1 and Zone-3 neighbor shells directly in device VRAM in bounded chunks,
 * accumulates exact Zone-2 multipole/direct tails, and runs kernel_molpot_* without
 * host CSR allocation or H2D neighbor-list transfer.
 * out_csr_ms (optional, may be NULL): if non-NULL, records GPU CSR time (ms).
 * Returns 0 on success, non-zero on error/OOM (caller falls back to CPU CSR). */
int phagen_gpu_molpot_grid(
    int n_species,
    const double *sp_rad,
    const double *sp_rv,
    const double *sp_ro,
    const double *sp_snlo_rv,
    const double *sp_snlo_roq,
    const double *sp_r_z1_cut,
    const double *sp_rad437,
    const double *sp_rad439,
    const double *sp_crv,
    int n_atoms,
    const double *gx,
    const double *gy,
    const double *gz,
    const int *gsp,
    const int *gorig,
    const double *gcrv,
    int n_cells,
    const PhagenGridCell *cells,
    int n_macro,
    const PhagenGridMacroCell *macro_cells,
    int n_macro_children,
    const int *macro_child_ids,
    double cl_minx,
    double cl_maxx,
    double cl_miny,
    double cl_maxy,
    double cl_minz,
    double cl_maxz,
    int n_envs,
    const int *env_rep,
    const int *env_sp,
    const int *env_imax,
    const double *env_pos_x,
    const double *env_pos_y,
    const double *env_pos_z,
    const double *env_rlim,
    const double *env_rmax_a,
    double *out_zpalph,
    double *out_rototl,
    size_t vram_limit_bytes,
    int precision_mode,
    double *out_csr_ms);

/* GPU log-linear continuum radial integration + spherical Bessel/Hankel t-matrix
 * matching (SMTXLLM + PGENLL1M + CSBF + CSHF2).
 *
 * rel_mode: 0 = 'nr' (non-relativistic, 1 channel, uses vx)
 *           1 = 'sr' (scalar-relativistic, 1 channel, uses vxr, bx)
 *           2 = 'so' (spin-orbit, 2 channels, uses vxr, bx, vxso)
 *
 * Complex arrays use interleaved (real, imag) double pairs (std::complex<double> /
 * CUDA double2 layout), so N complex numbers require 2 * N doubles.
 *
 * Energy inputs:
 *   n_energies : number of energy points in this call
 *   e_ryd      : [n_energies] real kinetic energy E in Rydberg (with 0.0 -> 1.0e-8)
 *   ek_complex : [2 * n_energies] complex wavevector xe = sqrt(E - V_con) in Bohr^-1
 *
 * Per-center inputs (n_centers physical prototypes, ia = 0 .. n_centers-1):
 *   rx_stride   : mesh stride (>= max center_kmx, typically <= 1600)
 *   alpha, beta : log-linear mesh parameters (0.5, 1.0 in phagen_scf.f)
 *   center_z    : [n_centers] integer atomic number Z (0 for empty spheres)
 *   center_rs   : [n_centers] muffin-tin radius RS in Bohr
 *   center_hx   : [n_centers] log-linear mesh step HX
 *   center_kmx  : [n_centers] log-linear mesh point count KMX (<= rx_stride)
 *   center_kplx : [n_centers] 0-based index of RS in center_rx (KMX - 4;
 *                 7-point Lagrangian interpolation stencil covers [kplx-3 .. kplx+3])
 *   center_rx   : [n_centers * rx_stride] log-linear radial mesh R in Bohr
 *   lmax_ie_ia  : [n_energies * n_centers] max angular momentum l (inclusive:
 *                 channels l = 0 .. lmax_ie_ia[ie * n_centers + ia])
 *   max_lmax    : max value in lmax_ie_ia (output l stride is l_stride = max_lmax + 1)
 *
 * Potential inputs on log-linear mesh, layout [ie][ia][i] with stride rx_stride
 * complex pairs (2 * n_energies * n_centers * rx_stride doubles):
 *   vx   : used when rel_mode == 0 (may be NULL otherwise)
 *   vxr  : used when rel_mode == 1 or 2 (may be NULL when rel_mode == 0)
 *   bx   : used when rel_mode == 1 or 2 (may be NULL when rel_mode == 0)
 *   vxso : used when rel_mode == 2 (may be NULL otherwise)
 *
 * Channel equations matching phagen_scf.f (FSC = 7.29735e-3, FSCS4 = 1.331283e-5):
 *   nr (rel_mode=0): V(i) = vx(i), b(i) = 1.0 (constant cancels in dps/ps),
 *                    expr = l + 1
 *   sr (rel_mode=1): V(i) = vxr(i), b(i) = bx(i),
 *                    expr = 0.5 + sqrt(l*(l+1) + 1.0 - (fsc*Z)^2)
 *   so (rel_mode=2):
 *     chan 0 (p, j=l+1/2): V(i) = vxr(i) + l*vxso(i), b(i) = bx(i),
 *                          expr = 0.5 + sqrt((l+1)^2 - (fsc*Z)^2)
 *     chan 1 (a, j=l-1/2, l>=1 only; l==0 outputs 0+0i):
 *                          V(i) = vxr(i) - (l+1)*vxso(i), b(i) = bx(i),
 *                          expr = 0.5 + sqrt(l^2 - (fsc*Z)^2)
 *
 * Outputs, layout [ie][ia][l] with l_stride = max_lmax + 1 complex pairs
 * (2 * n_energies * n_centers * (max_lmax + 1) doubles; slots with l > lmax_ie_ia
 * are zeroed):
 *   out_tmat_p : primary channel t_l (nr: atmnr; sr: atmsr; so: atmsop)
 *   out_tmat_a : second so channel (atmsoa; may be NULL when rel_mode != 2)
 *
 * vram_limit_bytes: 0 = auto (85% of free VRAM). Batch energies internally so
 * peak VRAM stays within vram_limit_bytes.
 * Returns 0 on success, non-zero on error/OOM (caller falls back to CPU).
 */
int phagen_gpu_continuum(
    int rel_mode,
    int n_energies,
    const double *e_ryd,
    const double *ek_complex,
    int n_centers,
    int rx_stride,
    double alpha,
    double beta,
    const int *center_z,
    const double *center_rs,
    const double *center_hx,
    const int *center_kmx,
    const int *center_kplx,
    const double *center_rx,
    const int *lmax_ie_ia,
    int max_lmax,
    const double *vx,
    const double *vxr,
    const double *bx,
    const double *vxso,
    double *out_tmat_p,
    double *out_tmat_a,
    size_t vram_limit_bytes,
    int precision_mode);

/* Session lifecycle for persistent GPU arena/stream reuse without holding
 * huge (>64 MB) VRAM across subsequent SPEC runs. */
void phagen_gpu_session_begin(size_t vram_limit_bytes);
void phagen_gpu_session_end(void);
int phagen_gpu_has_fast_fp64(void);
size_t phagen_gpu_get_last_vram_bytes(void);

/* Fused device-resident GPU pipeline for Steps 7 & 8:
 *   llmesh (rx_all) -> vxc (all 5 XC modes) -> vrel -> bessel/hankel -> continuum
 * Eliminates ~315 MB H2D transfer on large disordered clusters while keeping
 * exact <1e-12 CPU-vs-GPU parity on small (nb_e * n_envs <= 64) workloads.
 *
 * Returns 0 on success, non-zero on error/OOM (caller falls back to CPU). */
int phagen_gpu_vxc_llmesh_vrel_continuum(
    int rel_mode,
    int n_species,
    const double *sp_rad,
    int n_envs,
    const int *env_sp,
    const int *env_z,
    const int *env_kmax_max,
    const double *vcoul_env,
    const double *rs_vxc_env,
    int irho,
    int imvhl,
    int nedhlp,
    double gamma,
    double vcons,
    double eftr,
    double rsint,
    int n_centers,
    const int *center_sp,
    const int *center_env,
    const int *center_z,
    const int *kmax_hs,
    const double *rs_mt,
    const int *kmx_ll,
    const int *kplx_ll,
    const double *hx_ll,
    int rx_stride,
    double alpha,
    double beta,
    int n_energies,
    const double *e_ryd,
    const int *lmax_ie_ia,
    int max_lmax,
    int need_abs_pot,
    double *out_ev_re,
    double *out_ek_complex,
    double *out_tmat_p,
    double *out_tmat_a,
    double *out_abs_rx,
    double *out_abs_v_main,
    double *out_abs_bx,
    double *out_abs_vxso,
    size_t vram_limit_bytes,
    int precision_mode);

/* Telemetry from the most recent PHAGEN invocation (always exported by phagen_fast.cpp). */
void phagen_get_last_stats(
    int *out_backend_used,      /* 0=legacy_fortran, 1=cpu, 2=gpu, 3=hybrid */
    int *out_precision_used,    /* 0=double, 1=mixed, 2=single */
    int *out_molpot_gpu_envs,
    int *out_molpot_cpu_envs,
    int *out_cont_gpu_units,
    int *out_cont_cpu_units);
size_t phagen_get_last_vram_bytes(void);

/* Builds self-certifying 64-panel degree-7 Chebyshev table (with 1-level 8x refinement on up to
 * 4 uncertified plasmon panels) for dimensionless HL self-energy. Exported by phagen_fast.cpp. */
void phagen_build_hl_cheb_table(
    double rs_min,
    double rs_max,
    double eken,
    double a_hl,
    double *out_coeffs,         /* [64 * 8] */
    unsigned char *out_panel_ok,/* [64]: 0=miss, 1=coarse ok, >=2=fine slot (status-2) */
    double *out_fine_coeffs,    /* [4 * 8 * 8] */
    unsigned char *out_fine_ok  /* [4 * 8] */
);
int phagen_vxc_cheb_enabled(void);
int phagen_vxc_cheb_should_use(int local_n_envs);
int phagen_molpot_cheb_enabled(void);
int phagen_molpot_z3_enabled(void);
int phagen_vxc_compact_enabled(void);
void phagen_host_eval_vxc_misses(
    int n_tasks,
    int n_envs,
    const int *tasks,
    const int *env_sp,
    const double *sp_rad,
    const double *vcoul_env,
    const double *rs_vxc_env,
    const double *eken_arr,
    int imvhl,
    int nedhlp,
    double gamma_val,
    double a_hl,
    double sqr3,
    double *out_re_im);

#ifdef __cplusplus
}
#endif

#endif /* PHAGEN_GPU_API_H */
