#include "phagen_gpu_api.h"

extern "C" {

int phagen_gpu_is_built(void) {
    return 0;
}

int phagen_gpu_has_fast_fp64(void) {
    return 0;
}

size_t phagen_gpu_get_last_vram_bytes(void) {
    return 0;
}

int phagen_gpu_device_available(size_t *free_bytes, size_t *total_bytes) {
    if (free_bytes) {
        *free_bytes = 0;
    }
    if (total_bytes) {
        *total_bytes = 0;
    }
    return 0;
}

int phagen_gpu_molpot(
    int /*n_species*/,
    const double * /*sp_rad*/,
    const double * /*sp_rv*/,
    const double * /*sp_ro*/,
    const double * /*sp_snlo_rv*/,
    const double * /*sp_snlo_roq*/,
    int /*n_centers*/,
    const int * /*center_sp*/,
    const int * /*center_imax*/,
    const double * /*center_tail_slope*/,
    const int * /*center_nbr_off*/,
    const int * /*center_z1_end*/,
    const int * /*nbr_sp*/,
    const double * /*nbr_dist*/,
    const int * /*nbr_mult*/,
    double * /*out_zpalph*/,
    double * /*out_rototl*/,
    size_t /*vram_limit_bytes*/,
    int /*precision_mode*/) {
    return -1;
}

int phagen_gpu_molpot_grid(
    int /*n_species*/,
    const double * /*sp_rad*/,
    const double * /*sp_rv*/,
    const double * /*sp_ro*/,
    const double * /*sp_snlo_rv*/,
    const double * /*sp_snlo_roq*/,
    const double * /*sp_r_z1_cut*/,
    const double * /*sp_rad437*/,
    const double * /*sp_rad439*/,
    const double * /*sp_crv*/,
    int /*n_atoms*/,
    const double * /*gx*/,
    const double * /*gy*/,
    const double * /*gz*/,
    const int * /*gsp*/,
    const int * /*gorig*/,
    const double * /*gcrv*/,
    int /*n_cells*/,
    const PhagenGridCell * /*cells*/,
    int /*n_macro*/,
    const PhagenGridMacroCell * /*macro_cells*/,
    int /*n_macro_children*/,
    const int * /*macro_child_ids*/,
    double /*cl_minx*/,
    double /*cl_maxx*/,
    double /*cl_miny*/,
    double /*cl_maxy*/,
    double /*cl_minz*/,
    double /*cl_maxz*/,
    int /*n_envs*/,
    const int * /*env_rep*/,
    const int * /*env_sp*/,
    const int * /*env_imax*/,
    const double * /*env_pos_x*/,
    const double * /*env_pos_y*/,
    const double * /*env_pos_z*/,
    const double * /*env_rlim*/,
    const double * /*env_rmax_a*/,
    double * /*out_zpalph*/,
    double * /*out_rototl*/,
    size_t /*vram_limit_bytes*/,
    int /*precision_mode*/,
    double * /*out_csr_ms*/) {
    return -1;
}

int phagen_gpu_continuum(
    int /*rel_mode*/,
    int /*n_energies*/,
    const double * /*e_ryd*/,
    const double * /*ek_complex*/,
    int /*n_centers*/,
    int /*rx_stride*/,
    double /*alpha*/,
    double /*beta*/,
    const int * /*center_z*/,
    const double * /*center_rs*/,
    const double * /*center_hx*/,
    const int * /*center_kmx*/,
    const int * /*center_kplx*/,
    const double * /*center_rx*/,
    const int * /*lmax_ie_ia*/,
    int /*max_lmax*/,
    const double * /*vx*/,
    const double * /*vxr*/,
    const double * /*bx*/,
    const double * /*vxso*/,
    double * /*out_tmat_p*/,
    double * /*out_tmat_a*/,
    size_t /*vram_limit_bytes*/,
    int /*precision_mode*/) {
    return -1;
}

void phagen_gpu_session_begin(size_t /*vram_limit_bytes*/) {}

void phagen_gpu_session_end(void) {}

int phagen_gpu_vxc_llmesh_vrel_continuum(
    int /*rel_mode*/,
    int /*n_species*/,
    const double * /*sp_rad*/,
    int /*n_envs*/,
    const int * /*env_sp*/,
    const int * /*env_z*/,
    const int * /*env_kmax_max*/,
    const double * /*vcoul_env*/,
    const double * /*rs_vxc_env*/,
    int /*irho*/,
    int /*imvhl*/,
    int /*nedhlp*/,
    double /*gamma*/,
    double /*vcons*/,
    double /*eftr*/,
    double /*rsint*/,
    int /*n_centers*/,
    const int * /*center_sp*/,
    const int * /*center_env*/,
    const int * /*center_z*/,
    const int * /*kmax_hs*/,
    const double * /*rs_mt*/,
    const int * /*kmx_ll*/,
    const int * /*kplx_ll*/,
    const double * /*hx_ll*/,
    int /*rx_stride*/,
    double /*alpha*/,
    double /*beta*/,
    int /*n_energies*/,
    const double * /*e_ryd*/,
    const int * /*lmax_ie_ia*/,
    int /*max_lmax*/,
    int /*need_abs_pot*/,
    double * /*out_ev_re*/,
    double * /*out_ek_complex*/,
    double * /*out_tmat_p*/,
    double * /*out_tmat_a*/,
    double * /*out_abs_rx*/,
    double * /*out_abs_v_main*/,
    double * /*out_abs_bx*/,
    double * /*out_abs_vxso*/,
    size_t /*vram_limit_bytes*/,
    int /*precision_mode*/) {
    return -1;
}

}  // extern "C"
