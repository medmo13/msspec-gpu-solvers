/* MSSPEC V2 GPU solver: FP32 matrix on the device with FP32 LU by cuSOLVER or
 * MAGMA 2.9, uniform FP16-storage blocked LU (half_lu.cuh), angular-momentum-
 * partitioned 2x2 block FP16/INT8 dense LU (lblock_lu.cuh), and (for *_refined
 * methods) resident FP64 iterative refinement.
 *
 * Methods (value of MSSPEC_V2_GPU_METHOD):
 *   cusolver_refined     FP32 LU, then FP64 residual refinement on the GPU
 *   cusolver_unrefined   FP32 LU only, result cast to FP64
 *   magma_refined        as cusolver_refined, LU by magma_cgetrf_gpu / magma_cgetrs_gpu
 *   magma_unrefined      as cusolver_unrefined, LU by MAGMA
 *   fp16_lu_refined      uniform FP16-storage LU (4 n^2 bytes) + FP64 refinement (< 0.001%)
 *                        (backward-compatible alias: own_refined)
 *   fp16_lu              uniform FP16-storage LU (4 n^2 bytes) without refinement
 *                        (backward-compatible alias: own_unrefined)
 *   lblock_fp16_int8     l-partitioned 2x2 block FP16/INT8 dense LU without refinement
 *                        (default MSSPEC_V2_LBLOCK_TAU=2.5e-2; never refined)
 *   magma_host_refined   FP32 matrix in pinned host memory (8 n^2 bytes), LU by MAGMA magma_cgetrf
 *                        (CPU interface, hybrid), solve by LAPACK cgetrs_ on the host, then refinement
 *   magma_host_unrefined as magma_host_refined, without refinement
 * Any other value is refused by msspec_v2_gpu_begin_ (exit code 3).
 *
 * Entry points, called from V2_GPU_INV_MAT (v2_gpu_inv_mat.f). Arguments are
 * passed by reference. The method string has a trailing hidden size_t length.
 *   msspec_v2_gpu_begin_    row descriptors, Gaunt cache; allocates the n x n device matrix
 *   msspec_v2_gpu_column_   pair functions of one column atom; assembles its columns on the device
 *   msspec_v2_gpu_solve_    Cgetrf, Cgetrs, optional refinement; FP64 solution out
 *
 * The n x n matrix is never built on the host and never copied host to device.
 * The small per-pair data (YPAIR, HPAIR, ATTPAIR), the descriptors and the
 * Gaunt cache are prepared on the host in Fortran, as in V1, and uploaded.
 * The refinement residual regenerates each column tile on the device from the
 * pair data kept from column time, as in V1 ped_assembly.cu.
 *
 * Early start: a constructor (run when the library is loaded) starts a pthread
 * that sets the device and creates the stream and the cuBLAS and cuSOLVER
 * handles, when MSSPEC_V2_GPU_METHOD names a known method. begin joins it and
 * reports the wait as init_wait_s.
 *
 * Switches for the ladder (own_* only where stated):
 *   MSSPEC_V2_EARLY_START=0  no early start thread; GPU init happens in begin (init_wait_s).
 *   MSSPEC_V2_GPU_BUILD=0    MS is built on the CPU by the Fortran stock loop (FP64) and
 *                            uploaded by msspec_v2_gpu_upload_ (FP32 copy, FP16 storage).
 *                            own_unrefined only; the *_refined methods exit 3 with
 *                            cpu_build_refined_unsupported, the other methods with cpu_build_own_only.
 *   The proof line ends with gpu_build=, early_start= and copy_s= (host to device copy time).
 *
 * No CPU fallback. Any failure prints one line
 *   MSSPEC_V2_GPU_FAILED <reason> method=<m> n=<n>
 * and exits with code 3. Each solve prints one proof line
 *   MSSPEC_V2_GPU method=<m> n=<n> nrhs=<k> init_wait_s=<> build_s=<> lu_s=<> refine_iters=<> refine_s=<>
 */
#include <cuComplex.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <cusolverDn.h>
#ifndef MSSPEC_NO_MAGMA
#include <magma_v2.h>
#endif

#include "half_lu.cuh"
#include "lblock_lu.cuh"
#include "sym_lblock_lu.cuh"

#include <math.h>
#include <pthread.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define V2_TOLERANCE 1.0e-14
#define V2_MAX_CORRECTIONS 5
#define V2_CHECK(call, what)                                  \
  do {                                                        \
    cudaError_t v2_status_ = (call);                          \
    if (v2_status_ != cudaSuccess)                            \
      v2_fail_cuda((what), v2_status_, v2_n);                 \
  } while (0)

enum { V2_NONE = 0, V2_REFINED = 1, V2_UNREFINED = 2,
       V2_MAGMA_REFINED = 3, V2_MAGMA_UNREFINED = 4,
       V2_FP16_LU_REFINED = 5, V2_FP16_LU = 6,
       V2_MAGMA_HOST_REFINED = 7, V2_MAGMA_HOST_UNREFINED = 8,
       V2_LBLOCK_FP16_INT8 = 9,
       V2_SYM_LBLOCK_FP16_INT8 = 10, V2_SYM_FP16_LDLT = 11 };

/* LAPACK cgetrs (OpenBLAS/reference LAPACK, Fortran linkage). trans_len is the hidden length of trans. */
extern "C" void cgetrs_(const char *trans, const int *n, const int *nrhs,
                        const cuComplex *a, const int *lda, const int *ipiv,
                        cuComplex *b, const int *ldb, int *info,
                        size_t trans_len);

struct V2Tile {
  int col0, ncols, absorber;
  cuComplex *ypair, *hpair, *attpair;   /* device; own_*: the shared v2_ypair/v2_hpair/v2_attpair */
  cuComplex *hy, *hh, *ha;              /* own_* only: host FP32 pair data of this tile */
  int *col_l, *col_m, *col_ind;
};

struct V2AsyncSlot {
  char *h_buf;         /* cudaMallocHost: ypair, hpair, attpair, col_l, col_m, col_ind */
  char *d_buf;         /* cudaMalloc: same packed layout */
  cudaEvent_t done;
  int in_use;
};

static int v2_method = V2_NONE;
static int v2_init_method = V2_NONE;
static char v2_method_name[64] = "";
static int v2_thread_started = 0;
static int v2_init_done = 0;
static int v2_init_status = 0;
static char v2_init_what[120] = "";
static pthread_t v2_init_thread;
static cudaStream_t v2_stream = NULL;
static cublasHandle_t v2_blas = NULL;
static cudaStream_t v2_stream_panel = NULL;
static cublasHandle_t v2_blas_panel = NULL;
static cublasLtHandle_t v2_lt = NULL;
static cusolverDnHandle_t v2_solver = NULL;
static int v2_use_magma = 0;
#ifndef MSSPEC_NO_MAGMA
static magma_queue_t v2_magma_queue = NULL;
#endif
static int *v2_ipiv_host = NULL;
static cuComplex *v2_host_matrix = NULL;  /* magma_host_*: FP32 matrix in pinned host memory */
static half_lu::HalfLU v2_hl;          /* fp16_lu* / lblock_fp16_int8: FP16 matrix and blocked LU workspace */
static lblock_lu::LBlockLU v2_lb;      /* l-partitioned 2x2 block LU (lblock_fp16_int8 only) */
static int v2_lblock_active = 0;       /* 1 when lblock path is active for current matrix */
static sym_lblock_lu::SymLBlockLU v2_sym_lb; /* complex-symmetric packed lower LDL^T + INT8 Schur */
static int v2_sym_lblock_active = 0;   /* 1 when sym_lblock_fp16_int8 / sym_fp16_ldlt is active */
static int v2_ready = 0;               /* 1 after a successful begin (replaces the v2_matrix test) */
static int v2_tile_owned = 1;          /* 0 when v2_tile is NULL or aliased to v2_hl.panel */
static int v2_async_build = 0;         /* double-buffered pinned async build (fp16_lu / lblock_fp16_int8) */
static struct V2AsyncSlot v2_slots[2] = {{NULL, NULL, NULL, 0}, {NULL, NULL, NULL, 0}};
static int v2_async_ntiles = 0;
static size_t v2_slot_bytes = 0;
static size_t v2_off_h = 0, v2_off_a = 0, v2_off_cl = 0, v2_off_cm = 0, v2_off_ci = 0;

static int v2_parse_method(const char *name) {
  if (strcmp(name, "cusolver_refined") == 0) return V2_REFINED;
  if (strcmp(name, "cusolver_unrefined") == 0) return V2_UNREFINED;
  if (strcmp(name, "magma_refined") == 0) return V2_MAGMA_REFINED;
  if (strcmp(name, "magma_unrefined") == 0) return V2_MAGMA_UNREFINED;
  if (strcmp(name, "fp16_lu_refined") == 0 || strcmp(name, "own_refined") == 0)
    return V2_FP16_LU_REFINED;
  if (strcmp(name, "fp16_lu") == 0 || strcmp(name, "own_unrefined") == 0)
    return V2_FP16_LU;
  if (strcmp(name, "lblock_fp16_int8") == 0) return V2_LBLOCK_FP16_INT8;
  if (strcmp(name, "sym_lblock_fp16_int8") == 0) return V2_SYM_LBLOCK_FP16_INT8;
  if (strcmp(name, "sym_fp16_ldlt") == 0) return V2_SYM_FP16_LDLT;
  if (strcmp(name, "magma_host_refined") == 0) return V2_MAGMA_HOST_REFINED;
  if (strcmp(name, "magma_host_unrefined") == 0) return V2_MAGMA_HOST_UNREFINED;
  return V2_NONE;
}

static int v2_is_magma_host(int method) {
  return method == V2_MAGMA_HOST_REFINED || method == V2_MAGMA_HOST_UNREFINED;
}

static int v2_is_magma(int method) {
  return method == V2_MAGMA_REFINED || method == V2_MAGMA_UNREFINED ||
         v2_is_magma_host(method);
}

static int v2_is_fp16_solver(int method) {
  return method == V2_FP16_LU_REFINED || method == V2_FP16_LU ||
         method == V2_LBLOCK_FP16_INT8 ||
         method == V2_SYM_LBLOCK_FP16_INT8 || method == V2_SYM_FP16_LDLT;
}

static int v2_is_fp16_unrefined(int method) {
  return method == V2_FP16_LU || method == V2_LBLOCK_FP16_INT8 ||
         method == V2_SYM_LBLOCK_FP16_INT8 || method == V2_SYM_FP16_LDLT;
}

/* Methods whose tiles share one device pair set and keep their pair data on the host (V1 plan):
 * fp16_lu* / lblock_fp16_int8 and magma_host_*. */
static int v2_shared_pair_set(int method) {
  return v2_is_fp16_solver(method) || v2_is_magma_host(method);
}

static int v2_refines(void) {
  return v2_method == V2_REFINED || v2_method == V2_MAGMA_REFINED ||
         v2_method == V2_FP16_LU_REFINED || v2_method == V2_MAGMA_HOST_REFINED;
}

static int v2_n = 0, v2_natoms = 0, v2_nl = 0, v2_ngaunt = 0, v2_maxlocal = 0;
static cuComplex *v2_matrix = NULL, *v2_work = NULL, *v2_tile = NULL;
static int *v2_ipiv = NULL, *v2_info = NULL;
static int *v2_row_atom = NULL, *v2_row_l = NULL, *v2_row_m = NULL;
static int *v2_row_gntcol = NULL;
static cuComplex *v2_row_tlk = NULL;
static float *v2_gnt = NULL;
static struct V2Tile *v2_tiles = NULL;
static int v2_ntiles = 0, v2_tiles_capacity = 0;
static cuComplex *v2_ypair = NULL, *v2_hpair = NULL, *v2_attpair = NULL;  /* own_*: one device pair set */
static size_t v2_ny = 0, v2_nh = 0, v2_na = 0;
static double v2_init_wait = 0.0, v2_build_s = 0.0;
static float *v2_atom_xyz = NULL;       /* 3 * v2_natoms host-matching REAL SYM_AT on GPU */
static int *v2_atom_lm = NULL;          /* v2_natoms per-atom LMAX(k, JE) on GPU */
static double v2_vk_re = 0.0, v2_vk_im = 0.0;
static int v2_gpu_pairs_ready = 0;      /* 1 when MSSPEC_V2_GPU_PAIRS is active */
static int v2_cpu_build_requested = 0;  /* MSSPEC_V2_GPU_BUILD=0 (read in begin) */
extern "C" void msspec_v2_gpu_angles_free_(void);
static int v2_cpu_build = 0;            /* 1 after msspec_v2_gpu_upload_ (the path that ran) */
static double v2_copy_s = 0.0;          /* host to device copy time in the CPU build */
static double v2_begin_end = 0.0;       /* monotonic time at the end of begin */

/* 1 when the environment variable is set and equal to value. */
static int v2_env_is(const char *name, const char *value) {
  const char *setting = getenv(name);
  return setting != NULL && strcmp(setting, value) == 0;
}

static double v2_now(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec + 1.0e-9 * (double)ts.tv_nsec;
}

static void v2_fail(const char *reason, int n) {
  fprintf(stderr, "MSSPEC_V2_GPU_FAILED %s method=%s n=%d\n", reason,
          v2_method_name, n);
  fflush(stderr);
  exit(3);
}

/* Device memory budget (stderr lines starting MSSPEC_V2_GPU_BUDGET). A line with
 * free_drop is the free device memory lost since the previous budget line. */
static size_t v2_budget_last_free = 0;

static void v2_budget_req(const char *what, size_t bytes) {
  fprintf(stderr, "MSSPEC_V2_GPU_BUDGET alloc %s bytes=%zu\n", what, bytes);
  fflush(stderr);
}

static void v2_budget(const char *what, size_t bytes) {
  size_t free_b = 0, total_b = 0;
  if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
    cudaGetLastError();
    fprintf(stderr, "MSSPEC_V2_GPU_BUDGET %s bytes=%zu meminfo=unavailable\n",
            what, bytes);
    fflush(stderr);
    return;
  }
  long long drop = 0;
  if (v2_budget_last_free != 0)
    drop = (long long)v2_budget_last_free - (long long)free_b;
  fprintf(stderr,
          "MSSPEC_V2_GPU_BUDGET %s bytes=%zu free=%zu total=%zu free_drop=%lld ntiles=%d\n",
          what, bytes, free_b, total_b, drop, v2_ntiles);
  fflush(stderr);
  v2_budget_last_free = free_b;
}

static void v2_fail_cuda(const char *what, cudaError_t status, int n) {
  char reason[200];
  snprintf(reason, sizeof reason, "%s:%s", what, cudaGetErrorName(status));
  v2_budget(what, 0);
  v2_fail(reason, n);
}

static void v2_fail_code(const char *what, int code, int n) {
  char reason[160];
  snprintf(reason, sizeof reason, "%s:%d", what, code);
  v2_fail(reason, n);
}

/* A half_lu call returned false: name the pending CUDA error if there is one. */
static void v2_fail_half(const char *what, int n) {
  const cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) v2_fail_cuda(what, e, n);
  v2_fail(what, n);
}

static int v2_init_gpu(void) {
  cudaError_t e = cudaSetDevice(0);
  if (e != cudaSuccess) {
    snprintf(v2_init_what, sizeof v2_init_what, "init:cudaSetDevice:%s",
             cudaGetErrorName(e));
    return 1;
  }
  e = cudaFree(0);
  if (e != cudaSuccess) {
    snprintf(v2_init_what, sizeof v2_init_what, "init:cudaFree0:%s",
             cudaGetErrorName(e));
    return 1;
  }
  e = cudaStreamCreate(&v2_stream);
  if (e != cudaSuccess) {
    snprintf(v2_init_what, sizeof v2_init_what, "init:cudaStreamCreate:%s",
             cudaGetErrorName(e));
    return 1;
  }
  if (cublasCreate(&v2_blas) != CUBLAS_STATUS_SUCCESS ||
      cublasSetStream(v2_blas, v2_stream) != CUBLAS_STATUS_SUCCESS) {
    snprintf(v2_init_what, sizeof v2_init_what, "init:cublas");
    return 1;
  }
  if (cudaStreamCreateWithFlags(&v2_stream_panel, cudaStreamNonBlocking) != cudaSuccess ||
      cublasCreate(&v2_blas_panel) != CUBLAS_STATUS_SUCCESS ||
      cublasSetStream(v2_blas_panel, v2_stream_panel) != CUBLAS_STATUS_SUCCESS) {
    snprintf(v2_init_what, sizeof v2_init_what, "init:cublas_panel");
    return 1;
  }
  if (cublasLtCreate(&v2_lt) != CUBLAS_STATUS_SUCCESS) {
    snprintf(v2_init_what, sizeof v2_init_what, "init:cublasLt");
    return 1;
  }
  /* fp16_lu* / lblock_fp16_int8 use custom recursive panel LU and never call cuSOLVER (-36 MiB VRAM). */
  if (!v2_is_fp16_solver(v2_init_method)) {
    if (cusolverDnCreate(&v2_solver) != CUSOLVER_STATUS_SUCCESS ||
        cusolverDnSetStream(v2_solver, v2_stream) != CUSOLVER_STATUS_SUCCESS) {
      snprintf(v2_init_what, sizeof v2_init_what, "init:cusolver");
      return 1;
    }
  }
  /* Warm up FP16 TC (and INT8_TN for lblock_fp16_int8) on the early-start thread
   * so lazy kernel loads overlap with Python startup instead of lu_s. */
  if (v2_is_fp16_solver(v2_init_method)) {
    __half *wbuf = NULL;
    if (cudaMalloc((void **)&wbuf, (size_t)3 * 64 * 64 * sizeof(__half)) == cudaSuccess) {
      cudaMemsetAsync(wbuf, 0, (size_t)3 * 64 * 64 * sizeof(__half), v2_stream);
      const float fm1 = -1.0f, fone = 1.0f;
      __half *wA = wbuf, *wB = wbuf + 64 * 64, *wC = wbuf + 2 * 64 * 64;
      cublasSetMathMode(v2_blas, CUBLAS_DEFAULT_MATH);
      cublasGemmEx(v2_blas, CUBLAS_OP_N, CUBLAS_OP_N, 64, 64, 64, &fm1,
                   wA, CUDA_R_16F, 64, wB, CUDA_R_16F, 64, &fone,
                   wC, CUDA_R_16F, 64, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
      {
        cublasLtMatmulDesc_t desc = NULL;
        cublasLtMatrixLayout_t lay = NULL;
        cublasOperation_t opN = CUBLAS_OP_N;
        if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opN, sizeof(opN)) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatrixLayoutCreate(&lay, CUDA_R_16F, 64, 64, 64) == CUBLAS_STATUS_SUCCESS) {
          cublasLtMatmulAlgo_t algo{};
          if (cublasLtMatmulAlgoInit(v2_lt, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16F, CUDA_R_16F,
                                     CUDA_R_16F, CUDA_R_16F, 23, &algo) == CUBLAS_STATUS_SUCCESS) {
            int t = 23, s = 9, sk = 1;
            cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &t, sizeof(t));
            cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_STAGES_ID, &s, sizeof(s));
            cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, sizeof(sk));
            cublasLtMatmulHeuristicResult_t chk{};
            if (cublasLtMatmulAlgoCheck(v2_lt, desc, lay, lay, lay, lay, &algo, &chk) == CUBLAS_STATUS_SUCCESS &&
                chk.state == CUBLAS_STATUS_SUCCESS && chk.workspaceSize == 0) {
              cublasLtMatmul(v2_lt, desc, &fm1, wA, lay, wB, lay, &fone, wC, lay, wC, lay,
                             &algo, NULL, 0, v2_stream);
            }
          }
        }
        if (lay) cublasLtMatrixLayoutDestroy(lay);
        if (desc) cublasLtMatmulDescDestroy(desc);
      }
      if ((v2_init_method == V2_LBLOCK_FP16_INT8 || v2_init_method == V2_SYM_LBLOCK_FP16_INT8) &&
          lblock_lu::env_tau() > 0.0) {
        int32_t *wacc = NULL;
        if (cudaMalloc((void **)&wacc, (size_t)64 * 64 * sizeof(int32_t)) == cudaSuccess) {
          bool hc = false; int cm = 0, cn = 0; cublasLtMatmulAlgo_t calgo{};
          lblock_lu::run_int8_tn_gemm(v2_lt, v2_blas, v2_stream, 64, 64, 64,
                                      reinterpret_cast<const int8_t *>(wA),
                                      reinterpret_cast<const int8_t *>(wB),
                                      wacc, hc, cm, cn, calgo);
          cudaStreamSynchronize(v2_stream);
          cudaFree(wacc);
        }
      }
      cudaStreamSynchronize(v2_stream);
      cudaFree(wbuf);
    }
    cudaGetLastError();
  }
  if (v2_use_magma) {
#ifndef MSSPEC_NO_MAGMA
    if (magma_init() != MAGMA_SUCCESS) {
      snprintf(v2_init_what, sizeof v2_init_what, "init:magma_init");
      return 1;
    }
    magma_queue_create_from_cuda(0, v2_stream, v2_blas, NULL,
                                 &v2_magma_queue);
    if (v2_magma_queue == NULL) {
      snprintf(v2_init_what, sizeof v2_init_what, "init:magma_queue");
      return 1;
    }
#else
    snprintf(v2_init_what, sizeof v2_init_what, "init:magma_not_compiled");
    return 1;
#endif
  }
  return 0;
}

static void *v2_init_main(void *unused) {
  (void)unused;
  v2_init_status = v2_init_gpu();
  return NULL;
}

/* Early start. Runs when the library is loaded. Does nothing when the
 * variable is unset, empty or names an unknown method (begin refuses those). */
__attribute__((constructor)) static void msspec_v2_gpu_constructor(void) {
  const char *setting = getenv("MSSPEC_V2_GPU_METHOD");
  if (setting == NULL || setting[0] == '\0') return;
  const int method = v2_parse_method(setting);
  if (method == V2_NONE) return;
  if (v2_env_is("MSSPEC_V2_EARLY_START", "0")) return;
  v2_init_method = method;
  v2_use_magma = v2_is_magma(method);
  if (pthread_create(&v2_init_thread, NULL, v2_init_main, NULL) == 0)
    v2_thread_started = 1;
}

static void v2_release(void) {
  int t;
  v2_ready = 0;
  v2_async_build = 0;
  for (int s = 0; s < 2; ++s) {
    if (v2_slots[s].done) cudaEventDestroy(v2_slots[s].done);
    if (v2_slots[s].h_buf) cudaFreeHost(v2_slots[s].h_buf);
    if (v2_slots[s].d_buf) cudaFree(v2_slots[s].d_buf);
    v2_slots[s].done = NULL;
    v2_slots[s].h_buf = NULL;
    v2_slots[s].d_buf = NULL;
    v2_slots[s].in_use = 0;
  }
  v2_slot_bytes = 0;
  v2_async_ntiles = 0;
  if (v2_tile && v2_tile_owned) cudaFree(v2_tile);
  v2_tile = NULL;
  v2_tile_owned = 1;
  half_lu::release(v2_hl);
  lblock_lu::release(v2_lb);
  v2_lblock_active = 0;
  sym_lblock_lu::release(v2_sym_lb);
  v2_sym_lblock_active = 0;
  if (v2_host_matrix) cudaFreeHost(v2_host_matrix);
  v2_host_matrix = NULL;
  if (v2_matrix) cudaFree(v2_matrix);
  if (v2_work) cudaFree(v2_work);
  if (v2_ipiv) cudaFree(v2_ipiv);
  if (v2_info) cudaFree(v2_info);
  free(v2_ipiv_host);
  if (v2_row_atom) cudaFree(v2_row_atom);
  if (v2_row_l) cudaFree(v2_row_l);
  if (v2_row_m) cudaFree(v2_row_m);
  if (v2_row_gntcol) cudaFree(v2_row_gntcol);
  if (v2_row_tlk) cudaFree(v2_row_tlk);
  if (v2_gnt) cudaFree(v2_gnt);
  if (v2_ypair) cudaFree(v2_ypair);
  if (v2_hpair) cudaFree(v2_hpair);
  if (v2_attpair) cudaFree(v2_attpair);
  v2_ypair = NULL; v2_hpair = NULL; v2_attpair = NULL;
  if (v2_atom_xyz) cudaFree(v2_atom_xyz);
  if (v2_atom_lm) cudaFree(v2_atom_lm);
  v2_atom_xyz = NULL; v2_atom_lm = NULL;
  v2_vk_re = 0.0; v2_vk_im = 0.0;
  v2_gpu_pairs_ready = 0;
  msspec_v2_gpu_angles_free_();
  v2_ny = 0; v2_nh = 0; v2_na = 0;
  for (t = 0; t < v2_ntiles; ++t) {
    if (v2_tiles[t].hy != NULL) {          /* own_*: device pair set is shared, freed above */
      free(v2_tiles[t].hy);
      free(v2_tiles[t].hh);
      free(v2_tiles[t].ha);
    } else {
      if (v2_tiles[t].ypair) cudaFree(v2_tiles[t].ypair);
      if (v2_tiles[t].hpair) cudaFree(v2_tiles[t].hpair);
      if (v2_tiles[t].attpair) cudaFree(v2_tiles[t].attpair);
    }
    if (v2_tiles[t].col_l) cudaFree(v2_tiles[t].col_l);
    if (v2_tiles[t].col_m) cudaFree(v2_tiles[t].col_m);
    if (v2_tiles[t].col_ind) cudaFree(v2_tiles[t].col_ind);
  }
  v2_matrix = NULL; v2_work = NULL; v2_tile = NULL;
  v2_ipiv = NULL; v2_info = NULL; v2_ipiv_host = NULL;
  v2_row_atom = NULL; v2_row_l = NULL; v2_row_m = NULL;
  v2_row_gntcol = NULL; v2_row_tlk = NULL; v2_gnt = NULL;
  v2_ntiles = 0;
}

/* Shared per-element scattering matrix formula (exact match to CPU INV_MAT_MS in FP32). */
__device__ __forceinline__ cuComplex v2_assemble_elem(
    int row, int column, int col0, int absorber, int nl, int ngaunt, int maxlocal,
    const int *__restrict__ row_atom, const int *__restrict__ row_l, const int *__restrict__ row_m,
    const int *__restrict__ row_gntcol, const cuComplex *__restrict__ row_tlk,
    const int *__restrict__ col_l, const int *__restrict__ col_m, const int *__restrict__ col_ind,
    const cuComplex *__restrict__ ypair, const cuComplex *__restrict__ hpair,
    const cuComplex *__restrict__ attpair, const float *__restrict__ gnt) {
  const int atom = row_atom[row];
  if (atom == absorber) {
    return make_cuComplex(row == col0 + column ? 1.0f : 0.0f, 0.0f);
  }
  const int lcol = col_l[column];
  const int mcol = col_m[column];
  const int ind = col_ind[column];
  const int lrow = row_l[row];
  const int mrow = row_m[row];
  const int gntcol = row_gntcol[row];
  const int l_stride = 2 * nl + 1;
  const int m_stride = 4 * nl + 1;
  const size_t y_atom_offset = (size_t)(atom - 1) * l_stride * m_stride;
  const size_t h_atom_offset = (size_t)(atom - 1) * l_stride;
  const int m = mcol - mrow;
  const int abs_m = abs(m);
  float sum_real = 0.0f;
  float sum_imag = 0.0f;
  for (int l = abs(lrow - lcol); l <= lrow + lcol; l += 2) {
    if (abs_m > l) continue;
    const cuComplex h = hpair[h_atom_offset + l];
    const cuComplex y = ypair[y_atom_offset +
                              (size_t)(m + 2 * nl) * l_stride + l];
    const size_t g_index = (size_t)l +
        (size_t)(ngaunt + 1) * ((size_t)(ind - 1) +
                                (size_t)maxlocal * (size_t)(gntcol - 1));
    const float coefficient = gnt[g_index];
    const float product_real = h.x * y.x - h.y * y.y;
    const float product_imag = h.x * y.y + h.y * y.x;
    float phase_real = product_real;
    float phase_imag = product_imag;
    const int lmod = l & 3;
    if (lmod == 1) {
      phase_real = -product_imag;
      phase_imag = product_real;
    } else if (lmod == 2) {
      phase_real = -product_real;
      phase_imag = -product_imag;
    } else if (lmod == 3) {
      phase_real = product_imag;
      phase_imag = -product_real;
    }
    sum_real += phase_real * coefficient;
    sum_imag += phase_imag * coefficient;
  }
  const float scale = attpair[atom - 1].x * 12.566370614359172f;
  const float scattering_real = -sum_imag * scale;
  const float scattering_imag = sum_real * scale;
  const cuComplex tlk = row_tlk[row];
  float result_real = -(tlk.x * scattering_real - tlk.y * scattering_imag);
  float result_imag = -(tlk.x * scattering_imag + tlk.y * scattering_real);
  if (row == col0 + column) result_real += 1.0f;
  return make_cuComplex(result_real, result_imag);
}

/* On-device pair propagator M-GPU-PAIR-PROP (exact match to Fortran SPH_HAR2 + BESPHE2(IBES=3) + ATTP).
 * Eliminates O(N^2) CPU Fortran pair computation and YPAIR/HPAIR PCIe transfers. */
struct V2PairBatch {
  int count;
  int jatl[8];
  int lmj[8];
};

__device__ __forceinline__ void v2_eval_pair_yh_att_fp32_one(
    int k, int jatl, int lmj, int natoms, int nl,
    float vk_re, float vk_im,
    const float *__restrict__ atom_xyz,
    const int *__restrict__ atom_lm,
    cuComplex *__restrict__ ypair,
    cuComplex *__restrict__ hpair,
    cuComplex *__restrict__ attpair) {
  const int katl = k + 1;
  const int l_stride = 2 * nl + 1;
  const int m_stride = 4 * nl + 1;
  const size_t y_off = (size_t)k * (size_t)l_stride * (size_t)m_stride;
  const size_t h_off = (size_t)k * (size_t)l_stride;
  const int lmk = atom_lm[k];
  if (katl == jatl || lmk < 0) {
    attpair[k] = make_cuComplex(0.0f, 0.0f);
    return;
  }
  const int j0 = jatl - 1;
  const float xkj = atom_xyz[3 * k + 0] - atom_xyz[3 * j0 + 0];
  const float ykj = atom_xyz[3 * k + 1] - atom_xyz[3 * j0 + 1];
  const float zkj = atom_xyz[3 * k + 2] - atom_xyz[3 * j0 + 2];
  const float rkj = sqrtf(xkj * xkj + ykj * ykj + zkj * zkj);
  if (rkj < 1.0e-12f) {
    attpair[k] = make_cuComplex(0.0f, 0.0f);
    return;
  }

  int lm_jk = lmj + lmk;
  if (lm_jk > 2 * nl) lm_jk = 2 * nl;
  attpair[k] = make_cuComplex(expf(-vk_im * rkj), 0.0f);

  // 1. Complex spherical harmonics SPH_HAR2(NL2, x, cf, YLM, lm_jk) in FP32 registers
  const float sq4pi_inv = 0.28209479177387814f;
  const float sqr3_inv = 0.4886025119029199f;
  const float inv_r = 1.0f / rkj;
  const float x = zkj * inv_r;
  const float cf_re = xkj * inv_r;
  const float cf_im = ykj * inv_r;

  {
    const size_t y_m0 = y_off + (size_t)(2 * nl) * (size_t)l_stride;
    float y0 = sq4pi_inv;
    ypair[y_m0 + 0] = make_cuComplex(y0, 0.0f);
    if (lm_jk >= 1) {
      float y1 = x * sqr3_inv;
      ypair[y_m0 + 1] = make_cuComplex(y1, 0.0f);
      float y_prev2 = y0;
      float y_prev = y1;
      for (int l = 2; l <= lm_jk; ++l) {
        const float dl = (float)l;
        const float inv_l = 1.0f / dl;
        const float c1 = sqrtf(4.0f - inv_l * inv_l);
        const float c2 = (1.0f - inv_l) * sqrtf(1.0f + 2.0f / (dl - 1.5f));
        const float yc = x * c1 * y_prev - c2 * y_prev2;
        ypair[y_m0 + (size_t)l] = make_cuComplex(yc, 0.0f);
        y_prev2 = y_prev;
        y_prev = yc;
      }
    }
  }

  float c1_sgn = 1.0f;
  float coef_re = 1.0f, coef_im = 0.0f;
  const float c_re = -0.5f * cf_re;
  const float c_im = -0.5f * cf_im;
  float dfsq = 1.0f;
  for (int m = 1; m <= lm_jk; ++m) {
    c1_sgn = -c1_sgn;
    const float n_re = coef_re * c_re - coef_im * c_im;
    const float n_im = coef_re * c_im + coef_im * c_re;
    coef_re = n_re;
    coef_im = n_im;
    const float dm = (float)m;
    dfsq = dfsq * sqrtf((2.0f * dm) * (2.0f * dm + 1.0f)) / dm;
    const float pref = sq4pi_inv * dfsq;
    const float ymm_re = pref * coef_re;
    const float ymm_im = pref * coef_im;
    const size_t y_mp = y_off + (size_t)(m + 2 * nl) * (size_t)l_stride;
    const size_t y_mn = y_off + (size_t)(-m + 2 * nl) * (size_t)l_stride;
    ypair[y_mp + (size_t)m] = make_cuComplex(ymm_re, ymm_im);
    ypair[y_mn + (size_t)m] = make_cuComplex(c1_sgn * ymm_re, -c1_sgn * ymm_im);
    if (m + 1 <= lm_jk) {
      const float f3 = sqrtf((float)(2 * m + 3));
      const float ymmp_re = x * f3 * ymm_re;
      const float ymmp_im = x * f3 * ymm_im;
      ypair[y_mp + (size_t)(m + 1)] = make_cuComplex(ymmp_re, ymmp_im);
      ypair[y_mn + (size_t)(m + 1)] = make_cuComplex(c1_sgn * ymmp_re, -c1_sgn * ymmp_im);
      float yp2_re = ymm_re, yp2_im = ymm_im;
      float yp1_re = ymmp_re, yp1_im = ymmp_im;
      const float dm2 = dm * dm;
      for (int l = m + 2; l <= lm_jk; ++l) {
        const float dl = (float)l;
        const float dl2 = dl * dl;
        const float denom = dl2 - dm2;
        const float ca = sqrtf((4.0f * dl2 - 1.0f) / denom);
        const float cb = sqrtf(((2.0f * dl + 1.0f) * ((dl - 1.0f) * (dl - 1.0f) - dm2)) /
                               ((2.0f * dl - 3.0f) * denom));
        const float yc_re = ca * x * yp1_re - cb * yp2_re;
        const float yc_im = ca * x * yp1_im - cb * yp2_im;
        ypair[y_mp + (size_t)l] = make_cuComplex(yc_re, yc_im);
        ypair[y_mn + (size_t)l] = make_cuComplex(c1_sgn * yc_re, -c1_sgn * yc_im);
        yp2_re = yp1_re; yp2_im = yp1_im;
        yp1_re = yc_re;  yp1_im = yc_im;
      }
    }
  }

  // 2. Spherical Hankel function h_l^(1)(krkj) = j_l + i * n_l via ldexpf(+-96) Miller + FP64 Neumann upward
  const float krkj = vk_re * rkj;
  if (fabsf(krkj) < 1.0e-6f) {
    hpair[h_off + 0] = make_cuComplex(1.0f, 0.0f);
    for (int l = 1; l <= lm_jk; ++l) hpair[h_off + (size_t)l] = make_cuComplex(0.0f, 0.0f);
    return;
  }
  const int nx = (int)krkj;
  int nrec = 5 * (lm_jk > nx ? lm_jk : nx);
  if (nrec < lm_jk + 2) nrec = lm_jk + 2;
  float j_mant[128];
  int j_scal[128];
  const float inv_x = 1.0f / krkj;
  float fn_next = 0.0f;
  int sk_next = 0;
  float fn_cur = 1.0f;
  int sk_cur = 0;
  if (lm_jk == nrec - 1 && lm_jk < 128) {
    j_mant[lm_jk] = fn_cur;
    j_scal[lm_jk] = sk_cur;
  }
  for (int l = nrec - 1; l >= 1; --l) {
    const int sdiff = sk_cur - sk_next;
    const float ren = (sdiff == 0) ? 1.0f : ((sdiff < -1) ? 0.0f : ldexpf(1.0f, 96 * sdiff));
    float fn_prev = (float)(2 * l + 1) * inv_x * fn_cur - ren * fn_next;
    int sk_prev = sk_cur;
    const float af = fabsf(fn_prev);
    if (af > 1.0e26f) {
      fn_prev = ldexpf(fn_prev, -96);
      sk_prev -= 1;
    } else if (af > 0.0f && af < 1.0e-26f) {
      fn_prev = ldexpf(fn_prev, 96);
      sk_prev += 1;
    }
    if (l - 1 <= lm_jk && l - 1 < 128) {
      j_mant[l - 1] = fn_prev;
      j_scal[l - 1] = sk_prev;
    }
    fn_next = fn_cur; sk_next = sk_cur;
    fn_cur = fn_prev; sk_cur = sk_prev;
  }
  float sinx = 0.0f, cosx = 0.0f;
  sincosf(krkj, &sinx, &cosx);
  const float j0_bess = sinx * inv_x;
  const float j1_bess = (j0_bess - cosx) * inv_x;
  const int ref = (lm_jk >= 1 && fabsf(j1_bess) > fabsf(j0_bess)) ? 1 : 0;
  const float ref_bess = (ref == 0) ? j0_bess : j1_bess;
  int cnorm_exp = 0;
  float cnorm_mant = 0.0f;
  if (ref_bess != 0.0f && j_mant[ref] != 0.0f) {
    int er = 0, em = 0;
    const float mr = frexpf(ref_bess, &er);
    const float mm = frexpf(j_mant[ref], &em);
    cnorm_mant = mr / mm;
    cnorm_exp = er - em;
  }
  auto norm_jl = [&](int l) -> float {
    if (cnorm_mant == 0.0f || j_mant[l] == 0.0f) return 0.0f;
    int ml_exp = 0;
    const float ml_mant = frexpf(j_mant[l], &ml_exp);
    const int tot_exp = cnorm_exp + ml_exp + 96 * (j_scal[ref] - j_scal[l]);
    return (tot_exp < -149) ? 0.0f : ldexpf(cnorm_mant * ml_mant, tot_exp);
  };

  const double dkrkj = (double)vk_re * (double)rkj;
  const double dinv_x = 1.0 / dkrkj;
  double dsin = 0.0, dcos = 0.0;
  sincos(dkrkj, &dsin, &dcos);
  double dg_prev = -dcos * dinv_x;
  double dg_cur = (dg_prev - dsin) * dinv_x;
  hpair[h_off + 0] = make_cuComplex(j0_bess, (float)dg_prev);
  if (lm_jk >= 1) {
    hpair[h_off + 1] = make_cuComplex(norm_jl(1), (float)dg_cur);
  }
  for (int l = 1; l < lm_jk; ++l) {
    const double dg_next = (double)(2 * l + 1) * dinv_x * dg_cur - dg_prev;
    hpair[h_off + (size_t)(l + 1)] = make_cuComplex(norm_jl(l + 1), (float)dg_next);
    dg_prev = dg_cur;
    dg_cur = dg_next;
  }
}

__global__ void v2_eval_pair_yh_att_kernel(
    int jatl, int lmj, int natoms, int nl,
    float vk_re, float vk_im,
    const float *__restrict__ atom_xyz,
    const int *__restrict__ atom_lm,
    cuComplex *__restrict__ ypair,
    cuComplex *__restrict__ hpair,
    cuComplex *__restrict__ attpair) {
  const int k = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (k >= natoms) return;
  v2_eval_pair_yh_att_fp32_one(
      k, jatl, lmj, natoms, nl, vk_re, vk_im, atom_xyz, atom_lm, ypair, hpair, attpair);
}

__global__ void v2_eval_pair_yh_att_fp32_batch_kernel(
    V2PairBatch batch, int natoms, int nl,
    float vk_re, float vk_im,
    const float *__restrict__ atom_xyz,
    const int *__restrict__ atom_lm,
    cuComplex *__restrict__ ypair_batch,
    size_t y_stride_batch,
    cuComplex *__restrict__ hpair_batch,
    size_t h_stride_batch,
    cuComplex *__restrict__ attpair_batch,
    size_t a_stride_batch) {
  const int k = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  const int bi = (int)blockIdx.y;
  if (k >= natoms || bi >= batch.count) return;
  v2_eval_pair_yh_att_fp32_one(
      k, batch.jatl[bi], batch.lmj[bi], natoms, nl, vk_re, vk_im, atom_xyz, atom_lm,
      ypair_batch + (size_t)bi * y_stride_batch,
      hpair_batch + (size_t)bi * h_stride_batch,
      attpair_batch + (size_t)bi * a_stride_batch);
}

/* Assemble columns col0 .. col0+ncols-1 of the matrix into out (leading
 * dimension n). Same formula as the CPU branch of INV_MAT_MS, in FP32, as in
 * V1 ped_assembly.cu:assemble_atom_columns. */
__global__ void v2_assemble_kernel(
    int n, int ncols, int col0, int absorber, int nl, int ngaunt, int maxlocal,
    const int *row_atom, const int *row_l, const int *row_m,
    const int *row_gntcol, const cuComplex *row_tlk,
    const int *col_l, const int *col_m, const int *col_ind,
    const cuComplex *ypair, const cuComplex *hpair,
    const cuComplex *attpair, const float *gnt, cuComplex *out) {
  const size_t element = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (element >= (size_t)n * (size_t)ncols) return;
  const int row = (int)(element % (size_t)n);
  const int column = (int)(element / (size_t)n);
  out[element] = v2_assemble_elem(
      row, column, col0, absorber, nl, ngaunt, maxlocal,
      row_atom, row_l, row_m, row_gntcol, row_tlk,
      col_l, col_m, col_ind, ypair, hpair, attpair, gnt);
}

/* Tier 1D: 2D-grid direct-FP16 assembly straight into half_lu.A (no v2_tile, no upload_tile, no 64-bit div). */
__global__ void v2_assemble_kernel_fp16(
    int n, int col0, int absorber, int nl, int ngaunt, int maxlocal,
    const int *__restrict__ row_atom, const int *__restrict__ row_l, const int *__restrict__ row_m,
    const int *__restrict__ row_gntcol, const cuComplex *__restrict__ row_tlk,
    const int *__restrict__ col_l, const int *__restrict__ col_m, const int *__restrict__ col_ind,
    const cuComplex *__restrict__ ypair, const cuComplex *__restrict__ hpair,
    const cuComplex *__restrict__ attpair, const float *__restrict__ gnt,
    __half2 *__restrict__ A_fp16) {
  const int row = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (row >= n) return;
  const int column = (int)blockIdx.y;
  const cuComplex v = v2_assemble_elem(
      row, column, col0, absorber, nl, ngaunt, maxlocal,
      row_atom, row_l, row_m, row_gntcol, row_tlk,
      col_l, col_m, col_ind, ypair, hpair, attpair, gnt);
  A_fp16[(size_t)row + (size_t)(col0 + column) * (size_t)n] = __floats2half2_rn(v.x, v.y);
}

/* r -= A_tile x_tile in FP64 (V1 subtract_operator_tile). row_norms collects
 * the FP32 tile row sums |re|+|im| (the matrix norm used by the stop test). */
__global__ void v2_residual_kernel(int n, int nrhs, int col0, int ncols,
                                   const cuComplex *tile,
                                   const cuDoubleComplex *x,
                                   cuDoubleComplex *res, double *row_norms) {
  const size_t element = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (element >= (size_t)n * (size_t)nrhs) return;
  const int row = (int)(element % (size_t)n);
  const int rhs = (int)(element / (size_t)n);
  double real = 0.0, imag = 0.0, norm = 0.0;
  for (int c = 0; c < ncols; ++c) {
    const cuComplex a = tile[row + (size_t)c * n];
    const cuDoubleComplex xv = x[(size_t)(col0 + c) + (size_t)rhs * n];
    real += (double)a.x * xv.x - (double)a.y * xv.y;
    imag += (double)a.x * xv.y + (double)a.y * xv.x;
    if (rhs == 0) norm += fabs((double)a.x) + fabs((double)a.y);
  }
  res[element].x -= real;
  res[element].y -= imag;
  if (rhs == 0) row_norms[row] += norm;
}

/* FP32 LU of v2_matrix in place. cuSOLVER takes and returns pivots and info on
 * the device; MAGMA takes host pivots and host info, and its legacy routines
 * wait for the device before they return (cudaDeviceSynchronize below). */
static void v2_factor(int N) {
  if (v2_is_fp16_solver(v2_method)) {
    if (!half_lu::factor(v2_hl)) v2_fail_half("half_lu_factor", N);
    return;
  }
  if (v2_is_magma_host(v2_method)) {
#ifndef MSSPEC_NO_MAGMA
    /* magma_cgetrf: CPU interface, hybrid; MAGMA moves blocks to the GPU itself. Pivots are 1-based (LAPACK). */
    magma_int_t info = 0;
    if (magma_cgetrf(N, N, v2_host_matrix, N, v2_ipiv_host, &info) !=
        MAGMA_SUCCESS)
      v2_fail_code("magma_host_getrf_status", 0, N);
    V2_CHECK(cudaDeviceSynchronize(), "magma_host_getrf_sync");
    if (info != 0) v2_fail_code("magma_host_getrf_info", info, N);
    return;
#else
    v2_fail("magma_not_compiled", N);
#endif
  }
  if (v2_use_magma) {
#ifndef MSSPEC_NO_MAGMA
    magma_int_t info = 0;
    if (magma_cgetrf_gpu(N, N, v2_matrix, N, v2_ipiv_host, &info) !=
        MAGMA_SUCCESS)
      v2_fail_code("magma_getrf_status", 0, N);
    V2_CHECK(cudaDeviceSynchronize(), "magma_getrf_sync");
    if (info != 0) v2_fail_code("magma_getrf_info", info, N);
    return;
#else
    v2_fail("magma_not_compiled", N);
#endif
  }
  if (cusolverDnCgetrf(v2_solver, N, N, v2_matrix, N, v2_work, v2_ipiv,
                       v2_info) != CUSOLVER_STATUS_SUCCESS)
    v2_fail_code("cusolver_getrf_status", 0, N);
  V2_CHECK(cudaStreamSynchronize(v2_stream), "getrf_sync");
  int info = 0;
  V2_CHECK(cudaMemcpy(&info, v2_info, sizeof(int), cudaMemcpyDeviceToHost),
           "memcpy_getrf_info");
  if (info != 0) v2_fail_code("cusolver_getrf_info", info, N);
}

/* Solve v2_matrix X = rhs in place (FP32, rhs is N x R on the device).
 * pass is 0 for the first solve and 1 for a refinement correction; it only
 * names the failure. */
static void v2_solve32(int N, int R, cuComplex *rhs, int pass) {
  if (v2_is_fp16_solver(v2_method)) {
    if (!half_lu::solve(v2_hl, rhs, R))
      v2_fail_half(pass ? "half_lu_solve_correction" : "half_lu_solve", N);
    return;
  }
  if (v2_is_magma_host(v2_method)) {
    /* rhs is host memory. The factors are the host matrix from magma_cgetrf; LAPACK cgetrs_ (host) solves
     * with them. Host solve for every n: the factors (8 n^2 bytes) do not fit the device at large n. */
    char trans = 'N';
    int n32 = N, r32 = R, lda = N, ldb = N, info32 = 0;
    cgetrs_(&trans, &n32, &r32, v2_host_matrix, &lda, v2_ipiv_host, rhs, &ldb,
            &info32, (size_t)1);
    if (info32 != 0) v2_fail_code("host_getrs_info", info32, N);
    return;
  }
  if (v2_use_magma) {
#ifndef MSSPEC_NO_MAGMA
    magma_int_t info = 0;
    if (magma_cgetrs_gpu(MagmaNoTrans, N, R, v2_matrix, N, v2_ipiv_host, rhs,
                         N, &info) != MAGMA_SUCCESS)
      v2_fail_code("magma_getrs_status", pass, N);
    V2_CHECK(cudaDeviceSynchronize(), "magma_getrs_sync");
    if (info != 0) v2_fail_code("magma_getrs_info", info, N);
    return;
#else
    v2_fail("magma_not_compiled", N);
#endif
  }
  if (cusolverDnCgetrs(v2_solver, CUBLAS_OP_N, N, R, v2_matrix, N, v2_ipiv,
                       rhs, N, v2_info) != CUSOLVER_STATUS_SUCCESS)
    v2_fail_code("cusolver_getrs_status", pass, N);
  V2_CHECK(cudaStreamSynchronize(v2_stream), "getrs_sync");
  int info = 0;
  V2_CHECK(cudaMemcpy(&info, v2_info, sizeof(int), cudaMemcpyDeviceToHost),
           "memcpy_getrs_info");
  if (info != 0) v2_fail_code("cusolver_getrs_info", info, N);
}

extern "C" void msspec_v2_gpu_begin_(
    const char *method, int *n, int *natoms, int *nl, int *ngaunt,
    int *maxlocal, const double *gnt_cache, const int *row_atom,
    const int *row_l, const int *row_m, const int *row_gntcol,
    const cuDoubleComplex *row_tlk, size_t method_len) {
  const size_t copy_len = method_len < sizeof(v2_method_name) - 1
                              ? method_len : sizeof(v2_method_name) - 1;
  memcpy(v2_method_name, method, copy_len);
  v2_method_name[copy_len] = '\0';
  v2_method = v2_parse_method(v2_method_name);
  if (v2_method == V2_NONE) v2_fail("unknown_method", *n);
  v2_use_magma = v2_is_magma(v2_method);
#ifdef MSSPEC_NO_MAGMA
  if (v2_use_magma) v2_fail("magma_not_compiled", *n);
#endif
  v2_cpu_build_requested = v2_env_is("MSSPEC_V2_GPU_BUILD", "0");
  v2_cpu_build = 0;
  if (v2_cpu_build_requested && v2_refines())
    v2_fail("cpu_build_refined_unsupported", *n);
  if (v2_cpu_build_requested && !v2_is_fp16_solver(v2_method))
    v2_fail("cpu_build_own_only", *n);

  double t0 = v2_now();
  if (v2_thread_started && !v2_init_done) {
    pthread_join(v2_init_thread, NULL);
    v2_init_done = 1;
  } else if (!v2_init_done) {
    v2_init_method = v2_method;
    v2_init_status = v2_init_gpu();
    v2_init_done = 1;
  }
  v2_init_wait = v2_now() - t0;
  if (v2_init_status != 0) v2_fail(v2_init_what, *n);

  v2_budget_last_free = 0;
  v2_budget("begin_start", 0);
  v2_release();
  v2_budget_last_free = 0;
  v2_budget("begin_after_release", 0);
  v2_build_s = 0.0;
  v2_copy_s = 0.0;
  v2_n = *n;
  v2_natoms = *natoms;
  v2_nl = *nl;
  v2_ngaunt = *ngaunt;
  v2_maxlocal = *maxlocal;
  if (v2_n <= 0 || v2_natoms <= 0 || v2_nl < 0 || v2_ngaunt < 0 ||
      v2_maxlocal <= 0)
    v2_fail("bad_dimensions", v2_n);

  const int is_sym_method =
      (v2_method == V2_SYM_LBLOCK_FP16_INT8 || v2_method == V2_SYM_FP16_LDLT) &&
      !v2_cpu_build_requested;
  const double lblock_tau = (v2_method == V2_LBLOCK_FP16_INT8 && !v2_cpu_build_requested)
                                ? lblock_lu::env_tau() : 0.0;
  v2_async_build = (v2_is_fp16_unrefined(v2_method) && !v2_cpu_build_requested);

  if (!v2_is_fp16_solver(v2_method) && v2_solver == NULL) {
    if (cusolverDnCreate(&v2_solver) != CUSOLVER_STATUS_SUCCESS ||
        cusolverDnSetStream(v2_solver, v2_stream) != CUSOLVER_STATUS_SUCCESS)
      v2_fail("init:cusolver_lazy", v2_n);
  }

  t0 = v2_now();
  v2_lblock_active = 0;
  v2_sym_lblock_active = 0;
  if (is_sym_method) {
    const double sym_tau = (v2_method == V2_SYM_LBLOCK_FP16_INT8) ? lblock_lu::env_tau() : 0.0;
    bool slb_act = false;
    if (!sym_lblock_lu::init(v2_sym_lb, v2_n, v2_maxlocal, sym_tau,
                             row_atom, row_l, row_m, row_gntcol, row_tlk,
                             v2_stream, v2_blas, v2_lt, slb_act,
                             v2_stream_panel, v2_blas_panel))
      v2_fail("sym_lblock_lu_init", v2_n);
    if (slb_act) {
      v2_sym_lblock_active = 1;
      v2_budget_req("sym_lblock_S_LL_fp16", v2_sym_lb.sym_elems * sizeof(__half2));
      if (v2_sym_lb.n_H > 0)
        v2_budget_req("sym_lblock_M_HL_i8", (size_t)v2_sym_lb.K_pad * (size_t)v2_sym_lb.n_L_pad);
      v2_budget("sym_lblock_init", 0);
    }
  } else if (lblock_tau > 0.0) {
    bool lb_act = false;
    if (!lblock_lu::init(v2_lb, v2_n, v2_maxlocal, lblock_tau,
                         row_atom, row_l, row_m, row_gntcol, row_tlk,
                         v2_stream, v2_blas, v2_lt, lb_act))
      v2_fail("lblock_lu_init", v2_n);
    if (lb_act) {
      v2_lblock_active = 1;
      v2_budget_req("lblock_S_LL_fp16", 4ULL * (size_t)v2_lb.n_L * (size_t)v2_lb.n_L);
      v2_budget_req("lblock_A_LH_fp16", 4ULL * (size_t)v2_lb.n_L * (size_t)v2_lb.n_H);
      v2_budget_req("lblock_A_HL_i8", (size_t)v2_lb.K_pad * (size_t)v2_lb.n_L_pad);
      v2_budget("lblock_init", 0);
    }
  }
  if (v2_lblock_active || v2_sym_lblock_active) {
    /* factorization workspace is deferred until after compute_schur */
  } else if (v2_is_fp16_solver(v2_method)) {
    /* FP16 matrix (4 n^2 bytes) and blocked LU workspace; no FP32 n x n matrix */
    if (!half_lu::alloc(v2_hl, v2_n, v2_stream, v2_blas, v2_lt))
      v2_fail("half_lu_alloc", v2_n);
    {
      const size_t N = (size_t)v2_n;
      v2_budget_req("half_lu_A_fp16", 4 * N * N);
      v2_budget_req("half_lu_panel", 8 * N * (size_t)v2_hl.nb);
      v2_budget_req("half_lu_wu", 8 * (size_t)v2_hl.nb * (size_t)v2_hl.tc);
      v2_budget_req("half_lu_l11_inplace", 8 * (size_t)v2_hl.nb * (size_t)v2_hl.nb);
      v2_budget_req("half_lu_bbig", 4 * (size_t)v2_hl.nb * (size_t)v2_hl.tc);
      v2_budget_req("half_lu_piv_ppiv_info", 4 * N + 4 * (size_t)v2_hl.nb + 4);
      v2_budget("half_lu_all", 0);
    }
  } else if (v2_is_magma_host(v2_method)) {
    /* magma_host_*: FP32 matrix in pinned host memory (8 n^2 bytes). No device matrix, no cuSOLVER work area. */
    const size_t nn = (size_t)v2_n * (size_t)v2_n;
    v2_budget_req("host_matrix_pinned", nn * sizeof(cuComplex));
    V2_CHECK(cudaMallocHost((void **)&v2_host_matrix, nn * sizeof(cuComplex)),
             "cudaMallocHost_matrix");
    v2_budget("host_matrix_pinned", nn * sizeof(cuComplex));
    v2_ipiv_host = (int *)malloc((size_t)v2_n * sizeof(int));
    if (v2_ipiv_host == NULL) v2_fail("malloc_ipiv_host", v2_n);
  } else {
    const size_t nn = (size_t)v2_n * (size_t)v2_n;
    V2_CHECK(cudaMalloc((void **)&v2_matrix, nn * sizeof(cuComplex)),
             "cudaMalloc_matrix");
    V2_CHECK(cudaMalloc((void **)&v2_ipiv, (size_t)v2_n * sizeof(int)),
             "cudaMalloc_ipiv");
    V2_CHECK(cudaMalloc((void **)&v2_info, sizeof(int)), "cudaMalloc_info");
    if (v2_use_magma) {
      v2_ipiv_host = (int *)malloc((size_t)v2_n * sizeof(int));
      if (v2_ipiv_host == NULL) v2_fail("malloc_ipiv_host", v2_n);
    }
    int lwork = 0;
    if (cusolverDnCgetrf_bufferSize(v2_solver, v2_n, v2_n, v2_matrix, v2_n,
                                    &lwork) != CUSOLVER_STATUS_SUCCESS)
      v2_fail("cusolver_getrf_bufferSize", v2_n);
    V2_CHECK(cudaMalloc((void **)&v2_work,
                        (size_t)(lwork > 0 ? lwork : 1) * sizeof(cuComplex)),
             "cudaMalloc_work");
  }
  if (v2_lblock_active || v2_sym_lblock_active) {
    v2_tile = NULL;
    v2_tile_owned = 0;
  } else if (v2_is_fp16_solver(v2_method)) {
    if (!v2_refines() && !v2_cpu_build_requested) {
      v2_tile = NULL;
      v2_tile_owned = 0;
    } else if (v2_maxlocal <= v2_hl.nb) {
      /* Alias v2_tile to v2_hl.panel: disjoint in time from half_lu::factor/solve */
      v2_tile = v2_hl.panel;
      v2_tile_owned = 0;
    } else {
      V2_CHECK(cudaMalloc((void **)&v2_tile,
                          (size_t)v2_n * (size_t)v2_maxlocal * sizeof(cuComplex)),
               "cudaMalloc_tile");
      v2_tile_owned = 1;
      v2_budget("tile_v2_tile", (size_t)v2_n * (size_t)v2_maxlocal * sizeof(cuComplex));
    }
  } else {
    V2_CHECK(cudaMalloc((void **)&v2_tile,
                        (size_t)v2_n * (size_t)v2_maxlocal * sizeof(cuComplex)),
             "cudaMalloc_tile");
    v2_tile_owned = 1;
    v2_budget("tile_v2_tile", (size_t)v2_n * (size_t)v2_maxlocal * sizeof(cuComplex));
  }
  if (v2_async_build) {
    /* Tier 1D: 2 pinned host + 2 device slots for overlapped async pair upload + assembly */
    v2_ny = (size_t)(2 * v2_nl + 1) * (size_t)(4 * v2_nl + 1) * (size_t)v2_natoms;
    v2_nh = (size_t)(2 * v2_nl + 1) * (size_t)v2_natoms;
    v2_na = (size_t)v2_natoms;
    v2_off_h = v2_ny * sizeof(cuComplex);
    v2_off_a = (v2_ny + v2_nh) * sizeof(cuComplex);
    v2_off_cl = (v2_ny + v2_nh + v2_na) * sizeof(cuComplex);
    v2_off_cm = v2_off_cl + (size_t)v2_maxlocal * sizeof(int);
    v2_off_ci = v2_off_cm + (size_t)v2_maxlocal * sizeof(int);
    v2_slot_bytes = v2_off_ci + (size_t)v2_maxlocal * sizeof(int);
    for (int s = 0; s < 2; ++s) {
      V2_CHECK(cudaMallocHost((void **)&v2_slots[s].h_buf, v2_slot_bytes), "cudaMallocHost_slot");
      V2_CHECK(cudaMalloc((void **)&v2_slots[s].d_buf, v2_slot_bytes), "cudaMalloc_slot");
      V2_CHECK(cudaEventCreateWithFlags(&v2_slots[s].done, cudaEventDisableTiming), "cudaEventCreate_slot");
      v2_slots[s].in_use = 0;
    }
    v2_budget("own_async_slots", 2 * v2_slot_bytes);
  } else if (v2_shared_pair_set(v2_method)) {
    /* own_*, magma_host_*: the pair arrays of one column are the same size for every column (V1 ypair_count, hpair_count, natoms) */
    v2_ny = (size_t)(2 * v2_nl + 1) * (size_t)(4 * v2_nl + 1) * (size_t)v2_natoms;
    v2_nh = (size_t)(2 * v2_nl + 1) * (size_t)v2_natoms;
    v2_na = (size_t)v2_natoms;
    V2_CHECK(cudaMalloc((void **)&v2_ypair, v2_ny * sizeof(cuComplex)),
             "cudaMalloc_pair_ypair");
    V2_CHECK(cudaMalloc((void **)&v2_hpair, v2_nh * sizeof(cuComplex)),
             "cudaMalloc_pair_hpair");
    V2_CHECK(cudaMalloc((void **)&v2_attpair, v2_na * sizeof(cuComplex)),
             "cudaMalloc_pair_attpair");
    v2_budget("own_pair_set", (v2_ny + v2_nh + v2_na) * sizeof(cuComplex));
  }

  if (!v2_lblock_active && !v2_sym_lblock_active) {
    V2_CHECK(cudaMalloc((void **)&v2_row_atom, (size_t)v2_n * sizeof(int)),
             "cudaMalloc_row_atom");
    V2_CHECK(cudaMalloc((void **)&v2_row_l, (size_t)v2_n * sizeof(int)),
             "cudaMalloc_row_l");
    V2_CHECK(cudaMalloc((void **)&v2_row_m, (size_t)v2_n * sizeof(int)),
             "cudaMalloc_row_m");
    V2_CHECK(cudaMalloc((void **)&v2_row_gntcol, (size_t)v2_n * sizeof(int)),
             "cudaMalloc_row_gntcol");
    V2_CHECK(cudaMemcpy(v2_row_atom, row_atom, (size_t)v2_n * sizeof(int),
                        cudaMemcpyHostToDevice), "memcpy_row_atom");
    V2_CHECK(cudaMemcpy(v2_row_l, row_l, (size_t)v2_n * sizeof(int),
                        cudaMemcpyHostToDevice), "memcpy_row_l");
    V2_CHECK(cudaMemcpy(v2_row_m, row_m, (size_t)v2_n * sizeof(int),
                        cudaMemcpyHostToDevice), "memcpy_row_m");
    V2_CHECK(cudaMemcpy(v2_row_gntcol, row_gntcol,
                        (size_t)v2_n * sizeof(int), cudaMemcpyHostToDevice),
             "memcpy_row_gntcol");

    cuComplex *host_tlk = (cuComplex *)malloc((size_t)v2_n * sizeof(cuComplex));
    if (host_tlk == NULL) v2_fail("malloc_row_tlk", v2_n);
    for (int i = 0; i < v2_n; ++i)
      host_tlk[i] = make_cuComplex((float)row_tlk[i].x, (float)row_tlk[i].y);
    V2_CHECK(cudaMalloc((void **)&v2_row_tlk,
                        (size_t)v2_n * sizeof(cuComplex)), "cudaMalloc_row_tlk");
    V2_CHECK(cudaMemcpy(v2_row_tlk, host_tlk,
                        (size_t)v2_n * sizeof(cuComplex),
                        cudaMemcpyHostToDevice), "memcpy_row_tlk");
    free(host_tlk);
  }

  const size_t gnt_count = (size_t)(v2_ngaunt + 1) * (size_t)v2_maxlocal *
                           (size_t)v2_maxlocal;
  float *host_gnt = (float *)malloc(gnt_count * sizeof(float));
  if (host_gnt == NULL) v2_fail("malloc_gnt", v2_n);
  for (size_t i = 0; i < gnt_count; ++i)
    host_gnt[i] = (float)gnt_cache[i];
  V2_CHECK(cudaMalloc((void **)&v2_gnt, gnt_count * sizeof(float)),
           "cudaMalloc_gnt");
  V2_CHECK(cudaMemcpy(v2_gnt, host_gnt, gnt_count * sizeof(float),
                      cudaMemcpyHostToDevice), "memcpy_gnt");
  free(host_gnt);
  v2_budget("rows_gnt", (size_t)v2_n * (4 * sizeof(int) + sizeof(cuComplex)) +
            gnt_count * sizeof(float));
  v2_build_s += v2_now() - t0;
  v2_begin_end = v2_now();
  v2_ready = 1;
}

extern "C" void msspec_v2_gpu_set_coords_(
    const int *natoms, const float *coords3, const int *atom_lm,
    const cuDoubleComplex *vk, int *can_use_gpu_pairs) {
  v2_gpu_pairs_ready = 0;
  if (can_use_gpu_pairs) *can_use_gpu_pairs = 0;
  if (!v2_ready || *natoms != v2_natoms) return;
  if (v2_env_is("MSSPEC_V2_GPU_PAIRS", "0") || v2_cpu_build_requested || v2_refines() ||
      2 * v2_nl >= 127) {
    return;
  }
  const size_t xyz_bytes = (size_t)v2_natoms * 3ULL * sizeof(float);
  const size_t lm_bytes = (size_t)v2_natoms * sizeof(int);
  if (v2_atom_xyz) { cudaFree(v2_atom_xyz); v2_atom_xyz = NULL; }
  if (v2_atom_lm) { cudaFree(v2_atom_lm); v2_atom_lm = NULL; }
  V2_CHECK(cudaMalloc((void **)&v2_atom_xyz, xyz_bytes), "cudaMalloc_atom_xyz");
  V2_CHECK(cudaMalloc((void **)&v2_atom_lm, lm_bytes), "cudaMalloc_atom_lm");
  V2_CHECK(cudaMemcpyAsync(v2_atom_xyz, coords3, xyz_bytes, cudaMemcpyHostToDevice, v2_stream),
           "memcpy_atom_xyz");
  V2_CHECK(cudaMemcpyAsync(v2_atom_lm, atom_lm, lm_bytes, cudaMemcpyHostToDevice, v2_stream),
           "memcpy_atom_lm");
  v2_vk_re = vk->x;
  v2_vk_im = vk->y;
  v2_gpu_pairs_ready = 1;
  if (can_use_gpu_pairs) *can_use_gpu_pairs = 1;
}

extern "C" void msspec_v2_gpu_column_coords_(
    int *firstcol, int *ncols, int *absorber, int *lmj,
    int *natoms, int *nl, int *ngaunt, int *maxlocal,
    const int *col_l, const int *col_m, const int *col_ind) {
  const double t0 = v2_now();
  const int col0 = *firstcol - 1;
  const int nc = *ncols;
  if (!v2_ready || !v2_gpu_pairs_ready || *natoms != v2_natoms || *nl != v2_nl ||
      *ngaunt != v2_ngaunt || *maxlocal != v2_maxlocal)
    v2_fail("col_coords_not_ready", v2_n);
  if (nc <= 0 || nc > v2_maxlocal || col0 < 0 || col0 + nc > v2_n ||
      *absorber < 1 || *absorber > v2_natoms)
    v2_fail("bad_column_block_coords", v2_n);

  const int pblocks = (v2_natoms + 31) / 32;
  if (v2_async_build) {
    const int s = v2_async_ntiles & 1;
    struct V2AsyncSlot *slot = &v2_slots[s];
    if (slot->in_use)
      V2_CHECK(cudaEventSynchronize(slot->done), "async_slot_sync_coords");
    cuComplex *dy = (cuComplex *)slot->d_buf;
    cuComplex *dh = (cuComplex *)(slot->d_buf + v2_off_h);
    cuComplex *da = (cuComplex *)(slot->d_buf + v2_off_a);
    int *hcl = (int *)(slot->h_buf + v2_off_cl);
    int *hcm = (int *)(slot->h_buf + v2_off_cm);
    int *hci = (int *)(slot->h_buf + v2_off_ci);
    memcpy(hcl, col_l, (size_t)nc * sizeof(int));
    memcpy(hcm, col_m, (size_t)nc * sizeof(int));
    memcpy(hci, col_ind, (size_t)nc * sizeof(int));
    const size_t idx_bytes = 3ULL * (size_t)v2_maxlocal * sizeof(int);
    V2_CHECK(cudaMemcpyAsync(slot->d_buf + v2_off_cl, slot->h_buf + v2_off_cl, idx_bytes,
                             cudaMemcpyHostToDevice, v2_stream), "async_col_idx_h2d");
    v2_eval_pair_yh_att_kernel<<<pblocks, 32, 0, v2_stream>>>(
        *absorber, *lmj, v2_natoms, v2_nl, (float)v2_vk_re, (float)v2_vk_im,
        v2_atom_xyz, v2_atom_lm, dy, dh, da);
    V2_CHECK(cudaGetLastError(), "eval_pair_yh_att");
    const int *dcl = (const int *)(slot->d_buf + v2_off_cl);
    const int *dcm = (const int *)(slot->d_buf + v2_off_cm);
    const int *dci = (const int *)(slot->d_buf + v2_off_ci);
    if (v2_sym_lblock_active) {
      if (!sym_lblock_lu::assemble_atom_columns(
              v2_sym_lb, s, col0, nc, *absorber, v2_nl, v2_ngaunt, v2_maxlocal,
              col_l, col_m, col_ind, dy, dh, da, v2_gnt))
        v2_fail_half("sym_lblock_assemble_coords", v2_n);
    } else if (v2_lblock_active) {
      if (!lblock_lu::assemble_atom_columns(
              v2_lb, s, col0, nc, *absorber, v2_nl, v2_ngaunt, v2_maxlocal,
              col_l, col_m, col_ind, dy, dh, da, v2_gnt))
        v2_fail_half("lblock_assemble_coords", v2_n);
    } else {
      const dim3 grid((unsigned int)((v2_n + 255) / 256), (unsigned int)nc);
      v2_assemble_kernel_fp16<<<grid, 256, 0, v2_stream>>>(
          v2_n, col0, *absorber, v2_nl, v2_ngaunt, v2_maxlocal,
          v2_row_atom, v2_row_l, v2_row_m, v2_row_gntcol, v2_row_tlk,
          dcl, dcm, dci, dy, dh, da, v2_gnt, v2_hl.A);
    }
    V2_CHECK(cudaGetLastError(), "assemble_kernel_coords");
    V2_CHECK(cudaEventRecord(slot->done, v2_stream), "async_slot_event_coords");
    slot->in_use = 1;
    v2_async_ntiles += 1;
    v2_build_s += v2_now() - t0;
    return;
  }

  if (v2_ypair == NULL) {
    const size_t l_count = (size_t)(2 * v2_nl + 1);
    const size_t m_count = (size_t)(4 * v2_nl + 1);
    v2_ny = l_count * m_count * (size_t)v2_natoms;
    v2_nh = l_count * (size_t)v2_natoms;
    v2_na = (size_t)v2_natoms;
    V2_CHECK(cudaMalloc((void **)&v2_ypair, v2_ny * sizeof(cuComplex)), "cudaMalloc_c_yp");
    V2_CHECK(cudaMalloc((void **)&v2_hpair, v2_nh * sizeof(cuComplex)), "cudaMalloc_c_hp");
    V2_CHECK(cudaMalloc((void **)&v2_attpair, v2_na * sizeof(cuComplex)), "cudaMalloc_c_ap");
  }
  v2_eval_pair_yh_att_kernel<<<pblocks, 32, 0, v2_stream>>>(
      *absorber, *lmj, v2_natoms, v2_nl, (float)v2_vk_re, (float)v2_vk_im,
      v2_atom_xyz, v2_atom_lm, v2_ypair, v2_hpair, v2_attpair);
  V2_CHECK(cudaGetLastError(), "eval_pair_yh_att_sync");
  int *dcl = NULL, *dcm = NULL, *dci = NULL;
  V2_CHECK(cudaMalloc((void **)&dcl, (size_t)nc * sizeof(int)), "cudaMalloc_ccl");
  V2_CHECK(cudaMalloc((void **)&dcm, (size_t)nc * sizeof(int)), "cudaMalloc_ccm");
  V2_CHECK(cudaMalloc((void **)&dci, (size_t)nc * sizeof(int)), "cudaMalloc_cci");
  V2_CHECK(cudaMemcpyAsync(dcl, col_l, (size_t)nc * sizeof(int), cudaMemcpyHostToDevice, v2_stream), "c_cl");
  V2_CHECK(cudaMemcpyAsync(dcm, col_m, (size_t)nc * sizeof(int), cudaMemcpyHostToDevice, v2_stream), "c_cm");
  V2_CHECK(cudaMemcpyAsync(dci, col_ind, (size_t)nc * sizeof(int), cudaMemcpyHostToDevice, v2_stream), "c_ci");
  const size_t count = (size_t)v2_n * (size_t)nc;
  const int blocks = (int)((count + 255) / 256);
  const int host_lu = v2_is_magma_host(v2_method);
  cuComplex *out = host_lu ? v2_tile : v2_matrix + (size_t)col0 * (size_t)v2_n;
  v2_assemble_kernel<<<blocks, 256, 0, v2_stream>>>(
      v2_n, nc, col0, *absorber, v2_nl, v2_ngaunt, v2_maxlocal,
      v2_row_atom, v2_row_l, v2_row_m, v2_row_gntcol, v2_row_tlk,
      dcl, dcm, dci, v2_ypair, v2_hpair, v2_attpair, v2_gnt, out);
  V2_CHECK(cudaGetLastError(), "assemble_kernel_coords_sync");
  if (host_lu) {
    V2_CHECK(cudaMemcpyAsync(v2_host_matrix + (size_t)col0 * (size_t)v2_n, v2_tile,
                             count * sizeof(cuComplex), cudaMemcpyDeviceToHost, v2_stream),
             "download_tile_coords");
  }
  V2_CHECK(cudaStreamSynchronize(v2_stream), "assemble_coords_sync");
  cudaFree(dcl); cudaFree(dcm); cudaFree(dci);
  v2_build_s += v2_now() - t0;
}

extern "C" void msspec_v2_gpu_assemble_all_coords_(
    const int *kpair_n, const int *natoms, const int *nl,
    const int *ngaunt, const int *maxlocal,
    const int *kat_list, const int *klm_list) {
  const double t0 = v2_now();
  if (!v2_ready || !v2_gpu_pairs_ready || *natoms != v2_natoms || *nl != v2_nl ||
      *ngaunt != v2_ngaunt || *maxlocal != v2_maxlocal || *kpair_n <= 0)
    v2_fail("all_coords_not_ready", v2_n);

  struct AtomTask { int col0; int nc; int jatl; int lmj; };
  std::vector<AtomTask> tasks;
  tasks.reserve((size_t)*kpair_n);
  int col0 = 0;
  for (int i = 0; i < *kpair_n; ++i) {
    const int jatl = kat_list[i];
    const int lmj = klm_list[i];
    const int nc = (lmj + 1) * (lmj + 1);
    if (nc <= 0 || nc > v2_maxlocal || col0 + nc > v2_n || jatl < 1 || jatl > v2_natoms)
      v2_fail("bad_all_coords_atom", v2_n);
    if (!v2_sym_lblock_active || sym_lblock_lu::has_L_cols(v2_sym_lb, col0, nc)) {
      tasks.push_back({col0, nc, jatl, lmj});
    }
    col0 += nc;
  }
  if (col0 != v2_n) v2_fail("bad_all_coords_total_cols", v2_n);
  if (tasks.empty()) {
    v2_build_s += v2_now() - t0;
    return;
  }

  const size_t y_stride_batch = (size_t)(2 * v2_nl + 1) * (size_t)(4 * v2_nl + 1) * (size_t)v2_natoms;
  const size_t h_stride_batch = (size_t)(2 * v2_nl + 1) * (size_t)v2_natoms;
  const size_t a_stride_batch = (size_t)v2_natoms;
  cuComplex *d_batch_y = NULL, *d_batch_h = NULL, *d_batch_a = NULL;
  int batch_max = 0;
  const int cand_batches[4] = {8, 4, 2, 1};
  for (int bi = 0; bi < 4; ++bi) {
    const int b = cand_batches[bi];
    const size_t sb = (size_t)b;
    if (cudaMalloc((void **)&d_batch_y, sb * y_stride_batch * sizeof(cuComplex)) == cudaSuccess &&
        cudaMalloc((void **)&d_batch_h, sb * h_stride_batch * sizeof(cuComplex)) == cudaSuccess &&
        cudaMalloc((void **)&d_batch_a, sb * a_stride_batch * sizeof(cuComplex)) == cudaSuccess) {
      batch_max = b;
      break;
    }
    cudaGetLastError();
    if (d_batch_y) { cudaFree(d_batch_y); d_batch_y = NULL; }
    if (d_batch_h) { cudaFree(d_batch_h); d_batch_h = NULL; }
    if (d_batch_a) { cudaFree(d_batch_a); d_batch_a = NULL; }
  }
  if (batch_max == 0) v2_fail("cudaMalloc_batch_pairs", v2_n);

  std::vector<int> col_l(v2_maxlocal), col_m(v2_maxlocal), col_ind(v2_maxlocal);
  int *dcl = NULL, *dcm = NULL, *dci = NULL;
  if (!v2_async_build) {
    V2_CHECK(cudaMalloc((void **)&dcl, (size_t)v2_maxlocal * sizeof(int)), "cudaMalloc_accl");
    V2_CHECK(cudaMalloc((void **)&dcm, (size_t)v2_maxlocal * sizeof(int)), "cudaMalloc_accm");
    V2_CHECK(cudaMalloc((void **)&dci, (size_t)v2_maxlocal * sizeof(int)), "cudaMalloc_acci");
  }
  const int host_lu = v2_is_magma_host(v2_method);
  const int pblocks = (v2_natoms + 31) / 32;
  const int ntasks = (int)tasks.size();
  int cached_lmj = -1;

  for (int base = 0; base < ntasks; base += batch_max) {
    const int bcount = (ntasks - base < batch_max) ? (ntasks - base) : batch_max;
    V2PairBatch batch{};
    batch.count = bcount;
    for (int bi = 0; bi < bcount; ++bi) {
      batch.jatl[bi] = tasks[base + bi].jatl;
      batch.lmj[bi] = tasks[base + bi].lmj;
    }
    const dim3 pgrid((unsigned int)pblocks, (unsigned int)bcount);
    v2_eval_pair_yh_att_fp32_batch_kernel<<<pgrid, 32, 0, v2_stream>>>(
        batch, v2_natoms, v2_nl, (float)v2_vk_re, (float)v2_vk_im,
        v2_atom_xyz, v2_atom_lm,
        d_batch_y, y_stride_batch, d_batch_h, h_stride_batch, d_batch_a, a_stride_batch);
    V2_CHECK(cudaGetLastError(), "eval_pair_yh_att_batch");

    for (int bi = 0; bi < bcount; ++bi) {
      const AtomTask &t = tasks[base + bi];
      if (t.lmj != cached_lmj) {
        int pos = 0;
        for (int lj = 0; lj <= t.lmj; ++lj) {
          const int ilj = lj * lj + lj + 1;
          for (int mj = -lj; mj <= lj; ++mj) {
            col_l[pos] = lj;
            col_m[pos] = mj;
            col_ind[pos] = ilj + mj;
            ++pos;
          }
        }
        cached_lmj = t.lmj;
      }
      const cuComplex *dy = d_batch_y + (size_t)bi * y_stride_batch;
      const cuComplex *dh = d_batch_h + (size_t)bi * h_stride_batch;
      const cuComplex *da = d_batch_a + (size_t)bi * a_stride_batch;
      if (v2_async_build) {
        const int s = v2_async_ntiles & 1;
        struct V2AsyncSlot *slot = &v2_slots[s];
        if (slot->in_use)
          V2_CHECK(cudaEventSynchronize(slot->done), "async_slot_sync_all_coords");
        if (v2_sym_lblock_active) {
          if (!sym_lblock_lu::assemble_atom_columns(
                  v2_sym_lb, s, t.col0, t.nc, t.jatl, v2_nl, v2_ngaunt, v2_maxlocal,
                  col_l.data(), col_m.data(), col_ind.data(), dy, dh, da, v2_gnt))
            v2_fail_half("sym_lblock_assemble_all_coords", v2_n);
        } else if (v2_lblock_active) {
          if (!lblock_lu::assemble_atom_columns(
                  v2_lb, s, t.col0, t.nc, t.jatl, v2_nl, v2_ngaunt, v2_maxlocal,
                  col_l.data(), col_m.data(), col_ind.data(), dy, dh, da, v2_gnt))
            v2_fail_half("lblock_assemble_all_coords", v2_n);
        } else {
          int *hcl = (int *)(slot->h_buf + v2_off_cl);
          int *hcm = (int *)(slot->h_buf + v2_off_cm);
          int *hci = (int *)(slot->h_buf + v2_off_ci);
          memcpy(hcl, col_l.data(), (size_t)t.nc * sizeof(int));
          memcpy(hcm, col_m.data(), (size_t)t.nc * sizeof(int));
          memcpy(hci, col_ind.data(), (size_t)t.nc * sizeof(int));
          const size_t idx_bytes = 3ULL * (size_t)v2_maxlocal * sizeof(int);
          V2_CHECK(cudaMemcpyAsync(slot->d_buf + v2_off_cl, slot->h_buf + v2_off_cl, idx_bytes,
                                   cudaMemcpyHostToDevice, v2_stream), "async_all_col_idx_h2d");
          const int *sdcl = (const int *)(slot->d_buf + v2_off_cl);
          const int *sdcm = (const int *)(slot->d_buf + v2_off_cm);
          const int *sdci = (const int *)(slot->d_buf + v2_off_ci);
          const dim3 grid((unsigned int)((v2_n + 255) / 256), (unsigned int)t.nc);
          v2_assemble_kernel_fp16<<<grid, 256, 0, v2_stream>>>(
              v2_n, t.col0, t.jatl, v2_nl, v2_ngaunt, v2_maxlocal,
              v2_row_atom, v2_row_l, v2_row_m, v2_row_gntcol, v2_row_tlk,
              sdcl, sdcm, sdci, dy, dh, da, v2_gnt, v2_hl.A);
        }
        V2_CHECK(cudaGetLastError(), "assemble_kernel_all_coords");
        V2_CHECK(cudaEventRecord(slot->done, v2_stream), "async_slot_event_all_coords");
        slot->in_use = 1;
        v2_async_ntiles += 1;
      } else {
        V2_CHECK(cudaMemcpyAsync(dcl, col_l.data(), (size_t)t.nc * sizeof(int), cudaMemcpyHostToDevice, v2_stream), "ac_cl");
        V2_CHECK(cudaMemcpyAsync(dcm, col_m.data(), (size_t)t.nc * sizeof(int), cudaMemcpyHostToDevice, v2_stream), "ac_cm");
        V2_CHECK(cudaMemcpyAsync(dci, col_ind.data(), (size_t)t.nc * sizeof(int), cudaMemcpyHostToDevice, v2_stream), "ac_ci");
        const size_t count = (size_t)v2_n * (size_t)t.nc;
        const int blocks = (int)((count + 255) / 256);
        cuComplex *out = host_lu ? v2_tile : v2_matrix + (size_t)t.col0 * (size_t)v2_n;
        v2_assemble_kernel<<<blocks, 256, 0, v2_stream>>>(
            v2_n, t.nc, t.col0, t.jatl, v2_nl, v2_ngaunt, v2_maxlocal,
            v2_row_atom, v2_row_l, v2_row_m, v2_row_gntcol, v2_row_tlk,
            dcl, dcm, dci, dy, dh, da, v2_gnt, out);
        V2_CHECK(cudaGetLastError(), "assemble_kernel_all_coords_sync");
        if (host_lu) {
          V2_CHECK(cudaMemcpyAsync(v2_host_matrix + (size_t)t.col0 * (size_t)v2_n, v2_tile,
                                   count * sizeof(cuComplex), cudaMemcpyDeviceToHost, v2_stream),
                   "download_tile_all_coords");
          V2_CHECK(cudaStreamSynchronize(v2_stream), "download_tile_all_sync");
        } else {
          V2_CHECK(cudaStreamSynchronize(v2_stream), "assemble_all_sync");
        }
      }
    }
  }

  V2_CHECK(cudaStreamSynchronize(v2_stream), "assemble_all_coords_tail_sync");
  if (dcl) cudaFree(dcl);
  if (dcm) cudaFree(dcm);
  if (dci) cudaFree(dci);
  cudaFree(d_batch_y);
  cudaFree(d_batch_h);
  cudaFree(d_batch_a);
  v2_build_s += v2_now() - t0;
}

extern "C" void msspec_v2_gpu_column_(
    int *firstcol, int *ncols, int *absorber, int *natoms, int *nl,
    int *ngaunt, int *maxlocal, const int *col_l, const int *col_m,
    const int *col_ind, const cuDoubleComplex *ypair,
    const cuDoubleComplex *hpair, const double *attpair) {
  const double t0 = v2_now();
  const int col0 = *firstcol - 1;
  const int nc = *ncols;
  if (!v2_ready || *natoms != v2_natoms || *nl != v2_nl ||
      *ngaunt != v2_ngaunt || *maxlocal != v2_maxlocal)
    v2_fail("column_before_begin", v2_n);
  if (nc <= 0 || nc > v2_maxlocal || col0 < 0 || col0 + nc > v2_n ||
      *absorber < 1 || *absorber > v2_natoms)
    v2_fail("bad_column_block", v2_n);

  const size_t l_count = (size_t)(2 * v2_nl + 1);
  const size_t m_count = (size_t)(4 * v2_nl + 1);
  const size_t ny = l_count * m_count * (size_t)v2_natoms;
  const size_t nh = l_count * (size_t)v2_natoms;
  const size_t na = (size_t)v2_natoms;

  /* Fast path (fp16_lu / own_unrefined / lblock_fp16_int8): double-buffered pinned async upload +
   * direct 2D assembly kernel. Zero malloc/cudaMalloc, zero per-atom cudaMemGetInfo, zero per-atom sync. */
  if (v2_async_build) {
    const int s = v2_async_ntiles & 1;
    struct V2AsyncSlot *slot = &v2_slots[s];
    if (slot->in_use)
      V2_CHECK(cudaEventSynchronize(slot->done), "async_slot_sync");
    cuComplex *hy = (cuComplex *)slot->h_buf;
    cuComplex *hh = (cuComplex *)(slot->h_buf + v2_off_h);
    cuComplex *ha = (cuComplex *)(slot->h_buf + v2_off_a);
    int *hcl = (int *)(slot->h_buf + v2_off_cl);
    int *hcm = (int *)(slot->h_buf + v2_off_cm);
    int *hci = (int *)(slot->h_buf + v2_off_ci);
    for (size_t i = 0; i < ny; ++i)
      hy[i] = make_cuComplex((float)ypair[i].x, (float)ypair[i].y);
    for (size_t i = 0; i < nh; ++i)
      hh[i] = make_cuComplex((float)hpair[i].x, (float)hpair[i].y);
    for (size_t i = 0; i < na; ++i)
      ha[i] = make_cuComplex((float)attpair[i], 0.0f);
    memcpy(hcl, col_l, (size_t)nc * sizeof(int));
    memcpy(hcm, col_m, (size_t)nc * sizeof(int));
    memcpy(hci, col_ind, (size_t)nc * sizeof(int));
    V2_CHECK(cudaMemcpyAsync(slot->d_buf, slot->h_buf, v2_slot_bytes,
                             cudaMemcpyHostToDevice, v2_stream), "async_slot_h2d");
    const cuComplex *dy = (const cuComplex *)slot->d_buf;
    const cuComplex *dh = (const cuComplex *)(slot->d_buf + v2_off_h);
    const cuComplex *da = (const cuComplex *)(slot->d_buf + v2_off_a);
    const int *dcl = (const int *)(slot->d_buf + v2_off_cl);
    const int *dcm = (const int *)(slot->d_buf + v2_off_cm);
    const int *dci = (const int *)(slot->d_buf + v2_off_ci);
    if (v2_sym_lblock_active) {
      if (!sym_lblock_lu::assemble_atom_columns(
              v2_sym_lb, s, col0, nc, *absorber, v2_nl, v2_ngaunt, v2_maxlocal,
              col_l, col_m, col_ind, dy, dh, da, v2_gnt))
        v2_fail_half("sym_lblock_assemble_async", v2_n);
    } else if (v2_lblock_active) {
      if (!lblock_lu::assemble_atom_columns(
              v2_lb, s, col0, nc, *absorber, v2_nl, v2_ngaunt, v2_maxlocal,
              col_l, col_m, col_ind, dy, dh, da, v2_gnt))
        v2_fail_half("lblock_assemble_async", v2_n);
    } else {
      const dim3 grid((unsigned int)((v2_n + 255) / 256), (unsigned int)nc);
      v2_assemble_kernel_fp16<<<grid, 256, 0, v2_stream>>>(
          v2_n, col0, *absorber, v2_nl, v2_ngaunt, v2_maxlocal,
          v2_row_atom, v2_row_l, v2_row_m, v2_row_gntcol, v2_row_tlk,
          dcl, dcm, dci, dy, dh, da, v2_gnt, v2_hl.A);
    }
    V2_CHECK(cudaGetLastError(), "assemble_kernel_async");
    V2_CHECK(cudaEventRecord(slot->done, v2_stream), "async_slot_event");
    slot->in_use = 1;
    v2_async_ntiles += 1;
    v2_build_s += v2_now() - t0;
    return;
  }

  /* Pair data: FP64 from Fortran, converted to FP32 on the host (as V1), then uploaded once. */
  cuComplex *host_y = (cuComplex *)malloc(ny * sizeof(cuComplex));
  cuComplex *host_h = (cuComplex *)malloc(nh * sizeof(cuComplex));
  cuComplex *host_a = (cuComplex *)malloc(na * sizeof(cuComplex));
  if (host_y == NULL || host_h == NULL || host_a == NULL)
    v2_fail("malloc_pairs", v2_n);
  for (size_t i = 0; i < ny; ++i)
    host_y[i] = make_cuComplex((float)ypair[i].x, (float)ypair[i].y);
  for (size_t i = 0; i < nh; ++i)
    host_h[i] = make_cuComplex((float)hpair[i].x, (float)hpair[i].y);
  for (size_t i = 0; i < na; ++i)
    host_a[i] = make_cuComplex((float)attpair[i], 0.0f);

  if (v2_ntiles == v2_tiles_capacity) {
    const int capacity = v2_tiles_capacity == 0 ? 16 : 2 * v2_tiles_capacity;
    struct V2Tile *grown = (struct V2Tile *)realloc(
        v2_tiles, (size_t)capacity * sizeof(struct V2Tile));
    if (grown == NULL) v2_fail("realloc_tiles", v2_n);
    v2_tiles = grown;
    v2_tiles_capacity = capacity;
  }
  struct V2Tile *tile = &v2_tiles[v2_ntiles];
  tile->col0 = col0;
  tile->ncols = nc;
  tile->absorber = *absorber;
  const int own_pairs = v2_shared_pair_set(v2_method);
  tile->hy = NULL;
  tile->hh = NULL;
  tile->ha = NULL;
  if (own_pairs) {
    /* own_*: one device pair set for all tiles (V1 plan). This tile's FP32 pair data stays on the
     * host (tile->hy/hh/ha) and is uploaded again per tile in the refinement residual. */
    tile->ypair = v2_ypair;
    tile->hpair = v2_hpair;
    tile->attpair = v2_attpair;
    tile->hy = host_y;
    tile->hh = host_h;
    tile->ha = host_a;
    V2_CHECK(cudaMemcpy(v2_ypair, host_y, ny * sizeof(cuComplex),
                        cudaMemcpyHostToDevice), "memcpy_ypair");
    V2_CHECK(cudaMemcpy(v2_hpair, host_h, nh * sizeof(cuComplex),
                        cudaMemcpyHostToDevice), "memcpy_hpair");
    V2_CHECK(cudaMemcpy(v2_attpair, host_a, na * sizeof(cuComplex),
                        cudaMemcpyHostToDevice), "memcpy_attpair");
  } else {
    V2_CHECK(cudaMalloc((void **)&tile->ypair, ny * sizeof(cuComplex)),
             "cudaMalloc_ypair");
    V2_CHECK(cudaMalloc((void **)&tile->hpair, nh * sizeof(cuComplex)),
             "cudaMalloc_hpair");
    V2_CHECK(cudaMalloc((void **)&tile->attpair, na * sizeof(cuComplex)),
             "cudaMalloc_attpair");
    V2_CHECK(cudaMemcpy(tile->ypair, host_y, ny * sizeof(cuComplex),
                        cudaMemcpyHostToDevice), "memcpy_ypair");
    V2_CHECK(cudaMemcpy(tile->hpair, host_h, nh * sizeof(cuComplex),
                        cudaMemcpyHostToDevice), "memcpy_hpair");
    V2_CHECK(cudaMemcpy(tile->attpair, host_a, na * sizeof(cuComplex),
                        cudaMemcpyHostToDevice), "memcpy_attpair");
    free(host_y);
    free(host_h);
    free(host_a);
  }
  V2_CHECK(cudaMalloc((void **)&tile->col_l, (size_t)nc * sizeof(int)),
           "cudaMalloc_col_l");
  V2_CHECK(cudaMalloc((void **)&tile->col_m, (size_t)nc * sizeof(int)),
           "cudaMalloc_col_m");
  V2_CHECK(cudaMalloc((void **)&tile->col_ind, (size_t)nc * sizeof(int)),
           "cudaMalloc_col_ind");
  V2_CHECK(cudaMemcpy(tile->col_l, col_l, (size_t)nc * sizeof(int),
                      cudaMemcpyHostToDevice), "memcpy_col_l");
  V2_CHECK(cudaMemcpy(tile->col_m, col_m, (size_t)nc * sizeof(int),
                      cudaMemcpyHostToDevice), "memcpy_col_m");
  V2_CHECK(cudaMemcpy(tile->col_ind, col_ind, (size_t)nc * sizeof(int),
                      cudaMemcpyHostToDevice), "memcpy_col_ind");
  v2_ntiles += 1;
  const int fp16_solver = v2_is_fp16_solver(v2_method);
  if (!fp16_solver) {
    v2_budget("column_tile", own_pairs ? 3 * (size_t)nc * sizeof(int)
                                       : (ny + nh + na) * sizeof(cuComplex));
  }

  const size_t count = (size_t)v2_n * (size_t)nc;
  const int blocks = (int)((count + 255) / 256);
  const int host_lu = v2_is_magma_host(v2_method);
  if (fp16_solver) {
    /* fp16_lu_refined / own_refined: assemble directly into FP16 v2_hl.A (retaining tile->hy/hh/ha for residual). */
    const dim3 grid((unsigned int)((v2_n + 255) / 256), (unsigned int)nc);
    v2_assemble_kernel_fp16<<<grid, 256, 0, v2_stream>>>(
        v2_n, col0, *absorber, v2_nl, v2_ngaunt, v2_maxlocal,
        v2_row_atom, v2_row_l, v2_row_m, v2_row_gntcol, v2_row_tlk,
        tile->col_l, tile->col_m, tile->col_ind,
        tile->ypair, tile->hpair, tile->attpair, v2_gnt, v2_hl.A);
    V2_CHECK(cudaGetLastError(), "assemble_kernel_fp16");
  } else {
    /* magma_host_*: assemble in v2_tile, then copy to pinned host matrix; cusolver/magma: into v2_matrix. */
    cuComplex *out = host_lu ? v2_tile : v2_matrix + (size_t)col0 * (size_t)v2_n;
    v2_assemble_kernel<<<blocks, 256, 0, v2_stream>>>(
        v2_n, nc, col0, *absorber, v2_nl, v2_ngaunt, v2_maxlocal,
        v2_row_atom, v2_row_l, v2_row_m, v2_row_gntcol, v2_row_tlk,
        tile->col_l, tile->col_m, tile->col_ind,
        tile->ypair, tile->hpair, tile->attpair, v2_gnt, out);
    V2_CHECK(cudaGetLastError(), "assemble_kernel");
    if (host_lu) {
      V2_CHECK(cudaMemcpyAsync(v2_host_matrix + (size_t)col0 * (size_t)v2_n, v2_tile,
                               count * sizeof(cuComplex), cudaMemcpyDeviceToHost,
                               v2_stream), "download_tile");
    }
  }
  V2_CHECK(cudaStreamSynchronize(v2_stream), "assemble_sync");
  v2_build_s += v2_now() - t0;
}

/* CPU build (MSSPEC_V2_GPU_BUILD=0, unrefined fp16_lu/own_unrefined only). The host has built MS in FP64 (column-major
 * n x n, leading dimension n) and calls this once after begin. Blocks of maxlocal columns are converted
 * to FP32 on the host, copied to v2_tile, and stored in FP16 by half_lu::upload_tile (V1 stage tile). */
extern "C" void msspec_v2_gpu_upload_(int *n, const cuDoubleComplex *sm) {
  const int N = *n;
  if (!v2_cpu_build_requested || !v2_ready || N != v2_n || !v2_is_fp16_solver(v2_method) || v2_cpu_build)
    v2_fail("upload_before_begin", N);
  cuComplex *host32 = (cuComplex *)malloc((size_t)N * (size_t)v2_maxlocal * sizeof(cuComplex));
  if (host32 == NULL) v2_fail("malloc_upload", N);
  for (int col0 = 0; col0 < N; col0 += v2_maxlocal) {
    const int nc = (N - col0 < v2_maxlocal) ? N - col0 : v2_maxlocal;
    const size_t total = (size_t)N * (size_t)nc;
    for (size_t i = 0; i < total; ++i)
      host32[i] = make_cuComplex((float)sm[(size_t)col0 * (size_t)N + i].x,
                                 (float)sm[(size_t)col0 * (size_t)N + i].y);
    V2_CHECK(cudaStreamSynchronize(v2_stream), "upload_presync");
    const double tc = v2_now();
    V2_CHECK(cudaMemcpyAsync(v2_tile, host32, total * sizeof(cuComplex),
                             cudaMemcpyHostToDevice, v2_stream), "upload_copy");
    V2_CHECK(cudaStreamSynchronize(v2_stream), "upload_copy_sync");
    v2_copy_s += v2_now() - tc;
    half_lu::upload_tile(v2_hl, v2_tile, col0, nc);
    V2_CHECK(cudaGetLastError(), "upload_tile");
  }
  V2_CHECK(cudaStreamSynchronize(v2_stream), "upload_sync");
  free(host32);
  v2_cpu_build = 1;
  v2_build_s += v2_now() - v2_begin_end;
}

/* Residual r = b - A x in FP64 over all tiles, regenerated on the device.
 * Returns eta = max|r| / (max_row sum|A| * max|x| + max|b|), the V1 stop test. */
static double v2_residual_eta(int n, int nrhs, const cuDoubleComplex *b_dev,
                              cuDoubleComplex *x_host, cuDoubleComplex *x_dev,
                              cuDoubleComplex *r_dev, double *rn_dev,
                              cuDoubleComplex *r_host, double *rn_host,
                              double rhs_norm) {
  const size_t count = (size_t)n * (size_t)nrhs;
  V2_CHECK(cudaMemcpy(x_dev, x_host, count * sizeof(cuDoubleComplex),
                      cudaMemcpyHostToDevice), "memcpy_x_residual");
  V2_CHECK(cudaMemcpy(r_dev, b_dev, count * sizeof(cuDoubleComplex),
                      cudaMemcpyDeviceToDevice), "memcpy_r_residual");
  V2_CHECK(cudaMemset(rn_dev, 0, (size_t)n * sizeof(double)), "memset_rn");
  for (int t = 0; t < v2_ntiles; ++t) {
    const struct V2Tile *tile = &v2_tiles[t];
    const size_t tile_count = (size_t)n * (size_t)tile->ncols;
    const int blocks = (int)((tile_count + 255) / 256);
    if (tile->hy != NULL) {
      /* own_*: this tile's pair data is host-resident; copy it into the shared device set. Async on
       * v2_stream, so the copy is ordered after the previous tile's kernels (no overwrite race). */
      V2_CHECK(cudaMemcpyAsync(tile->ypair, tile->hy, v2_ny * sizeof(cuComplex),
                               cudaMemcpyHostToDevice, v2_stream), "residual_upload_ypair");
      V2_CHECK(cudaMemcpyAsync(tile->hpair, tile->hh, v2_nh * sizeof(cuComplex),
                               cudaMemcpyHostToDevice, v2_stream), "residual_upload_hpair");
      V2_CHECK(cudaMemcpyAsync(tile->attpair, tile->ha, v2_na * sizeof(cuComplex),
                               cudaMemcpyHostToDevice, v2_stream), "residual_upload_attpair");
    }
    v2_assemble_kernel<<<blocks, 256, 0, v2_stream>>>(
        n, tile->ncols, tile->col0, tile->absorber, v2_nl, v2_ngaunt,
        v2_maxlocal, v2_row_atom, v2_row_l, v2_row_m, v2_row_gntcol,
        v2_row_tlk, tile->col_l, tile->col_m, tile->col_ind,
        tile->ypair, tile->hpair, tile->attpair, v2_gnt, v2_tile);
    V2_CHECK(cudaGetLastError(), "residual_assemble_kernel");
    const int rblocks = (int)((count + 255) / 256);
    v2_residual_kernel<<<rblocks, 256, 0, v2_stream>>>(
        n, nrhs, tile->col0, tile->ncols, v2_tile, x_dev, r_dev, rn_dev);
    V2_CHECK(cudaGetLastError(), "residual_kernel");
  }
  V2_CHECK(cudaStreamSynchronize(v2_stream), "residual_sync");
  V2_CHECK(cudaMemcpy(r_host, r_dev, count * sizeof(cuDoubleComplex),
                      cudaMemcpyDeviceToHost), "memcpy_r_host");
  V2_CHECK(cudaMemcpy(rn_host, rn_dev, (size_t)n * sizeof(double),
                      cudaMemcpyDeviceToHost), "memcpy_rn_host");

  double matrix_norm = 0.0;
  for (int row = 0; row < n; ++row)
    if (rn_host[row] > matrix_norm) matrix_norm = rn_host[row];
  double residual_norm = 0.0, solution_norm = 0.0;
  for (size_t i = 0; i < count; ++i) {
    const cuDoubleComplex r = r_host[i];
    const cuDoubleComplex xv = x_host[i];
    if (!isfinite(r.x) || !isfinite(r.y) || !isfinite(xv.x) ||
        !isfinite(xv.y))
      return HUGE_VAL;
    const double rm = fabs(r.x) + fabs(r.y);
    const double xm = fabs(xv.x) + fabs(xv.y);
    if (rm > residual_norm) residual_norm = rm;
    if (xm > solution_norm) solution_norm = xm;
  }
  return residual_norm / (matrix_norm * solution_norm + rhs_norm);
}

extern "C" void msspec_v2_gpu_solve_(int *n, int *nrhs,
                                     const cuDoubleComplex *b,
                                     cuDoubleComplex *x) {
  const int N = *n;
  const int R = *nrhs;
  if (N != v2_n || R <= 0 || !v2_ready)
    v2_fail("bad_solve_arguments", N);
  if (v2_cpu_build_requested != v2_cpu_build)
    v2_fail("build_mode_mismatch", N);
  if (v2_async_build || v2_gpu_pairs_ready) {
    /* Wait for final async assembly tiles / GPU pair kernels before freeing pair coords & starting lu_s. */
    const double t_tail0 = v2_now();
    V2_CHECK(cudaStreamSynchronize(v2_stream), "build_tail_sync");
    if (v2_atom_xyz) { cudaFree(v2_atom_xyz); v2_atom_xyz = NULL; }
    if (v2_atom_lm) { cudaFree(v2_atom_lm); v2_atom_lm = NULL; }
    if (v2_gpu_pairs_ready && !v2_async_build) {
      if (v2_ypair) { cudaFree(v2_ypair); v2_ypair = NULL; }
      if (v2_hpair) { cudaFree(v2_hpair); v2_hpair = NULL; }
      if (v2_attpair) { cudaFree(v2_attpair); v2_attpair = NULL; }
    }
    v2_gpu_pairs_ready = 0;
    v2_build_s += v2_now() - t_tail0;
  }
  const size_t count = (size_t)N * (size_t)R;
  const size_t count_bytes = count * sizeof(cuComplex);
  v2_budget("solve_start", 0);

  if (v2_sym_lblock_active) {
    const double t_lu0 = v2_now();
    const int n_L = v2_sym_lb.n_L;
    const int n_H = v2_sym_lb.n_H;
    const size_t cnt_L = (size_t)n_L * (size_t)R;
    const size_t cnt_H = (size_t)n_H * (size_t)R;
    const double kInvSqrt2 = 0.7071067811865475244;

    cuComplex *host_XL = (cuComplex *)malloc(cnt_L * sizeof(cuComplex));
    cuDoubleComplex *host_BH = (n_H > 0) ? (cuDoubleComplex *)malloc(cnt_H * sizeof(cuDoubleComplex)) : NULL;
    cuDoubleComplex *host_xtmp = (cuDoubleComplex *)malloc(count * sizeof(cuDoubleComplex));
    if (host_XL == NULL || (n_H > 0 && host_BH == NULL) || host_xtmp == NULL)
      v2_fail("malloc_sym_lblock_rhs", N);

    // Forward reciprocity RHS gauge: B_tilde = diag(P / s) * (U * B)
    for (int r = 0; r < R; ++r) {
      const cuDoubleComplex *br = b + (size_t)r * (size_t)N;
      cuComplex *bl = host_XL + (size_t)r * (size_t)n_L;
      cuDoubleComplex *bh = (n_H > 0) ? (host_BH + (size_t)r * (size_t)n_H) : NULL;
      for (int i = 0; i < N; ++i) {
        const int m_i = v2_sym_lb.orig_m[i];
        const int p_i = v2_sym_lb.orig_partner[i];
        double ub_x = br[i].x, ub_y = br[i].y;
        if (m_i != 0) {
          const double sgn = ((abs(m_i) & 1) != 0) ? -1.0 : 1.0;
          if (m_i > 0) {
            ub_x = (br[p_i].x + sgn * br[i].x) * kInvSqrt2;
            ub_y = (br[p_i].y + sgn * br[i].y) * kInvSqrt2;
          } else {
            const double dx = br[i].x - sgn * br[p_i].x;
            const double dy = br[i].y - sgn * br[p_i].y;
            ub_x = -dy * kInvSqrt2;
            ub_y = dx * kInvSqrt2;
          }
        }
        const cuDoubleComplex ps = v2_sym_lb.orig_P_over_s[i];
        const double bx = ps.x * ub_x - ps.y * ub_y;
        const double by = ps.x * ub_y + ps.y * ub_x;
        const int sl = v2_sym_lb.slot[i];
        if (sl >= 0) {
          bl[sl] = make_cuComplex((float)bx, (float)by);
        } else {
          bh[-sl - 1] = make_cuDoubleComplex(bx, by);
        }
      }
    }

    cuComplex *dev_XL = NULL, *dev_XH = NULL;
    V2_CHECK(cudaMalloc((void **)&dev_XL, cnt_L * sizeof(cuComplex)), "cudaMalloc_sym_xl");
    V2_CHECK(cudaMemcpyAsync(dev_XL, host_XL, cnt_L * sizeof(cuComplex),
                             cudaMemcpyHostToDevice, v2_stream), "memcpy_sym_bl");

    const double t_sch0 = v2_now();
    size_t schur_free = 0, schur_total = 0;
    if (!sym_lblock_lu::compute_sym_schur(v2_sym_lb, &schur_free, &schur_total))
      v2_fail_half("sym_lblock_compute_schur", N);
    const double schur_s = v2_now() - t_sch0;
    if (schur_total > 0) {
      fprintf(stderr,
              "MSSPEC_V2_GPU_BUDGET lblock_schur_peak bytes=0 free=%zu total=%zu free_drop=0 ntiles=0\n",
              schur_free, schur_total);
      fflush(stderr);
    }

    const double t_luL0 = v2_now();
    if (!sym_lblock_lu::factor_sym_ldlt(v2_sym_lb))
      v2_fail_half("sym_lblock_factor_ldlt", N);
    v2_budget("sym_ldlt_all", 0);
    if (!sym_lblock_lu::solve_sym_lblock(v2_sym_lb, dev_XL, R))
      v2_fail_half("sym_lblock_solve_ldlt", N);
    sym_lblock_lu::release_factor_bufs(v2_sym_lb);
    const double luL_s = v2_now() - t_luL0;

    const double t_bs0 = v2_now();
    cuComplex *host_XH = NULL;
    if (n_H > 0) {
      host_XH = (cuComplex *)malloc(cnt_H * sizeof(cuComplex));
      if (host_XH == NULL) v2_fail("malloc_sym_xh", N);
      V2_CHECK(cudaMalloc((void **)&dev_XH, cnt_H * sizeof(cuComplex)), "cudaMalloc_sym_xh");
      if (!sym_lblock_lu::backsub_XH(v2_sym_lb, dev_XL, dev_XH, R))
        v2_fail_half("sym_lblock_backsub_xh", N);
      V2_CHECK(cudaMemcpy(host_XH, dev_XH, cnt_H * sizeof(cuComplex),
                          cudaMemcpyDeviceToHost), "memcpy_sym_xh");
    }
    V2_CHECK(cudaMemcpy(host_XL, dev_XL, cnt_L * sizeof(cuComplex),
                        cudaMemcpyDeviceToHost), "memcpy_sym_xl");

    // Unpermute, undo diag(P / s) -> multiply by (s / P), then apply exact U^H
    for (int r = 0; r < R; ++r) {
      cuDoubleComplex *xt = host_xtmp + (size_t)r * (size_t)N;
      const cuComplex *xl = host_XL + (size_t)r * (size_t)n_L;
      for (int i = 0; i < n_L; ++i) {
        const int orig = v2_sym_lb.perm_L[i];
        const cuDoubleComplex sp = v2_sym_lb.orig_s_over_P[orig];
        const double vx = (double)xl[i].x, vy = (double)xl[i].y;
        xt[orig] = make_cuDoubleComplex(sp.x * vx - sp.y * vy, sp.x * vy + sp.y * vx);
      }
      if (n_H > 0) {
        const cuComplex *xh = host_XH + (size_t)r * (size_t)n_H;
        const cuDoubleComplex *bh = host_BH + (size_t)r * (size_t)n_H;
        for (int q = 0; q < n_H; ++q) {
          const int orig = v2_sym_lb.perm_H[q];
          const cuDoubleComplex sp = v2_sym_lb.orig_s_over_P[orig];
          const double vx = (double)xh[q].x + bh[q].x;
          const double vy = (double)xh[q].y + bh[q].y;
          xt[orig] = make_cuDoubleComplex(sp.x * vx - sp.y * vy, sp.x * vy + sp.y * vx);
        }
      }
      cuDoubleComplex *xr = x + (size_t)r * (size_t)N;
      for (int i = 0; i < N; ++i) {
        const int m_i = v2_sym_lb.orig_m[i];
        const int p_i = v2_sym_lb.orig_partner[i];
        if (m_i == 0) {
          xr[i] = xt[i];
        } else if (m_i < 0) {
          // (U^H * v)_neg = (v_pos - i * v_neg) / sqrt(2)
          const cuDoubleComplex vi = xt[i], vp = xt[p_i];
          xr[i] = make_cuDoubleComplex((vp.x + vi.y) * kInvSqrt2, (vp.y - vi.x) * kInvSqrt2);
        } else {
          // (U^H * v)_pos = (-1)^m * (v_pos + i * v_neg) / sqrt(2)
          const double sgn = ((abs(m_i) & 1) != 0) ? -1.0 : 1.0;
          const cuDoubleComplex vi = xt[i], vp = xt[p_i];
          xr[i] = make_cuDoubleComplex(sgn * (vi.x - vp.y) * kInvSqrt2,
                                       sgn * (vi.y + vp.x) * kInvSqrt2);
        }
      }
    }

    if (dev_XH) cudaFree(dev_XH);
    cudaFree(dev_XL);
    if (host_XH) free(host_XH);
    if (host_BH) free(host_BH);
    free(host_xtmp);
    free(host_XL);
    const double backsub_s = v2_now() - t_bs0;
    const double lu_s = v2_now() - t_lu0;

    for (size_t i = 0; i < count; ++i)
      if (!isfinite(x[i].x) || !isfinite(x[i].y))
        v2_fail("nonfinite_solution", N);

    fprintf(stderr,
            "MSSPEC_V2_LBLOCK n=%d nL=%d nH=%d alpha=%.4f tau=%.4g eq=1 "
            "schur_s=%.6f luL_s=%.6f backsub_s=%.6f\n",
            N, n_L, n_H, (double)n_H / (double)N, v2_sym_lb.tau,
            schur_s, luL_s, backsub_s);
    fprintf(stderr,
            "MSSPEC_V2_GPU method=%s n=%d nrhs=%d init_wait_s=%.6f "
            "build_s=%.6f lu_s=%.6f refine_iters=0 refine_s=0.000000 "
            "gpu_build=1 early_start=%d copy_s=0.000000\n",
            v2_method_name, N, R, v2_init_wait, v2_build_s, lu_s,
            v2_thread_started ? 1 : 0);
    fflush(stderr);
    return;
  }

  if (v2_lblock_active) {
    const double t_lu0 = v2_now();
    const int n_L = v2_lb.n_L;
    const int n_H = v2_lb.n_H;
    const size_t cnt_L = (size_t)n_L * (size_t)R;
    const size_t cnt_H = (size_t)n_H * (size_t)R;

    cuComplex *host_XL = (cuComplex *)malloc(cnt_L * sizeof(cuComplex));
    cuComplex *host_XH = (cuComplex *)malloc(cnt_H * sizeof(cuComplex));
    if (host_XL == NULL || host_XH == NULL) v2_fail("malloc_lblock_rhs", N);
    for (int r = 0; r < R; ++r) {
      const cuDoubleComplex *br = b + (size_t)r * (size_t)N;
      cuComplex *bl = host_XL + (size_t)r * (size_t)n_L;
      for (int i = 0; i < n_L; ++i) {
        const cuDoubleComplex v = br[v2_lb.perm_L[i]];
        bl[i] = make_cuComplex((float)v.x, (float)v.y);
      }
    }

    cuComplex *dev_XL = NULL, *dev_XH = NULL;
    V2_CHECK(cudaMalloc((void **)&dev_XL, cnt_L * sizeof(cuComplex)), "cudaMalloc_lblock_xl");
    V2_CHECK(cudaMemcpyAsync(dev_XL, host_XL, cnt_L * sizeof(cuComplex),
                             cudaMemcpyHostToDevice, v2_stream), "memcpy_lblock_bl");

    const double t_sch0 = v2_now();
    size_t schur_free = 0, schur_total = 0;
    if (!lblock_lu::compute_schur(v2_lb, &schur_free, &schur_total))
      v2_fail_half("lblock_compute_schur", N);
    const double schur_s = v2_now() - t_sch0;
    if (schur_total > 0) {
      fprintf(stderr,
              "MSSPEC_V2_GPU_BUDGET lblock_schur_peak bytes=0 free=%zu total=%zu free_drop=0 ntiles=0\n",
              schur_free, schur_total);
      fflush(stderr);
    }

    const double t_luL0 = v2_now();
    if (!half_lu::alloc(v2_hl, n_L, v2_stream, v2_blas, v2_lt, v2_lb.S_LL))
      v2_fail("lblock_half_lu_alloc", N);
    v2_budget("lblock_half_lu_all", 0);
    if (!half_lu::factor(v2_hl)) v2_fail_half("lblock_half_lu_factor", N);
    if (!half_lu::solve(v2_hl, dev_XL, R)) v2_fail_half("lblock_half_lu_solve", N);
    half_lu::release(v2_hl);
    if (v2_lb.S_LL) {
      cudaFree(v2_lb.S_LL);
      v2_lb.S_LL = NULL;
    }
    const double luL_s = v2_now() - t_luL0;

    const double t_bs0 = v2_now();
    V2_CHECK(cudaMalloc((void **)&dev_XH, cnt_H * sizeof(cuComplex)), "cudaMalloc_lblock_xh");
    if (!lblock_lu::backsub_XH(v2_lb, dev_XL, dev_XH, R))
      v2_fail_half("lblock_backsub_xh", N);
    V2_CHECK(cudaMemcpy(host_XL, dev_XL, cnt_L * sizeof(cuComplex),
                        cudaMemcpyDeviceToHost), "memcpy_lblock_xl");
    V2_CHECK(cudaMemcpy(host_XH, dev_XH, cnt_H * sizeof(cuComplex),
                        cudaMemcpyDeviceToHost), "memcpy_lblock_xh");
    for (int r = 0; r < R; ++r) {
      const cuDoubleComplex *br = b + (size_t)r * (size_t)N;
      cuDoubleComplex *xr = x + (size_t)r * (size_t)N;
      const cuComplex *xl = host_XL + (size_t)r * (size_t)n_L;
      const cuComplex *xh = host_XH + (size_t)r * (size_t)n_H;
      for (int i = 0; i < n_L; ++i) {
        const int orig = v2_lb.perm_L[i];
        xr[orig].x = (double)xl[i].x;
        xr[orig].y = (double)xl[i].y;
      }
      for (int q = 0; q < n_H; ++q) {
        const int orig = v2_lb.perm_H[q];
        xr[orig].x = (double)xh[q].x + br[orig].x;
        xr[orig].y = (double)xh[q].y + br[orig].y;
      }
    }
    cudaFree(dev_XL);
    cudaFree(dev_XH);
    free(host_XL);
    free(host_XH);
    const double backsub_s = v2_now() - t_bs0;
    const double lu_s = v2_now() - t_lu0;

    for (size_t i = 0; i < count; ++i)
      if (!isfinite(x[i].x) || !isfinite(x[i].y))
        v2_fail("nonfinite_solution", N);

    fprintf(stderr,
            "MSSPEC_V2_LBLOCK n=%d nL=%d nH=%d alpha=%.4f tau=%.4g eq=1 "
            "schur_s=%.6f luL_s=%.6f backsub_s=%.6f\n",
            N, n_L, n_H, (double)n_H / (double)N, v2_lb.tau,
            schur_s, luL_s, backsub_s);
    fprintf(stderr,
            "MSSPEC_V2_GPU method=%s n=%d nrhs=%d init_wait_s=%.6f "
            "build_s=%.6f lu_s=%.6f refine_iters=0 refine_s=0.000000 "
            "gpu_build=1 early_start=%d copy_s=0.000000\n",
            v2_method_name, N, R, v2_init_wait, v2_build_s, lu_s,
            v2_thread_started ? 1 : 0);
    fflush(stderr);
    return;
  }

  /* Right-hand side in FP64 (kept for the residual) and FP32 (for the solves). */
  double rhs_norm = 0.0;
  for (size_t i = 0; i < count; ++i) {
    const double m = fabs(b[i].x) + fabs(b[i].y);
    if (m > rhs_norm) rhs_norm = m;
  }

  const double t_lu0 = v2_now();
  cuComplex *host32 = (cuComplex *)malloc(count_bytes);
  if (host32 == NULL) v2_fail("malloc_rhs32", N);
  for (size_t i = 0; i < count; ++i)
    host32[i] = make_cuComplex((float)b[i].x, (float)b[i].y);
  /* magma_host_*: the solve runs on host32 (host LAPACK); the other methods solve in dev32 on the device. */
  const int host_lu = v2_is_magma_host(v2_method);
  cuComplex *dev32 = NULL;
  if (!host_lu) {
    V2_CHECK(cudaMalloc((void **)&dev32, count_bytes), "cudaMalloc_rhs32");
    V2_CHECK(cudaMemcpy(dev32, host32, count_bytes, cudaMemcpyHostToDevice),
             "memcpy_rhs32");
  }

  v2_factor(N);
  v2_solve32(N, R, host_lu ? host32 : dev32, 0);
  if (!host_lu)
    V2_CHECK(cudaMemcpy(host32, dev32, count_bytes, cudaMemcpyDeviceToHost),
             "memcpy_x32");
  for (size_t i = 0; i < count; ++i) {
    x[i].x = (double)host32[i].x;
    x[i].y = (double)host32[i].y;
  }
  const double lu_s = v2_now() - t_lu0;

  int iterations = 0;
  double refine_s = 0.0;
  if (v2_refines()) {
    const double t_ref0 = v2_now();
    cuDoubleComplex *dev_b = NULL, *dev_x = NULL, *dev_r = NULL;
    double *dev_rn = NULL;
    cuDoubleComplex *host_r = (cuDoubleComplex *)malloc(
        count * sizeof(cuDoubleComplex));
    double *host_rn = (double *)malloc((size_t)N * sizeof(double));
    if (host_r == NULL || host_rn == NULL) v2_fail("malloc_residual", N);
    V2_CHECK(cudaMalloc((void **)&dev_b, count * sizeof(cuDoubleComplex)),
             "cudaMalloc_b64");
    V2_CHECK(cudaMalloc((void **)&dev_x, count * sizeof(cuDoubleComplex)),
             "cudaMalloc_x64");
    V2_CHECK(cudaMalloc((void **)&dev_r, count * sizeof(cuDoubleComplex)),
             "cudaMalloc_r64");
    V2_CHECK(cudaMalloc((void **)&dev_rn, (size_t)N * sizeof(double)),
             "cudaMalloc_rn");
    V2_CHECK(cudaMemcpy(dev_b, b, count * sizeof(cuDoubleComplex),
                        cudaMemcpyHostToDevice), "memcpy_b64");

    double eta = v2_residual_eta(N, R, dev_b, x, dev_x, dev_r, dev_rn,
                                 host_r, host_rn, rhs_norm);
    if (!isfinite(eta)) v2_fail("refine_nonfinite", N);
    if (v2_is_fp16_solver(v2_method))
      fprintf(stderr, "MSSPEC_V2_GPU_REFINE method=%s correction=0 eta=%.6e\n",
              v2_method_name, eta);
    while (eta > V2_TOLERANCE && iterations < V2_MAX_CORRECTIONS) {
      for (size_t i = 0; i < count; ++i)
        host32[i] = make_cuComplex((float)host_r[i].x, (float)host_r[i].y);
      if (!host_lu)
        V2_CHECK(cudaMemcpy(dev32, host32, count_bytes,
                            cudaMemcpyHostToDevice), "memcpy_corr_rhs");
      v2_solve32(N, R, host_lu ? host32 : dev32, 1);
      if (!host_lu)
        V2_CHECK(cudaMemcpy(host32, dev32, count_bytes,
                            cudaMemcpyDeviceToHost), "memcpy_corr");
      for (size_t i = 0; i < count; ++i) {
        x[i].x += (double)host32[i].x;
        x[i].y += (double)host32[i].y;
      }
      ++iterations;
      eta = v2_residual_eta(N, R, dev_b, x, dev_x, dev_r, dev_rn,
                            host_r, host_rn, rhs_norm);
      if (!isfinite(eta)) v2_fail("refine_nonfinite", N);
      if (v2_is_fp16_solver(v2_method))
        fprintf(stderr, "MSSPEC_V2_GPU_REFINE method=%s correction=%d eta=%.6e\n",
                v2_method_name, iterations, eta);
    }
    if (!(eta <= V2_TOLERANCE)) v2_fail("refine_not_converged", N);
    cudaFree(dev_b);
    cudaFree(dev_x);
    cudaFree(dev_r);
    cudaFree(dev_rn);
    free(host_r);
    free(host_rn);
    refine_s = v2_now() - t_ref0;
  }

  for (size_t i = 0; i < count; ++i)
    if (!isfinite(x[i].x) || !isfinite(x[i].y))
      v2_fail("nonfinite_solution", N);
  cudaFree(dev32);
  free(host32);

  fprintf(stderr,
          "MSSPEC_V2_GPU method=%s n=%d nrhs=%d init_wait_s=%.6f "
          "build_s=%.6f lu_s=%.6f refine_iters=%d refine_s=%.6f "
          "gpu_build=%d early_start=%d copy_s=%.6f\n",
          v2_method_name, N, R, v2_init_wait, v2_build_s, lu_s,
          iterations, refine_s, v2_cpu_build ? 0 : 1,
          v2_thread_started ? 1 : 0, v2_copy_s);
  fflush(stderr);
}

/* =======================================================================================
 * M-GPU-ANGLE-CONTRACT: Batched GPU cross-section contraction for phddif_mi.f
 * Evaluates HARSPH + W_S + cublasCgemm(TAU_SCAT, W_S) + F_AMP dot-product per J_FIXED row.
 * ======================================================================================= */
struct V2AngleState {
  int active = 0;
  int nlm_max = 0, nlf_act = 0, nlme = 0, n_scat = 0, lmmax = 0;
  int jatlem = 1, iatts = 0, idwsph = 0, ispeed = 0;
  float zsurfe = 0.0f, gamma = 0.0f, attse_init = 0.0f, attsj = 0.0f, rsj = 1.0f;
  float vk_re = 0.0f, vk_im = 0.0f, vk2 = 0.0f;
  int cap_angles = 0;

  cuComplex *d_tau_em = nullptr;
  cuComplex *d_tau_scat = nullptr;
  float *d_xoj = nullptr, *d_yoj = nullptr, *d_zoj = nullptr, *d_roj = nullptr;
  float *d_zsurfj = nullptr, *d_ctrois1 = nullptr, *d_ujj = nullptr;
  int *d_scat_jatl = nullptr;

  float *d_th = nullptr, *d_ph = nullptr, *d_da = nullptr;
  cuComplex *d_attse = nullptr, *d_ylm = nullptr, *d_w = nullptr;
  cuComplex *d_clm = nullptr, *d_famp = nullptr;
};

static struct V2AngleState v2_ang;

__global__ void v2_k_eval_harsph_angles(
    int m_ang, int lmmax, int nlm_max, int iatts,
    float zsurfe, float gamma, float attse_init,
    const float *__restrict__ th,
    const float *__restrict__ ph,
    const float *__restrict__ da,
    cuComplex *__restrict__ attse_dir,
    cuComplex *__restrict__ ylm_flat) {
  const int ang = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (ang >= m_ang) return;

  const float theta = th[ang];
  const float phi = ph[ang];
  if (iatts == 1) {
    attse_dir[ang] = make_cuComplex(expf(-zsurfe * gamma / da[3 * ang + 2]), 0.0f);
  } else {
    attse_dir[ang] = make_cuComplex(attse_init, 0.0f);
  }

  const float sq4pi_inv = 0.282095f;
  const float sqr3_inv = 0.488602f;
  const float pi_f = 3.141593f;
  const float small_f = 0.0001f;

  float x = cosf(theta);
  if (fabsf(x) < small_f) x = 0.0f;
  if (fabsf(x + 1.0f) < small_f) x = -1.0f;
  if (fabsf(x - 1.0f) < small_f) x = 1.0f;

  cuComplex *out = ylm_flat + (size_t)ang * (size_t)nlm_max;
  out[0] = make_cuComplex(sq4pi_inv, 0.0f);
  if (lmmax >= 1) {
    float y0 = sq4pi_inv;
    float y1 = x * sqr3_inv;
    out[1 * 1 + 1 + 0] = make_cuComplex(y1, 0.0f);
    for (int l = 2; l <= lmmax; ++l) {
      const float fl = (float)l;
      const float y = 1.0f / fl;
      const float yc = x * sqrtf(4.0f - y * y) * y1 -
                       (1.0f - y) * sqrtf(1.0f + 2.0f / (fl - 1.5f)) * y0;
      out[l * l + l] = make_cuComplex(yc, 0.0f);
      y0 = y1;
      y1 = yc;
    }
  }

  const float s_term = sqrtf(fmaxf(0.0f, 1.0f - x * x));
  const float sgn_theta = (theta >= 0.0f && theta <= pi_f) ? -0.5f : 0.5f;
  float sp = 0.0f, cp = 0.0f;
  sincosf(phi, &sp, &cp);
  const float c_re = sgn_theta * s_term * cp;
  const float c_im = sgn_theta * s_term * sp;

  float c1 = 1.0f;
  float coef_re = 1.0f, coef_im = 0.0f;
  float dfsq = 1.0f;
  for (int m = 1; m <= lmmax; ++m) {
    c1 = -c1;
    const float n_re = coef_re * c_re - coef_im * c_im;
    const float n_im = coef_re * c_im + coef_im * c_re;
    coef_re = n_re;
    coef_im = n_im;
    const float fm = (float)m;
    dfsq = dfsq * sqrtf((2.0f * fm) * (2.0f * fm + 1.0f)) / fm;
    const float ymm_re = sq4pi_inv * dfsq * coef_re;
    const float ymm_im = sq4pi_inv * dfsq * coef_im;
    out[m * m + 2 * m] = make_cuComplex(ymm_re, ymm_im);
    out[m * m] = make_cuComplex(c1 * ymm_re, -c1 * ymm_im);
    if (m + 1 <= lmmax) {
      const float f3 = sqrtf((float)(2 * m + 3));
      const float ymmp_re = x * f3 * ymm_re;
      const float ymmp_im = x * f3 * ymm_im;
      const int il1 = (m + 1) * (m + 1) + (m + 1);
      out[il1 + m] = make_cuComplex(ymmp_re, ymmp_im);
      out[il1 - m] = make_cuComplex(c1 * ymmp_re, -c1 * ymmp_im);
      float yp2_re = ymm_re, yp2_im = ymm_im;
      float yp1_re = ymmp_re, yp1_im = ymmp_im;
      const float fm2 = fm * fm;
      for (int l = m + 2; l <= lmmax; ++l) {
        const float fl = (float)l;
        const float fl2 = fl * fl;
        const float denom = fl2 - fm2;
        const float ca = sqrtf((4.0f * fl2 - 1.0f) / denom);
        const float cb = sqrtf(((2.0f * fl + 1.0f) * ((fl - 1.0f) * (fl - 1.0f) - fm2)) /
                               ((2.0f * fl - 3.0f) * denom));
        const float yc_re = ca * x * yp1_re - cb * yp2_re;
        const float yc_im = ca * x * yp1_im - cb * yp2_im;
        const int il = l * l + l;
        out[il + m] = make_cuComplex(yc_re, yc_im);
        out[il - m] = make_cuComplex(c1 * yc_re, -c1 * yc_im);
        yp2_re = yp1_re; yp2_im = yp1_im;
        yp1_re = yc_re;  yp1_im = yc_im;
      }
    }
  }
}

__global__ void v2_k_eval_w_angles(
    int n_scat, int m_ang, int jatlem, int iatts, int idwsph, int ispeed,
    float gamma, float attsj, float rsj, float vk_re, float vk_im, float vk2,
    const float *__restrict__ xoj, const float *__restrict__ yoj,
    const float *__restrict__ zoj, const float *__restrict__ roj,
    const float *__restrict__ zsurfj, const float *__restrict__ ctrois1,
    const int *__restrict__ scat_jatl, const float *__restrict__ ujj_arr,
    const float *__restrict__ da, const cuComplex *__restrict__ attse_dir,
    cuComplex *__restrict__ W_out) {
  const int js = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  const int ang = (int)blockIdx.y;
  if (js >= n_scat || ang >= m_ang) return;

  const float da1 = da[3 * ang + 0];
  const float da2 = da[3 * ang + 1];
  const float da3 = da[3 * ang + 2];
  const float r = roj[js];
  const float csthjr = (xoj[js] * da1 + yoj[js] * da2 + zoj[js] * da3) / r;

  float dwter = 1.0f;
  if (!(idwsph == 1 && ispeed == 1)) {
    float u = ujj_arr[js];
    if (fabsf(zsurfj[js]) <= 0.0001f) {
      float cskz = 1.0f;
      if (fabsf(csthjr - 1.0f) > 0.0001f) {
        const float dz = da3 - ctrois1[js];
        cskz = (dz * dz) / (2.0f - 2.0f * csthjr);
      }
      u = u * (1.0f + cskz * (rsj - 1.0f));
    }
    if (idwsph != 1) dwter = expf(-vk2 * u * (1.0f - csthjr));
  }

  cuComplex wv;
  if (scat_jatl[js] == jatlem) {
    const cuComplex ae = attse_dir[ang];
    wv = make_cuComplex(ae.x * dwter, ae.y * dwter);
  } else {
    const float attcur = (iatts == 1) ? expf(-zsurfj[js] * gamma / da3) : attsj;
    const float amp = attcur * dwter * expf(vk_im * r * csthjr);
    float sp = 0.0f, cp = 0.0f;
    sincosf(-vk_re * r * csthjr, &sp, &cp);
    wv = make_cuComplex(amp * cp, amp * sp);
  }
  W_out[(size_t)js + (size_t)ang * (size_t)n_scat] = wv;
}

__global__ void v2_k_contract_famp(
    int nlm_max, int nlf_act, int nlme, int m_ang,
    const cuComplex *__restrict__ ylm_flat,
    const cuComplex *__restrict__ tau_em,
    const cuComplex *__restrict__ clm_all,
    const cuComplex *__restrict__ attse_dir,
    cuComplex *__restrict__ famp_out) {
  const int kk = (int)blockIdx.x;
  const int ang = (int)blockIdx.y;
  if (kk >= nlf_act || ang >= m_ang) return;

  __shared__ float sre[128];
  __shared__ float sim[128];
  const cuComplex *ylm = ylm_flat + (size_t)ang * (size_t)nlm_max;
  const cuComplex *clm = clm_all + ((size_t)kk + (size_t)ang * (size_t)nlf_act) * (size_t)nlm_max;
  const cuComplex *tem = tau_em + (size_t)kk * (size_t)nlme;
  const cuComplex att = attse_dir[ang];

  float acc_r = 0.0f, acc_i = 0.0f;
  for (int indh = threadIdx.x; indh < nlm_max; indh += blockDim.x) {
    const cuComplex y = ylm[indh];
    const cuComplex c = clm[indh];
    acc_r += y.x * c.x - y.y * c.y;
    acc_i += y.x * c.y + y.y * c.x;
    if (indh < nlme) {
      const cuComplex te = tem[indh];
      const float dr = y.x * te.x - y.y * te.y;
      const float di = y.x * te.y + y.y * te.x;
      acc_r += dr * att.x - di * att.y;
      acc_i += dr * att.y + di * att.x;
    }
  }
  sre[threadIdx.x] = acc_r;
  sim[threadIdx.x] = acc_i;
  __syncthreads();
  for (int s = 64; s > 0; s >>= 1) {
    if (threadIdx.x < s) {
      sre[threadIdx.x] += sre[threadIdx.x + s];
      sim[threadIdx.x] += sim[threadIdx.x + s];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    famp_out[(size_t)kk + (size_t)ang * (size_t)nlf_act] = make_cuComplex(sre[0], sim[0]);
  }
}

static void v2_ang_free_scratch(void) {
  auto cf = [](auto *&p) { if (p) { cudaFree(p); p = nullptr; } };
  cf(v2_ang.d_th); cf(v2_ang.d_ph); cf(v2_ang.d_da);
  cf(v2_ang.d_attse); cf(v2_ang.d_ylm); cf(v2_ang.d_w);
  cf(v2_ang.d_clm); cf(v2_ang.d_famp);
  v2_ang.cap_angles = 0;
}

extern "C" void msspec_v2_gpu_angles_free_(void) {
  v2_ang_free_scratch();
  auto cf = [](auto *&p) { if (p) { cudaFree(p); p = nullptr; } };
  cf(v2_ang.d_tau_em); cf(v2_ang.d_tau_scat);
  cf(v2_ang.d_xoj); cf(v2_ang.d_yoj); cf(v2_ang.d_zoj); cf(v2_ang.d_roj);
  cf(v2_ang.d_zsurfj); cf(v2_ang.d_ctrois1); cf(v2_ang.d_ujj);
  cf(v2_ang.d_scat_jatl);
  v2_ang.active = 0;
}

extern "C" void msspec_v2_gpu_angles_init_(
    const int *nlm_max, const int *nlf_act, const int *nlme, const int *n_scat,
    const int *lmmax, const int *jatlem, const int *iatts, const int *idwsph,
    const int *ispeed, const float *zsurfe, const float *gamma,
    const float *attse_init, const float *attsj, const float *rsj,
    const float *vk_re, const float *vk_im, const float *vk2,
    const cuComplex *tau_em, const cuComplex *tau_scat,
    const float *xoj, const float *yoj, const float *zoj, const float *roj,
    const float *zsurfj, const float *ctrois1, const int *scat_jatl,
    const float *ujj, int *enabled) {
  if (enabled) *enabled = 0;
  msspec_v2_gpu_angles_free_();
  if (v2_env_is("MSSPEC_V2_GPU_ANGLES", "0") || *n_scat <= 0 || *nlf_act <= 0 || *nlm_max <= 0)
    return;

  if (v2_thread_started && !v2_init_done) {
    pthread_join(v2_init_thread, NULL);
    v2_init_done = 1;
  } else if (!v2_init_done) {
    v2_init_status = v2_init_gpu();
    v2_init_done = 1;
  }
  if (v2_init_status != 0) return;

  v2_ang.nlm_max = *nlm_max;
  v2_ang.nlf_act = *nlf_act;
  v2_ang.nlme = *nlme;
  v2_ang.n_scat = *n_scat;
  v2_ang.lmmax = *lmmax;
  v2_ang.jatlem = *jatlem;
  v2_ang.iatts = *iatts;
  v2_ang.idwsph = *idwsph;
  v2_ang.ispeed = *ispeed;
  v2_ang.zsurfe = *zsurfe;
  v2_ang.gamma = *gamma;
  v2_ang.attse_init = *attse_init;
  v2_ang.attsj = *attsj;
  v2_ang.rsj = *rsj;
  v2_ang.vk_re = *vk_re;
  v2_ang.vk_im = *vk_im;
  v2_ang.vk2 = *vk2;

  const size_t ns = (size_t)v2_ang.n_scat;
  const size_t tem_bytes = (size_t)v2_ang.nlme * (size_t)v2_ang.nlf_act * sizeof(cuComplex);
  const size_t tsc_bytes = (size_t)v2_ang.nlm_max * (size_t)v2_ang.nlf_act * ns * sizeof(cuComplex);
  bool ok =
      cudaMalloc((void **)&v2_ang.d_tau_em, tem_bytes) == cudaSuccess &&
      cudaMalloc((void **)&v2_ang.d_tau_scat, tsc_bytes) == cudaSuccess &&
      cudaMalloc((void **)&v2_ang.d_xoj, ns * sizeof(float)) == cudaSuccess &&
      cudaMalloc((void **)&v2_ang.d_yoj, ns * sizeof(float)) == cudaSuccess &&
      cudaMalloc((void **)&v2_ang.d_zoj, ns * sizeof(float)) == cudaSuccess &&
      cudaMalloc((void **)&v2_ang.d_roj, ns * sizeof(float)) == cudaSuccess &&
      cudaMalloc((void **)&v2_ang.d_zsurfj, ns * sizeof(float)) == cudaSuccess &&
      cudaMalloc((void **)&v2_ang.d_ctrois1, ns * sizeof(float)) == cudaSuccess &&
      cudaMalloc((void **)&v2_ang.d_ujj, ns * sizeof(float)) == cudaSuccess &&
      cudaMalloc((void **)&v2_ang.d_scat_jatl, ns * sizeof(int)) == cudaSuccess;
  if (ok) {
    ok =
        cudaMemcpyAsync(v2_ang.d_tau_em, tau_em, tem_bytes, cudaMemcpyHostToDevice, v2_stream) == cudaSuccess &&
        cudaMemcpyAsync(v2_ang.d_tau_scat, tau_scat, tsc_bytes, cudaMemcpyHostToDevice, v2_stream) == cudaSuccess &&
        cudaMemcpyAsync(v2_ang.d_xoj, xoj, ns * sizeof(float), cudaMemcpyHostToDevice, v2_stream) == cudaSuccess &&
        cudaMemcpyAsync(v2_ang.d_yoj, yoj, ns * sizeof(float), cudaMemcpyHostToDevice, v2_stream) == cudaSuccess &&
        cudaMemcpyAsync(v2_ang.d_zoj, zoj, ns * sizeof(float), cudaMemcpyHostToDevice, v2_stream) == cudaSuccess &&
        cudaMemcpyAsync(v2_ang.d_roj, roj, ns * sizeof(float), cudaMemcpyHostToDevice, v2_stream) == cudaSuccess &&
        cudaMemcpyAsync(v2_ang.d_zsurfj, zsurfj, ns * sizeof(float), cudaMemcpyHostToDevice, v2_stream) == cudaSuccess &&
        cudaMemcpyAsync(v2_ang.d_ctrois1, ctrois1, ns * sizeof(float), cudaMemcpyHostToDevice, v2_stream) == cudaSuccess &&
        cudaMemcpyAsync(v2_ang.d_ujj, ujj, ns * sizeof(float), cudaMemcpyHostToDevice, v2_stream) == cudaSuccess &&
        cudaMemcpyAsync(v2_ang.d_scat_jatl, scat_jatl, ns * sizeof(int), cudaMemcpyHostToDevice, v2_stream) == cudaSuccess;
  }
  if (!ok) {
    cudaGetLastError();
    msspec_v2_gpu_angles_free_();
    return;
  }
  v2_ang.active = 1;
  if (enabled) *enabled = 1;
}

extern "C" void msspec_v2_gpu_angles_eval_row_(
    const int *m_ang_p,
    const float *th, const float *ph, const float *da,
    cuComplex *famp_out, cuComplex *ylm_out, cuComplex *attse_out) {
  const int m_ang = *m_ang_p;
  if (!v2_ang.active || m_ang <= 0) return;

  if (m_ang > v2_ang.cap_angles) {
    v2_ang_free_scratch();
    const int cap = (m_ang < 256) ? 256 : ((m_ang + 127) & ~127);
    const size_t n_rows = (size_t)v2_ang.nlm_max * (size_t)v2_ang.nlf_act;
    bool ok =
        cudaMalloc((void **)&v2_ang.d_th, (size_t)cap * sizeof(float)) == cudaSuccess &&
        cudaMalloc((void **)&v2_ang.d_ph, (size_t)cap * sizeof(float)) == cudaSuccess &&
        cudaMalloc((void **)&v2_ang.d_da, (size_t)cap * 3ULL * sizeof(float)) == cudaSuccess &&
        cudaMalloc((void **)&v2_ang.d_attse, (size_t)cap * sizeof(cuComplex)) == cudaSuccess &&
        cudaMalloc((void **)&v2_ang.d_ylm, (size_t)v2_ang.nlm_max * (size_t)cap * sizeof(cuComplex)) == cudaSuccess &&
        cudaMalloc((void **)&v2_ang.d_w, (size_t)v2_ang.n_scat * (size_t)cap * sizeof(cuComplex)) == cudaSuccess &&
        cudaMalloc((void **)&v2_ang.d_clm, n_rows * (size_t)cap * sizeof(cuComplex)) == cudaSuccess &&
        cudaMalloc((void **)&v2_ang.d_famp, (size_t)v2_ang.nlf_act * (size_t)cap * sizeof(cuComplex)) == cudaSuccess;
    if (!ok) v2_fail_half("angles_alloc_scratch", m_ang);
    v2_ang.cap_angles = cap;
  }

  V2_CHECK(cudaMemcpyAsync(v2_ang.d_th, th, (size_t)m_ang * sizeof(float), cudaMemcpyHostToDevice, v2_stream), "ang_th");
  V2_CHECK(cudaMemcpyAsync(v2_ang.d_ph, ph, (size_t)m_ang * sizeof(float), cudaMemcpyHostToDevice, v2_stream), "ang_ph");
  V2_CHECK(cudaMemcpyAsync(v2_ang.d_da, da, (size_t)m_ang * 3ULL * sizeof(float), cudaMemcpyHostToDevice, v2_stream), "ang_da");

  v2_k_eval_harsph_angles<<<(m_ang + 31) / 32, 32, 0, v2_stream>>>(
      m_ang, v2_ang.lmmax, v2_ang.nlm_max, v2_ang.iatts,
      v2_ang.zsurfe, v2_ang.gamma, v2_ang.attse_init,
      v2_ang.d_th, v2_ang.d_ph, v2_ang.d_da, v2_ang.d_attse, v2_ang.d_ylm);
  V2_CHECK(cudaGetLastError(), "ang_harsph");

  const dim3 wg((unsigned int)((v2_ang.n_scat + 127) / 128), (unsigned int)m_ang);
  v2_k_eval_w_angles<<<wg, 128, 0, v2_stream>>>(
      v2_ang.n_scat, m_ang, v2_ang.jatlem, v2_ang.iatts, v2_ang.idwsph, v2_ang.ispeed,
      v2_ang.gamma, v2_ang.attsj, v2_ang.rsj, v2_ang.vk_re, v2_ang.vk_im, v2_ang.vk2,
      v2_ang.d_xoj, v2_ang.d_yoj, v2_ang.d_zoj, v2_ang.d_roj,
      v2_ang.d_zsurfj, v2_ang.d_ctrois1, v2_ang.d_scat_jatl, v2_ang.d_ujj,
      v2_ang.d_da, v2_ang.d_attse, v2_ang.d_w);
  V2_CHECK(cudaGetLastError(), "ang_w");

  const int M_gemm = v2_ang.nlm_max * v2_ang.nlf_act;
  const cuComplex alpha = make_cuComplex(1.0f, 0.0f);
  const cuComplex beta = make_cuComplex(0.0f, 0.0f);
  if (cublasCgemm(v2_blas, CUBLAS_OP_N, CUBLAS_OP_N,
                  M_gemm, m_ang, v2_ang.n_scat,
                  &alpha, v2_ang.d_tau_scat, M_gemm,
                  v2_ang.d_w, v2_ang.n_scat,
                  &beta, v2_ang.d_clm, M_gemm) != CUBLAS_STATUS_SUCCESS) {
    v2_fail("ang_cublasCgemm", m_ang);
  }

  const dim3 fg((unsigned int)v2_ang.nlf_act, (unsigned int)m_ang);
  v2_k_contract_famp<<<fg, 128, 0, v2_stream>>>(
      v2_ang.nlm_max, v2_ang.nlf_act, v2_ang.nlme, m_ang,
      v2_ang.d_ylm, v2_ang.d_tau_em, v2_ang.d_clm, v2_ang.d_attse, v2_ang.d_famp);
  V2_CHECK(cudaGetLastError(), "ang_contract");

  V2_CHECK(cudaMemcpyAsync(famp_out, v2_ang.d_famp,
                           (size_t)v2_ang.nlf_act * (size_t)m_ang * sizeof(cuComplex),
                           cudaMemcpyDeviceToHost, v2_stream), "ang_famp_d2h");
  V2_CHECK(cudaMemcpyAsync(ylm_out, v2_ang.d_ylm,
                           (size_t)v2_ang.nlm_max * (size_t)m_ang * sizeof(cuComplex),
                           cudaMemcpyDeviceToHost, v2_stream), "ang_ylm_d2h");
  V2_CHECK(cudaMemcpyAsync(attse_out, v2_ang.d_attse,
                           (size_t)m_ang * sizeof(cuComplex),
                           cudaMemcpyDeviceToHost, v2_stream), "ang_attse_d2h");
  V2_CHECK(cudaStreamSynchronize(v2_stream), "ang_eval_sync");
}
