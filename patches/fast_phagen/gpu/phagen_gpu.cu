#include "../phagen_gpu_api.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <vector>

namespace {

constexpr int kMolpotNbrTile = 256;
constexpr int kMolpotChebM = 12;

__constant__ double c_molpot_rhat_d[12] = {
    9.97858923238603479e-01, 9.80785280403230431e-01, 9.46930129495105688e-01, 8.96872741532688256e-01,
    8.31469612302545236e-01, 7.51839807478977495e-01, 6.59345815100068844e-01, 5.55570233019602400e-01,
    4.42288690219001246e-01, 3.21439465303161642e-01, 1.95090322016128304e-01, 6.54031292301431727e-02
};
__constant__ float c_molpot_rhat_f[12] = {
    9.978589232e-01f, 9.807852804e-01f, 9.469301295e-01f, 8.968727415e-01f,
    8.314696123e-01f, 7.518398075e-01f, 6.593458151e-01f, 5.555702330e-01f,
    4.422886902e-01f, 3.214394653e-01f, 1.950903220e-01f, 6.540312923e-02f
};
__constant__ double c_molpot_dct_d[144] = {
    8.33333333333333287e-02, 8.33333333333333287e-02, 8.33333333333333287e-02, 8.33333333333333287e-02, 8.33333333333333287e-02, 8.33333333333333287e-02, 8.33333333333333287e-02, 8.33333333333333287e-02, 8.33333333333333287e-02, 8.33333333333333287e-02, 8.33333333333333287e-02, 8.33333333333333287e-02,
    1.65240810228968388e-01, 1.53979922085214438e-01, 1.32225556715205861e-01, 1.01460238168120109e-01, 6.37805720608483062e-02, 2.17543653700086534e-02, -2.17543653700085979e-02, -6.37805720608482507e-02, -1.01460238168120109e-01, -1.32225556715205833e-01, -1.53979922085214438e-01, -1.65240810228968388e-01,
    1.60987637714844700e-01, 1.17851130197757920e-01, 4.31365075170868223e-02, -4.31365075170867668e-02, -1.17851130197757906e-01, -1.60987637714844672e-01, -1.60987637714844700e-01, -1.17851130197757975e-01, -4.31365075170867668e-02, 4.31365075170867113e-02, 1.17851130197757892e-01, 1.60987637714844672e-01,
    1.53979922085214438e-01, 6.37805720608483062e-02, -6.37805720608482507e-02, -1.53979922085214438e-01, -1.53979922085214493e-01, -6.37805720608483895e-02, 6.37805720608481952e-02, 1.53979922085214410e-01, 1.53979922085214493e-01, 6.37805720608484034e-02, -6.37805720608483062e-02, -1.53979922085214382e-01,
    1.44337567297406433e-01, 1.02053899928946095e-17, -1.44337567297406405e-01, -1.44337567297406461e-01, -3.06161699786838240e-17, 1.44337567297406322e-01, 1.44337567297406433e-01, 1.99056686581160583e-16, -1.44337567297406461e-01, -1.44337567297406516e-01, -7.14377299502622684e-17, 1.44337567297406294e-01,
    1.32225556715205861e-01, -6.37805720608482507e-02, -1.65240810228968416e-01, -2.17543653700087471e-02, 1.53979922085214410e-01, 1.01460238168120165e-01, -1.01460238168119846e-01, -1.53979922085214549e-01, 2.17543653700083550e-02, 1.65240810228968360e-01, 6.37805720608484450e-02, -1.32225556715205778e-01,
    1.17851130197757920e-01, -1.17851130197757906e-01, -1.17851130197757975e-01, 1.17851130197757892e-01, 1.17851130197758058e-01, -1.17851130197757781e-01, -1.17851130197758072e-01, 1.17851130197757753e-01, 1.17851130197758086e-01, -1.17851130197757739e-01, -1.17851130197757892e-01, 1.17851130197757725e-01,
    1.01460238168120109e-01, -1.53979922085214438e-01, -2.17543653700087471e-02, 1.65240810228968416e-01, -6.37805720608483062e-02, -1.32225556715205861e-01, 1.32225556715205805e-01, 6.37805720608484450e-02, -1.65240810228968360e-01, 2.17543653700083134e-02, 1.53979922085214577e-01, -1.01460238168119776e-01,
    8.33333333333333426e-02, -1.66666666666666657e-01, 8.33333333333332177e-02, 8.33333333333334259e-02, -1.66666666666666657e-01, 8.33333333333329263e-02, 8.33333333333333148e-02, -1.66666666666666657e-01, 8.33333333333333981e-02, 8.33333333333336063e-02, -1.66666666666666657e-01, 8.33333333333328430e-02,
    6.37805720608483062e-02, -1.53979922085214493e-01, 1.53979922085214410e-01, -6.37805720608483062e-02, -6.37805720608484172e-02, 1.53979922085214438e-01, -1.53979922085214382e-01, 6.37805720608477095e-02, 6.37805720608484727e-02, -1.53979922085214604e-01, 1.53979922085214466e-01, -6.37805720608476540e-02,
    4.31365075170868223e-02, -1.17851130197757975e-01, 1.60987637714844728e-01, -1.60987637714844617e-01, 1.17851130197757753e-01, -4.31365075170866488e-02, -4.31365075170874260e-02, 1.17851130197758308e-01, -1.60987637714844839e-01, 1.60987637714844589e-01, -1.17851130197757684e-01, 4.31365075170865586e-02,
    2.17543653700086534e-02, -6.37805720608483895e-02, 1.01460238168120165e-01, -1.32225556715205861e-01, 1.53979922085214438e-01, -1.65240810228968388e-01, 1.65240810228968360e-01, -1.53979922085214271e-01, 1.32225556715205750e-01, -1.01460238168120220e-01, 6.37805720608481813e-02, -2.17543653700082162e-02
};
__constant__ float c_molpot_dct_f[144] = {
    8.333333333e-02f, 8.333333333e-02f, 8.333333333e-02f, 8.333333333e-02f, 8.333333333e-02f, 8.333333333e-02f, 8.333333333e-02f, 8.333333333e-02f, 8.333333333e-02f, 8.333333333e-02f, 8.333333333e-02f, 8.333333333e-02f,
    1.652408102e-01f, 1.539799221e-01f, 1.322255567e-01f, 1.014602382e-01f, 6.378057206e-02f, 2.175436537e-02f, -2.175436537e-02f, -6.378057206e-02f, -1.014602382e-01f, -1.322255567e-01f, -1.539799221e-01f, -1.652408102e-01f,
    1.609876377e-01f, 1.178511302e-01f, 4.313650752e-02f, -4.313650752e-02f, -1.178511302e-01f, -1.609876377e-01f, -1.609876377e-01f, -1.178511302e-01f, -4.313650752e-02f, 4.313650752e-02f, 1.178511302e-01f, 1.609876377e-01f,
    1.539799221e-01f, 6.378057206e-02f, -6.378057206e-02f, -1.539799221e-01f, -1.539799221e-01f, -6.378057206e-02f, 6.378057206e-02f, 1.539799221e-01f, 1.539799221e-01f, 6.378057206e-02f, -6.378057206e-02f, -1.539799221e-01f,
    1.443375673e-01f, 1.020538999e-17f, -1.443375673e-01f, -1.443375673e-01f, -3.061616998e-17f, 1.443375673e-01f, 1.443375673e-01f, 1.990566866e-16f, -1.443375673e-01f, -1.443375673e-01f, -7.143772995e-17f, 1.443375673e-01f,
    1.322255567e-01f, -6.378057206e-02f, -1.652408102e-01f, -2.175436537e-02f, 1.539799221e-01f, 1.014602382e-01f, -1.014602382e-01f, -1.539799221e-01f, 2.175436537e-02f, 1.652408102e-01f, 6.378057206e-02f, -1.322255567e-01f,
    1.178511302e-01f, -1.178511302e-01f, -1.178511302e-01f, 1.178511302e-01f, 1.178511302e-01f, -1.178511302e-01f, -1.178511302e-01f, 1.178511302e-01f, 1.178511302e-01f, -1.178511302e-01f, -1.178511302e-01f, 1.178511302e-01f,
    1.014602382e-01f, -1.539799221e-01f, -2.175436537e-02f, 1.652408102e-01f, -6.378057206e-02f, -1.322255567e-01f, 1.322255567e-01f, 6.378057206e-02f, -1.652408102e-01f, 2.175436537e-02f, 1.539799221e-01f, -1.014602382e-01f,
    8.333333333e-02f, -1.666666667e-01f, 8.333333333e-02f, 8.333333333e-02f, -1.666666667e-01f, 8.333333333e-02f, 8.333333333e-02f, -1.666666667e-01f, 8.333333333e-02f, 8.333333333e-02f, -1.666666667e-01f, 8.333333333e-02f,
    6.378057206e-02f, -1.539799221e-01f, 1.539799221e-01f, -6.378057206e-02f, -6.378057206e-02f, 1.539799221e-01f, -1.539799221e-01f, 6.378057206e-02f, 6.378057206e-02f, -1.539799221e-01f, 1.539799221e-01f, -6.378057206e-02f,
    4.313650752e-02f, -1.178511302e-01f, 1.609876377e-01f, -1.609876377e-01f, 1.178511302e-01f, -4.313650752e-02f, -4.313650752e-02f, 1.178511302e-01f, -1.609876377e-01f, 1.609876377e-01f, -1.178511302e-01f, 4.313650752e-02f,
    2.175436537e-02f, -6.378057206e-02f, 1.014602382e-01f, -1.322255567e-01f, 1.539799221e-01f, -1.652408102e-01f, 1.652408102e-01f, -1.539799221e-01f, 1.322255567e-01f, -1.014602382e-01f, 6.378057206e-02f, -2.175436537e-02f
};

__device__ __forceinline__ double gpu_clenshaw12_d(double t, const double* c) {
    const double two_t = 2.0 * t;
    double b1 = 0.0, b2 = 0.0;
    #pragma unroll
    for (int k = 11; k >= 1; --k) {
        const double b0 = c[k] + two_t * b1 - b2;
        b2 = b1;
        b1 = b0;
    }
    return c[0] + t * b1 - b2;
}

__device__ __forceinline__ float gpu_clenshaw12_f(float t, const float* c) {
    const float two_t = 2.0f * t;
    float b1 = 0.0f, b2 = 0.0f;
    #pragma unroll
    for (int k = 11; k >= 1; --k) {
        const float b0 = c[k] + two_t * b1 - b2;
        b2 = b1;
        b1 = b0;
    }
    return c[0] + t * b1 - b2;
}

constexpr int kContWarpsPerBlock = 4;
constexpr int kContThreads = kContWarpsPerBlock * 32;
constexpr int kContStepTile = 32;

constexpr double kPi = 3.14159265358979323846264338;
constexpr double kFsc = 7.29735e-3;
constexpr double kFscs4 = 1.331283e-5;
constexpr double kOtVxc = static_cast<double>(1.0f / 3.0f);
constexpr double kEpsVxc = static_cast<double>(1.0e-3f);
constexpr double kEtaVxc = static_cast<double>(1.0e-3f);

inline size_t align256(size_t n) {
    return (n + 255ULL) & ~255ULL;
}

template <typename T>
inline void place_ptr(char* base, size_t& cur, T*& ptr, size_t bytes) {
    if (base != nullptr) {
        ptr = reinterpret_cast<T*>(base + cur);
    }
    cur += align256(bytes > 0 ? bytes : 1ULL);
}

inline void clear_cuda_error() {
    (void)cudaGetLastError();
}

inline bool check_cuda(cudaError_t err, const char* what) {
    if (err == cudaSuccess) return true;
    std::fprintf(stderr, "PHAGEN GPU error (%s): %s\n", what, cudaGetErrorString(err));
    clear_cuda_error();
    return false;
}

inline bool env_is_true_gpu(const char* name) {
    const char* v = std::getenv(name);
    if (!v) return false;
    return (v[0] == '1' && v[1] == '\0') || std::strcmp(v, "true") == 0 ||
           std::strcmp(v, "TRUE") == 0 || std::strcmp(v, "yes") == 0;
}

inline int resolve_precision_mode(int precision_mode) {
    if (precision_mode < PHAGEN_PRECISION_DOUBLE || precision_mode > PHAGEN_PRECISION_SINGLE) {
        return -1;
    }
    if (precision_mode == PHAGEN_PRECISION_MIXED && env_is_true_gpu("MSSPEC_PHAGEN_FP64")) {
        return PHAGEN_PRECISION_DOUBLE;
    }
    return precision_mode;
}

inline size_t env_gpu_maxgb_bytes() {
    const char* v = std::getenv("MSSPEC_PHAGEN_GPU_MAXGB");
    if (!v) return 0;
    while (*v && std::isspace(static_cast<unsigned char>(*v))) ++v;
    if (*v == '\0') return 0;
    char* endp = nullptr;
    errno = 0;
    const double gb = std::strtod(v, &endp);
    if (errno == ERANGE || endp == v) return 0;
    while (*endp && std::isspace(static_cast<unsigned char>(*endp))) ++endp;
    if (*endp != '\0' || !std::isfinite(gb) || gb <= 0.0) return 0;
    const double bytes_d = gb * 1.0e9;
    if (bytes_d >= static_cast<double>(std::numeric_limits<size_t>::max())) {
        return std::numeric_limits<size_t>::max();
    }
    const size_t bytes = static_cast<size_t>(bytes_d);
    return (bytes == 0) ? 1 : bytes;
}

/* Persistent GPU arena and async stream */
struct GpuSession {
    std::mutex mtx;
    bool device_ok = false;
    bool stream_ok = false;
    cudaStream_t stream = nullptr;
    char* d_arena = nullptr;
    size_t d_arena_cap = 0;
    size_t peak_run_bytes = 0;

    bool ensure_stream() {
        if (stream_ok && stream != nullptr) return true;
        if (!check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create stream")) {
            stream = nullptr;
            stream_ok = false;
            return false;
        }
        stream_ok = true;
        return true;
    }

    bool query_budget(size_t vram_limit_bytes, size_t& out_budget) {
        size_t fb = 0, tb = 0;
        cudaError_t err = cudaMemGetInfo(&fb, &tb);
        if (err != cudaSuccess) {
            clear_cuda_error();
            return false;
        }
        // Account for already-owned d_arena in VRAM
        const size_t eff_free = fb + d_arena_cap;
        const size_t safe_free = static_cast<size_t>(0.95 * static_cast<double>(eff_free));
        const size_t eff_limit = (vram_limit_bytes > 0) ? vram_limit_bytes : env_gpu_maxgb_bytes();
        out_budget = (eff_limit > 0)
            ? std::min(eff_limit, safe_free)
            : static_cast<size_t>(0.85 * static_cast<double>(eff_free));
        if (d_arena != nullptr && d_arena_cap > out_budget) {
            if (stream_ok && stream != nullptr) cudaStreamSynchronize(stream);
            cudaFree(d_arena);
            d_arena = nullptr;
            d_arena_cap = 0;
        }
        return true;
    }

    char* ensure_device_arena(size_t need, size_t budget) {
        if (need > peak_run_bytes) peak_run_bytes = need;
        if (d_arena != nullptr && (d_arena_cap < need || d_arena_cap > budget)) {
            if (stream_ok && stream != nullptr) cudaStreamSynchronize(stream);
            cudaFree(d_arena);
            d_arena = nullptr;
            d_arena_cap = 0;
        }
        if (need > budget) return nullptr;
        if (d_arena != nullptr) return d_arena;
        size_t alloc_sz = need;
        if (!check_cuda(cudaMalloc(&d_arena, alloc_sz), "arena cudaMalloc")) {
            d_arena = nullptr;
            d_arena_cap = 0;
            return nullptr;
        }
        d_arena_cap = alloc_sz;
        return d_arena;
    }

    void trim_session() {
        if (stream_ok && stream != nullptr) {
            cudaStreamSynchronize(stream);
        }
        // Keep <= 64 MB warm for repeated small/medium calls; release huge arenas before SPEC
        constexpr size_t kWarmCap = 64ULL << 20;
        if (d_arena != nullptr && d_arena_cap > kWarmCap) {
            cudaFree(d_arena);
            d_arena = nullptr;
            d_arena_cap = 0;
        }
    }
};

GpuSession& gpu_session() {
    static GpuSession s;
    return s;
}

__device__ __forceinline__ double2 load_double2_ldg(const double2* ptr) {
    double2 v;
    v.x = __ldg(&ptr->x);
    v.y = __ldg(&ptr->y);
    return v;
}

__device__ __forceinline__ double2 cadd(double2 a, double2 b) {
    return make_double2(a.x + b.x, a.y + b.y);
}

__device__ __forceinline__ double2 csub(double2 a, double2 b) {
    return make_double2(a.x - b.x, a.y - b.y);
}

__device__ __forceinline__ double2 cscale(double2 a, double s) {
    return make_double2(a.x * s, a.y * s);
}

__device__ __forceinline__ double2 cmul(double2 a, double2 b) {
    return make_double2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

__device__ __forceinline__ double2 cdiv(double2 a, double2 b) {
    if (fabs(b.x) >= fabs(b.y)) {
        const double r = b.y / b.x;
        const double inv_denom = 1.0 / (b.x + r * b.y);
        return make_double2((a.x + a.y * r) * inv_denom, (a.y - a.x * r) * inv_denom);
    } else {
        const double r = b.x / b.y;
        const double inv_denom = 1.0 / (b.y + r * b.x);
        return make_double2((a.x * r + a.y) * inv_denom, (a.y * r - a.x) * inv_denom);
    }
}

/* Fast FP32-seed + 2-iteration Newton-Raphson reciprocal for O(1) Numerov denominator */
__device__ __forceinline__ double2 cdiv_numerov(double2 a, double2 b) {
    const double n2 = b.x * b.x + b.y * b.y;
    double y = static_cast<double>(__frcp_rn(static_cast<float>(n2)));
    y = y * (2.0 - n2 * y);
    y = y * (2.0 - n2 * y);
    return make_double2((a.x * b.x + a.y * b.y) * y,
                        (a.y * b.x - a.x * b.y) * y);
}

__device__ __forceinline__ double cabs2(double2 a) {
    return a.x * a.x + a.y * a.y;
}

__device__ __forceinline__ double cabs_d(double2 a) {
    return hypot(a.x, a.y);
}

__device__ __forceinline__ double2 csqrt_d(double2 z) {
    const double r = hypot(z.x, z.y);
    if (r == 0.0) return make_double2(0.0, 0.0);
    if (z.x >= 0.0) {
        const double u = sqrt(0.5 * (r + z.x));
        return make_double2(u, 0.5 * z.y / u);
    } else {
        double v = sqrt(0.5 * (r - z.x));
        if (z.y < 0.0) v = -v;
        return make_double2(0.5 * z.y / v, v);
    }
}

__device__ __forceinline__ double2 csin_d(double2 z) {
    double sx, cx;
    sincos(z.x, &sx, &cx);
    return make_double2(sx * cosh(z.y), cx * sinh(z.y));
}

__device__ __forceinline__ double2 ccos_d(double2 z) {
    double sx, cx;
    sincos(z.x, &sx, &cx);
    return make_double2(cx * cosh(z.y), -sx * sinh(z.y));
}

__device__ __forceinline__ float2 cadd_f(float2 a, float2 b) {
    return make_float2(a.x + b.x, a.y + b.y);
}

__device__ __forceinline__ float2 csub_f(float2 a, float2 b) {
    return make_float2(a.x - b.x, a.y - b.y);
}

__device__ __forceinline__ float2 cscale_f(float2 a, float s) {
    return make_float2(a.x * s, a.y * s);
}

__device__ __forceinline__ float2 cmul_f(float2 a, float2 b) {
    return make_float2(fmaf(a.x, b.x, -a.y * b.y), fmaf(a.x, b.y, a.y * b.x));
}

/* Balanced-magnitude FP32 complex reciprocal division using 1 Newton-Raphson step on __frcp_rn */
__device__ __forceinline__ float2 cdiv_f(float2 a, float2 b) {
    const float n2 = fmaf(b.x, b.x, b.y * b.y);
    float inv = __frcp_rn(n2);
    inv = inv * fmaf(-n2, inv, 2.0f);
    return make_float2(fmaf(a.x, b.x, a.y * b.y) * inv,
                       fmaf(a.y, b.x, -a.x * b.y) * inv);
}

/* ===================== MOLPOT KERNELS ===================== */

struct SpMolpotMeta {
    double r1;
    double inv_r1;
    double inv_40r1;
    double r439;
    double c_rv;
    double r_z1_cut;
    double snlo_rv_439;
    double snlo_rv_440;
    double snlo_roq_440;
    float r1_f;
    float inv_r1_f;
    float inv_40r1_f;
    float r439_f;
    float c_rv_f;
    float r_z1_cut_f;
    float snlo_rv_439_f;
    float snlo_roq_439_f;
    float snlo_rv_440_f;
    float snlo_roq_440_f;
};

__device__ __forceinline__ int find_j_start_rad_d(const double* __restrict__ rad_a, int imax, double r_tail) {
    if (r_tail <= 0.0 || imax <= 1) return 1;
    if (r_tail >= rad_a[imax - 1]) return imax;
    int lo = 1, hi = imax;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (rad_a[mid] > r_tail) hi = mid;
        else lo = mid + 1;
    }
    return lo;
}

__device__ __forceinline__ int find_j_ge_rad_d(const double* __restrict__ rad_a, int imax, double x) {
    if (x <= 0.0 || imax <= 1) return 1;
    if (x > rad_a[imax - 1]) return imax;
    int lo = 1, hi = imax;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (rad_a[mid] >= x) hi = mid;
        else lo = mid + 1;
    }
    return lo;
}

/* Exact FP64 MINTERP with division-free dyadic index and reciprocal inv_h */
__device__ __forceinline__ void device_minterp_pair_f64(
    double x,
    const double* __restrict__ rad,
    const double* __restrict__ z1,
    const double* __restrict__ z2,
    double inv_r1,
    double inv_40r1,
    bool do_z2,
    double& out1,
    double& out2) {
    const double r1 = rad[1];
    if (x < r1) { out1 = 0.0; out2 = 0.0; return; }
    if (x == r1) { out1 = z1[1]; out2 = do_z2 ? z2[1] : 0.0; return; }
    const double r439 = rad[439];
    if (x > r439) { out1 = z1[440]; out2 = do_z2 ? z2[440] : 0.0; return; }
    if (x == r439) { out1 = z1[439]; out2 = do_z2 ? z2[439] : 0.0; return; }

    const double u = x * inv_r1;
    int b = 0;
    if (u > 40.0) {
        const double t = x * inv_40r1 + 1.0;
        b = (__double2hiint(t) >> 20) - 1023;
        if (b < 0) b = 0;
        if (b > 10) b = 10;
    }
    const double base_u = 40.0 * static_cast<double>((1 << b) - 1);
    const double inv_pow2 = __hiloint2double((1023 - b) << 20, 0);
    int idx = 40 * b + static_cast<int>((u - base_u) * inv_pow2);
    if (idx < 1) idx = 1;
    if (idx > 438) idx = 438;

    if (rad[idx] > x || rad[idx + 1] <= x) {
        if (idx > 1 && rad[idx] > x && rad[idx - 1] <= x) {
            idx -= 1;
        } else if (idx < 438 && rad[idx + 1] <= x && (idx + 1 == 438 || rad[idx + 2] > x)) {
            idx += 1;
        } else {
            int lo = 1, hi = 438;
            while (lo < hi) {
                const int mid = (lo + hi + 1) >> 1;
                if (rad[mid] <= x) lo = mid;
                else hi = mid - 1;
            }
            idx = lo;
        }
    }

    if (x == rad[idx]) {
        out1 = z1[idx];
        out2 = do_z2 ? z2[idx] : 0.0;
        return;
    }

    const int block_idx = idx / 40;
    const double inv_hb = inv_r1 * __hiloint2double((1023 - block_idx) << 20, 0);
    int i0, i1, i2, i3;
    double p;
    const int mod40 = idx - 40 * block_idx;
    if (idx >= 40 && mod40 == 0) {
        i0 = idx - 2; i1 = idx; i2 = idx + 1; i3 = idx + 2;
        p = (x - rad[idx]) * inv_hb;
    } else if (mod40 == 39) {
        i0 = idx - 3; i1 = idx - 1; i2 = idx + 1; i3 = idx + 2;
        p = (x - rad[idx - 1]) * (0.5 * inv_hb);
    } else {
        i0 = idx - 1; i1 = idx; i2 = idx + 1; i3 = idx + 2;
        p = (x - rad[idx]) * inv_hb;
    }

    const double c0 = -p * (p - 1.0) * (p - 2.0) * (1.0 / 6.0);
    const double c1 = (p * p - 1.0) * (p - 2.0) * 0.5;
    const double c2 = -p * (p + 1.0) * (p - 2.0) * 0.5;
    const double c3 = p * (p * p - 1.0) * (1.0 / 6.0);

    out1 = c0 * z1[i0] + c1 * z1[i1] + c2 * z1[i2] + c3 * z1[i3];
    out2 = do_z2 ? (c0 * z2[i0] + c1 * z2[i1] + c2 * z2[i2] + c3 * z2[i3]) : 0.0;
}

/* Hybrid FP64-base + cubic-Horner MINTERP:
   - j < 64 (or full_fp64): pure FP64 cubic Horner -> exact 1e-15 at small r
   - j >= 64: FP64 base a0 + FP32 delta t*(a1 + t*(a2 + t*a3)) -> ~1e-10 with FP32 speed */
__device__ __forceinline__ void device_minterp_pair_hybrid(
    double x,
    const double* __restrict__ rad,
    const double* __restrict__ xref,
    const double* __restrict__ rv_a0,
    const double* __restrict__ roq_a0,
    const float* __restrict__ rv_a1_f,
    const float* __restrict__ rv_a2_f,
    const float* __restrict__ rv_a3_f,
    const float* __restrict__ roq_a1_f,
    const float* __restrict__ roq_a2_f,
    const float* __restrict__ roq_a3_f,
    const SpMolpotMeta& meta,
    bool do_z2,
    double& out_rv,
    double& out_roq) {
    if (x < meta.r1) {
        out_rv = 0.0;
        out_roq = 0.0;
        return;
    }
    if (x > meta.r439) {
        out_rv = meta.snlo_rv_440;
        out_roq = do_z2 ? meta.snlo_roq_440 : 0.0;
        return;
    }

    const float x_f = static_cast<float>(x);
    const float u = x_f * meta.inv_r1_f;
    int b = 0;
    if (u > 40.0f) {
        const float t = x_f * meta.inv_40r1_f + 1.0f;
        b = (__float_as_int(t) >> 23) - 127;
        if (b < 0) b = 0;
        if (b > 10) b = 10;
    }
    const float base_u = 40.0f * static_cast<float>((1 << b) - 1);
    const float inv_pow2 = __int_as_float((127 - b) << 23);
    int idx = 40 * b + static_cast<int>((u - base_u) * inv_pow2);
    if (idx < 1) idx = 1;
    if (idx > 438) idx = 438;
    if (rad[idx] > x || rad[idx + 1] <= x) {
        if (idx > 1 && rad[idx] > x && rad[idx - 1] <= x) {
            idx -= 1;
        } else if (idx < 438 && rad[idx + 1] <= x && (idx + 1 == 438 || rad[idx + 2] > x)) {
            idx += 1;
        } else {
            int lo = 1, hi = 438;
            while (lo < hi) {
                const int mid = (lo + hi + 1) >> 1;
                if (rad[mid] <= x) lo = mid;
                else hi = mid - 1;
            }
            idx = lo;
        }
    }

    const double t_d = x - xref[idx];
    const float t_f = static_cast<float>(t_d);
    const float adj_d = t_f * (rv_a1_f[idx] + t_f * (rv_a2_f[idx] + t_f * rv_a3_f[idx]));
    out_rv = rv_a0[idx] + static_cast<double>(adj_d) + meta.c_rv * x;
    if (do_z2) {
        const float roq_d = t_f * (roq_a1_f[idx] + t_f * (roq_a2_f[idx] + t_f * roq_a3_f[idx]));
        out_roq = roq_a0[idx] + static_cast<double>(roq_d);
    } else {
        out_roq = 0.0;
    }
}

__global__ void kernel_molpot_fp64(
    int n_species,
    int use_molpot_cheb,
    int use_molpot_z3,
    const SpMolpotMeta* __restrict__ sp_meta,
    const double* __restrict__ sp_rad,
    const double* __restrict__ sp_rv,
    const double* __restrict__ sp_ro,
    const double* __restrict__ sp_snlo_rv,
    const double* __restrict__ sp_snlo_roq,
    int n_centers,
    const int* __restrict__ center_sp,
    const int* __restrict__ center_imax,
    const double* __restrict__ center_tail_slope,
    const int* __restrict__ center_nbr_off,
    const int* __restrict__ center_z1_end,
    const int* __restrict__ nbr_sp,
    const double* __restrict__ nbr_dist,
    const int* __restrict__ nbr_mult,
    double* __restrict__ out_zpalph,
    double* __restrict__ out_rototl) {
    const int c = blockIdx.x;
    if (c >= n_centers) return;

    const int tid = threadIdx.x;
    const int bdim = blockDim.x;
    const int sp_a = center_sp[c];
    const int imax = center_imax[c];
    const double tail_slope = center_tail_slope[c];
    const int nbr_begin = center_nbr_off[c];
    const int z1_end = center_z1_end[c];
    const int nbr_end = center_nbr_off[c + 1];

    const int s_tile_cap = (n_species < 2) ? n_species : 2;
    extern __shared__ char smem_raw[];
    double* sh_rad = reinterpret_cast<double*>(smem_raw);
    double* sh_rv_int = sh_rad + static_cast<size_t>(s_tile_cap) * 441;
    double* sh_roq_int = sh_rv_int + static_cast<size_t>(s_tile_cap) * 441;
    double* sh_rad_a = sh_roq_int + static_cast<size_t>(s_tile_cap) * 441;
    double* sh_nbr_dist = sh_rad_a + 441;
    double* sh_diff_slope = sh_nbr_dist + kMolpotNbrTile;
    double* sh_diff_const = sh_diff_slope + 442;
    double* sh_cheb_rv = sh_diff_const + 442;
    double* sh_cheb_ro = sh_cheb_rv + kMolpotChebM;
    double* sh_cheb_crv = sh_cheb_ro + kMolpotChebM;
    double* sh_cheb_cro = sh_cheb_crv + kMolpotChebM;
    int* sh_nbr_sp = reinterpret_cast<int*>(sh_cheb_cro + kMolpotChebM);
    int* sh_nbr_mult = sh_nbr_sp + kMolpotNbrTile;
    int* sh_nbr_jstart = sh_nbr_mult + kMolpotNbrTile;
    int* sh_far_idx = sh_nbr_jstart + kMolpotNbrTile;
    int* sh_far_cnt = sh_far_idx + kMolpotNbrTile;
    int* sh_has_far = sh_far_cnt + 1;

    for (int e = tid; e < 441; e += bdim) {
        sh_rad_a[e] = __ldg(&sp_rad[static_cast<size_t>(sp_a) * 441 + e]);
    }
    for (int e = tid; e < 442; e += bdim) {
        sh_diff_slope[e] = 0.0;
        sh_diff_const[e] = 0.0;
    }
    if (tid < kMolpotChebM) {
        sh_cheb_rv[tid] = 0.0;
        sh_cheb_ro[tid] = 0.0;
    }
    if (tid == 0) {
        *sh_far_cnt = 0;
        *sh_has_far = 0;
    }
    __syncthreads();

    const int j0 = tid;
    const int j1 = tid + bdim;
    const double r_j0 = (j0 < imax) ? sh_rad_a[j0] : 0.0;
    const double r_j1 = (j1 < imax) ? sh_rad_a[j1] : 0.0;
    const double r_max_a = sh_rad_a[imax - 1];
    const bool cheb_active = (use_molpot_cheb != 0) && (imax >= 64);
    double acc_rv_0 = 0.0, acc_ro_0 = 0.0;
    double acc_rv_1 = 0.0, acc_ro_1 = 0.0;
    const bool active_0 = (j0 >= 1 && j0 < imax);
    const bool active_1 = (j1 >= 1 && j1 < imax);
    const int warp_max_j0 = tid | 31;
    const int warp_max_j1 = (tid + bdim) | 31;
    const int cheb_lanes = bdim / kMolpotChebM;
    const int cheb_threads = cheb_lanes * kMolpotChebM;
    const int my_m = (tid < cheb_threads) ? (tid % kMolpotChebM) : 0;
    const int my_lane = tid / kMolpotChebM;
    double reg_cheb_rv = 0.0, reg_cheb_ro = 0.0;

    for (int s0 = 0; s0 < n_species; s0 += s_tile_cap) {
        const int s_cnt = min(s_tile_cap, n_species - s0);
        const int total_sp_elems = s_cnt * 441;
        for (int e = tid; e < total_sp_elems; e += bdim) {
            const int s_loc = e / 441;
            const int r_idx = e - s_loc * 441;
            const size_t g_idx = static_cast<size_t>(s0 + s_loc) * 441 + r_idx;
            sh_rad[e] = __ldg(&sp_rad[g_idx]);
            sh_rv_int[e] = __ldg(&sp_snlo_rv[g_idx]);
            sh_roq_int[e] = __ldg(&sp_snlo_roq[g_idx]);
        }
        __syncthreads();

        // Zone 1 loop
        for (int k_base = nbr_begin; k_base < z1_end; k_base += kMolpotNbrTile) {
            const int tile_len = min(kMolpotNbrTile, z1_end - k_base);
            if (tid < tile_len) {
                const int gk = k_base + tid;
                const int sp_b = __ldg(&nbr_sp[gk]);
                const double ap = __ldg(&nbr_dist[gk]);
                const int mult = __ldg(&nbr_mult[gk]);
                sh_nbr_sp[tid] = sp_b;
                sh_nbr_dist[tid] = ap;
                sh_nbr_mult[tid] = mult;
                int js = 1;
                if (sp_b >= s0 && sp_b < s0 + s_cnt) {
                    const SpMolpotMeta m = sp_meta[sp_b];
                    const bool in_cheb_z1 = cheb_active && (ap >= 1.4 * r_max_a) && (ap + r_max_a <= m.r439) &&
                                            ((use_molpot_z3 != 0) || (ap <= m.r_z1_cut));
                    if (in_cheb_z1) {
                        js = imax;
                        const int fslot = atomicAdd(sh_far_cnt, 1);
                        sh_far_idx[fslot] = tid;
                    } else if (ap > m.r_z1_cut && ap + r_max_a <= m.r439) {
                        js = find_j_start_rad_d(sh_rad_a, imax, ap - m.r_z1_cut);
                        if (js > 1 && m.c_rv != 0.0) {
                            const double s = m.c_rv * static_cast<double>(mult) / ap;
                            atomicAdd(&sh_diff_slope[1], s);
                            atomicAdd(&sh_diff_slope[js], -s);
                        }
                    }
                }
                sh_nbr_jstart[tid] = js;
            }
            __syncthreads();

            const int n_far_tile = *sh_far_cnt;
            if (n_far_tile > 0) {
                if (use_molpot_z3 != 0) {
                    if (tid < cheb_threads) {
                        const double rm = r_max_a * c_molpot_rhat_d[my_m];
                        for (int f = my_lane; f < n_far_tile; f += cheb_lanes) {
                            const int t = sh_far_idx[f];
                            const int sp_b = sh_nbr_sp[t];
                            const int s_off = (sp_b - s0) * 441;
                            const SpMolpotMeta m = sp_meta[sp_b];
                            const double ap = sh_nbr_dist[t];
                            double v1_rv, v1_ro, v2_rv, v2_ro;
                            device_minterp_pair_f64(ap + rm, sh_rad + s_off, sh_rv_int + s_off, sh_roq_int + s_off, m.inv_r1, m.inv_40r1, true, v1_rv, v1_ro);
                            device_minterp_pair_f64(fabs(ap - rm), sh_rad + s_off, sh_rv_int + s_off, sh_roq_int + s_off, m.inv_r1, m.inv_40r1, true, v2_rv, v2_ro);
                            const double weight = (static_cast<double>(sh_nbr_mult[t]) / (2.0 * ap)) / rm;
                            reg_cheb_rv += weight * (v1_rv - v2_rv);
                            reg_cheb_ro += weight * (v1_ro - v2_ro);
                        }
                    }
                } else {
                    const int total_w = n_far_tile * kMolpotChebM;
                    for (int w = tid; w < total_w; w += bdim) {
                        const int f = w / kMolpotChebM;
                        const int m_node = w - f * kMolpotChebM;
                        const int t = sh_far_idx[f];
                        const int sp_b = sh_nbr_sp[t];
                        const int s_off = (sp_b - s0) * 441;
                        const SpMolpotMeta m = sp_meta[sp_b];
                        const double ap = sh_nbr_dist[t];
                        const double rm = r_max_a * c_molpot_rhat_d[m_node];
                        double v1_rv, v1_ro, v2_rv, v2_ro;
                        device_minterp_pair_f64(ap + rm, sh_rad + s_off, sh_rv_int + s_off, sh_roq_int + s_off, m.inv_r1, m.inv_40r1, true, v1_rv, v1_ro);
                        device_minterp_pair_f64(fabs(ap - rm), sh_rad + s_off, sh_rv_int + s_off, sh_roq_int + s_off, m.inv_r1, m.inv_40r1, true, v2_rv, v2_ro);
                        const double weight = (static_cast<double>(sh_nbr_mult[t]) / (2.0 * ap)) / rm;
                        atomicAdd(&sh_cheb_rv[m_node], weight * (v1_rv - v2_rv));
                        atomicAdd(&sh_cheb_ro[m_node], weight * (v1_ro - v2_ro));
                    }
                }
                if (tid == 0) *sh_has_far = 1;
            }

            for (int t = 0; t < tile_len; ++t) {
                const int sp_b = sh_nbr_sp[t];
                if (sp_b < s0 || sp_b >= s0 + s_cnt) continue;
                const int js = sh_nbr_jstart[t];
                if (js >= imax) continue;
                const int s_off = (sp_b - s0) * 441;
                const double* rad_b = sh_rad + s_off;
                const double* rv_b = sh_rv_int + s_off;
                const double* roq_b = sh_roq_int + s_off;
                const SpMolpotMeta m = sp_meta[sp_b];
                const double ap = sh_nbr_dist[t];
                const double pref = static_cast<double>(sh_nbr_mult[t]) / (2.0 * ap);
                if (active_0 && warp_max_j0 >= js && j0 >= js) {
                    double v1_rv, v1_ro, v2_rv, v2_ro;
                    device_minterp_pair_f64(ap + r_j0, rad_b, rv_b, roq_b, m.inv_r1, m.inv_40r1, true, v1_rv, v1_ro);
                    device_minterp_pair_f64(fabs(ap - r_j0), rad_b, rv_b, roq_b, m.inv_r1, m.inv_40r1, true, v2_rv, v2_ro);
                    acc_rv_0 += pref * (v1_rv - v2_rv);
                    acc_ro_0 += pref * (v1_ro - v2_ro);
                }
                if (active_1 && warp_max_j1 >= js && j1 >= js) {
                    double v1_rv, v1_ro, v2_rv, v2_ro;
                    device_minterp_pair_f64(ap + r_j1, rad_b, rv_b, roq_b, m.inv_r1, m.inv_40r1, true, v1_rv, v1_ro);
                    device_minterp_pair_f64(fabs(ap - r_j1), rad_b, rv_b, roq_b, m.inv_r1, m.inv_40r1, true, v2_rv, v2_ro);
                    acc_rv_1 += pref * (v1_rv - v2_rv);
                    acc_ro_1 += pref * (v1_ro - v2_ro);
                }
            }
            if (tid == 0) *sh_far_cnt = 0;
            __syncthreads();
        }

        // Zone 3 loop
        for (int k_base = z1_end; k_base < nbr_end; k_base += kMolpotNbrTile) {
            const int tile_len = min(kMolpotNbrTile, nbr_end - k_base);
            if (tid < tile_len) {
                const int gk = k_base + tid;
                const int sp_b = __ldg(&nbr_sp[gk]);
                const double ap = __ldg(&nbr_dist[gk]);
                const int mult = __ldg(&nbr_mult[gk]);
                sh_nbr_sp[tid] = sp_b;
                sh_nbr_dist[tid] = ap;
                sh_nbr_mult[tid] = mult;
                int js = 1;
                if (sp_b >= s0 && sp_b < s0 + s_cnt) {
                    const SpMolpotMeta m = sp_meta[sp_b];
                    if (use_molpot_z3 != 0 && ap - r_max_a >= m.r_z1_cut && imax > 1) {
                        js = imax;
                        const double delta440 = m.snlo_rv_440 - m.snlo_rv_439;
                        const double s_full = m.c_rv * static_cast<double>(mult) / ap;
                        const double s_half = 0.5 * s_full;
                        const double c_off = (static_cast<double>(mult) / (2.0 * ap)) * (delta440 + m.c_rv * (m.r439 - ap));
                        if (ap <= m.r439) {
                            const int j_cut = find_j_start_rad_d(sh_rad_a, imax, m.r439 - ap);
                            if (s_full != 0.0) atomicAdd(&sh_diff_slope[1], s_full);
                            if (j_cut < imax) {
                                if (s_half != 0.0) atomicAdd(&sh_diff_slope[j_cut], -s_half);
                                if (c_off != 0.0) atomicAdd(&sh_diff_const[j_cut], c_off);
                            }
                        } else {
                            const int j_lo = find_j_ge_rad_d(sh_rad_a, imax, ap - m.r439);
                            if (j_lo < imax) {
                                if (s_half != 0.0) atomicAdd(&sh_diff_slope[j_lo], s_half);
                                if (c_off != 0.0) atomicAdd(&sh_diff_const[j_lo], c_off);
                            }
                        }
                    } else {
                        const double r_tail = m.r439 - ap;
                        if (r_tail > 0.0) {
                            js = find_j_start_rad_d(sh_rad_a, imax, r_tail);
                            if (js > 1 && m.c_rv != 0.0) {
                                const double s = m.c_rv * static_cast<double>(mult) / ap;
                                atomicAdd(&sh_diff_slope[1], s);
                                atomicAdd(&sh_diff_slope[js], -s);
                            }
                        }
                    }
                }
                sh_nbr_jstart[tid] = js;
            }
            __syncthreads();

            for (int t = 0; t < tile_len; ++t) {
                const int sp_b = sh_nbr_sp[t];
                if (sp_b < s0 || sp_b >= s0 + s_cnt) continue;
                const int js = sh_nbr_jstart[t];
                if (js >= imax) continue;
                const int s_off = (sp_b - s0) * 441;
                const double* rad_b = sh_rad + s_off;
                const double* rv_b = sh_rv_int + s_off;
                const SpMolpotMeta m = sp_meta[sp_b];
                const double ap = sh_nbr_dist[t];
                const double pref = static_cast<double>(sh_nbr_mult[t]) / (2.0 * ap);
                if (active_0 && j0 >= js) {
                    double v1_rv, v2_rv, d1, d2;
                    device_minterp_pair_f64(ap + r_j0, rad_b, rv_b, nullptr, m.inv_r1, m.inv_40r1, false, v1_rv, d1);
                    device_minterp_pair_f64(fabs(ap - r_j0), rad_b, rv_b, nullptr, m.inv_r1, m.inv_40r1, false, v2_rv, d2);
                    acc_rv_0 += pref * (v1_rv - v2_rv);
                }
                if (active_1 && j1 >= js) {
                    double v1_rv, v2_rv, d1, d2;
                    device_minterp_pair_f64(ap + r_j1, rad_b, rv_b, nullptr, m.inv_r1, m.inv_40r1, false, v1_rv, d1);
                    device_minterp_pair_f64(fabs(ap - r_j1), rad_b, rv_b, nullptr, m.inv_r1, m.inv_40r1, false, v2_rv, d2);
                    acc_rv_1 += pref * (v1_rv - v2_rv);
                }
            }
            __syncthreads();
        }
    }

    if (use_molpot_z3 != 0 && *sh_has_far != 0) {
        if (tid < cheb_threads) {
            if (reg_cheb_rv != 0.0) atomicAdd(&sh_cheb_rv[my_m], reg_cheb_rv);
            if (reg_cheb_ro != 0.0) atomicAdd(&sh_cheb_ro[my_m], reg_cheb_ro);
        }
        __syncthreads();
    }

    if (*sh_has_far != 0) {
        if (tid < kMolpotChebM) {
            double arv = 0.0, aro = 0.0;
            #pragma unroll
            for (int m = 0; m < kMolpotChebM; ++m) {
                const double cm = c_molpot_dct_d[tid * kMolpotChebM + m];
                arv += cm * sh_cheb_rv[m];
                aro += cm * sh_cheb_ro[m];
            }
            sh_cheb_crv[tid] = arv;
            sh_cheb_cro[tid] = aro;
        }
        __syncthreads();
        const double inv_rmax2 = 1.0 / (r_max_a * r_max_a);
        if (active_0) {
            const double tj0 = 2.0 * (r_j0 * r_j0) * inv_rmax2 - 1.0;
            acc_rv_0 += r_j0 * gpu_clenshaw12_d(tj0, sh_cheb_crv);
            acc_ro_0 += r_j0 * gpu_clenshaw12_d(tj0, sh_cheb_cro);
        }
        if (active_1) {
            const double tj1 = 2.0 * (r_j1 * r_j1) * inv_rmax2 - 1.0;
            acc_rv_1 += r_j1 * gpu_clenshaw12_d(tj1, sh_cheb_crv);
            acc_ro_1 += r_j1 * gpu_clenshaw12_d(tj1, sh_cheb_cro);
        }
    }

    if (tid == 0) {
        double cur = tail_slope;
        double cur_c = 0.0;
        for (int j = 1; j < imax; ++j) {
            cur += sh_diff_slope[j];
            sh_diff_slope[j] = cur;
            cur_c += sh_diff_const[j];
            sh_diff_const[j] = cur_c;
        }
    }
    __syncthreads();

    const size_t out_base = static_cast<size_t>(c) * 441;
    const size_t sp_base = static_cast<size_t>(sp_a) * 441;
    if (j0 < 441) {
        if (j0 == 0) {
            out_zpalph[out_base] = (imax > 0) ? __ldg(&sp_rv[sp_base]) : 0.0;
            out_rototl[out_base] = (imax > 0) ? __ldg(&sp_ro[sp_base]) : 0.0;
        } else if (j0 < imax) {
            out_zpalph[out_base + j0] = acc_rv_0 + sh_diff_slope[j0] * r_j0 + sh_diff_const[j0] + __ldg(&sp_rv[sp_base + j0]);
            out_rototl[out_base + j0] = acc_ro_0 * r_j0 + __ldg(&sp_ro[sp_base + j0]);
        } else {
            out_zpalph[out_base + j0] = 0.0;
            out_rototl[out_base + j0] = 0.0;
        }
    }
    if (j1 < 441) {
        if (j1 < imax) {
            out_zpalph[out_base + j1] = acc_rv_1 + sh_diff_slope[j1] * r_j1 + sh_diff_const[j1] + __ldg(&sp_rv[sp_base + j1]);
            out_rototl[out_base + j1] = acc_ro_1 * r_j1 + __ldg(&sp_ro[sp_base + j1]);
        } else {
            out_zpalph[out_base + j1] = 0.0;
            out_rototl[out_base + j1] = 0.0;
        }
    }
}

__global__ void kernel_molpot_hybrid(
    int n_species,
    int use_molpot_cheb,
    int use_molpot_z3,
    const SpMolpotMeta* __restrict__ sp_meta,
    const double* __restrict__ sp_rad,
    const double* __restrict__ sp_xref,
    const double* __restrict__ sp_rv_a0,
    const double* __restrict__ sp_roq_a0,
    const float* __restrict__ sp_rv_a1_f,
    const float* __restrict__ sp_rv_a2_f,
    const float* __restrict__ sp_rv_a3_f,
    const float* __restrict__ sp_roq_a1_f,
    const float* __restrict__ sp_roq_a2_f,
    const float* __restrict__ sp_roq_a3_f,
    const double* __restrict__ sp_rv,
    const double* __restrict__ sp_ro,
    int n_centers,
    int splits_per_center,
    const int* __restrict__ center_sp,
    const int* __restrict__ center_imax,
    const double* __restrict__ center_tail_slope,
    const int* __restrict__ center_nbr_off,
    const int* __restrict__ center_z1_end,
    const int* __restrict__ nbr_sp,
    const double* __restrict__ nbr_dist,
    const int* __restrict__ nbr_mult,
    double* __restrict__ out_zpalph,
    double* __restrict__ out_rototl) {
    const int c = blockIdx.x / splits_per_center;
    const int split_id = blockIdx.x - c * splits_per_center;
    if (c >= n_centers) return;

    const int tid = threadIdx.x;
    const int bdim = blockDim.x;
    const int sp_a = center_sp[c];
    const int imax = center_imax[c];
    const double tail_slope = center_tail_slope[c];
    const int nbr_begin = center_nbr_off[c];
    const int z1_end = center_z1_end[c];
    const int nbr_end = center_nbr_off[c + 1];

    const int z1_cnt = z1_end - nbr_begin;
    const int z3_cnt = nbr_end - z1_end;
    const int z1_s = nbr_begin + (z1_cnt * split_id) / splits_per_center;
    const int z1_e = nbr_begin + (z1_cnt * (split_id + 1)) / splits_per_center;
    const int z3_s = z1_end + (z3_cnt * split_id) / splits_per_center;
    const int z3_e = z1_end + (z3_cnt * (split_id + 1)) / splits_per_center;

    const int s_tile_cap = (n_species == 1) ? 1 : 2;
    extern __shared__ char smem_raw[];
    double* sh_rad = reinterpret_cast<double*>(smem_raw);
    double* sh_xref = sh_rad + static_cast<size_t>(s_tile_cap) * 441;
    double* sh_rv_a0 = sh_xref + static_cast<size_t>(s_tile_cap) * 441;
    double* sh_roq_a0 = sh_rv_a0 + static_cast<size_t>(s_tile_cap) * 441;
    double* sh_rad_a = sh_roq_a0 + static_cast<size_t>(s_tile_cap) * 441;
    double* sh_nbr_dist = sh_rad_a + 441;
    double* sh_nbr_pref = sh_nbr_dist + kMolpotNbrTile;
    double* sh_diff_slope = sh_nbr_pref + kMolpotNbrTile;
    double* sh_diff_const = sh_diff_slope + 442;
    double* sh_cheb_rv = sh_diff_const + 442;
    double* sh_cheb_ro = sh_cheb_rv + kMolpotChebM;
    double* sh_cheb_crv = sh_cheb_ro + kMolpotChebM;
    double* sh_cheb_cro = sh_cheb_crv + kMolpotChebM;
    float* sh_rv_a1_f = reinterpret_cast<float*>(sh_cheb_cro + kMolpotChebM);
    float* sh_rv_a2_f = sh_rv_a1_f + static_cast<size_t>(s_tile_cap) * 441;
    float* sh_rv_a3_f = sh_rv_a2_f + static_cast<size_t>(s_tile_cap) * 441;
    float* sh_roq_a1_f = sh_rv_a3_f + static_cast<size_t>(s_tile_cap) * 441;
    float* sh_roq_a2_f = sh_roq_a1_f + static_cast<size_t>(s_tile_cap) * 441;
    float* sh_roq_a3_f = sh_roq_a2_f + static_cast<size_t>(s_tile_cap) * 441;
    int* sh_nbr_sp = reinterpret_cast<int*>(sh_roq_a3_f + static_cast<size_t>(s_tile_cap) * 441);
    int* sh_nbr_jstart = sh_nbr_sp + kMolpotNbrTile;
    int* sh_far_idx = sh_nbr_jstart + kMolpotNbrTile;
    int* sh_far_cnt = sh_far_idx + kMolpotNbrTile;
    int* sh_has_far = sh_far_cnt + 1;

    for (int e = tid; e < 441; e += bdim) {
        sh_rad_a[e] = __ldg(&sp_rad[static_cast<size_t>(sp_a) * 441 + e]);
    }
    for (int e = tid; e < 442; e += bdim) {
        sh_diff_slope[e] = 0.0;
        sh_diff_const[e] = 0.0;
    }
    if (tid < kMolpotChebM) {
        sh_cheb_rv[tid] = 0.0;
        sh_cheb_ro[tid] = 0.0;
    }
    if (tid == 0) {
        *sh_far_cnt = 0;
        *sh_has_far = 0;
    }
    __syncthreads();

    const int j0 = tid;
    const int j1 = tid + bdim;
    const double r_j0 = (j0 < imax) ? sh_rad_a[j0] : 0.0;
    const double r_j1 = (j1 < imax) ? sh_rad_a[j1] : 0.0;
    const double r_max_a = sh_rad_a[imax - 1];
    const bool cheb_active = (use_molpot_cheb != 0) && (imax >= 64);
    double acc_rv_0 = 0.0, acc_ro_0 = 0.0;
    double acc_rv_1 = 0.0, acc_ro_1 = 0.0;
    const bool active_0 = (j0 >= 1 && j0 < imax);
    const bool active_1 = (j1 >= 1 && j1 < imax);
    const int warp_max_j0 = tid | 31;
    const int warp_max_j1 = (tid + bdim) | 31;
    const int cheb_lanes = bdim / kMolpotChebM;
    const int cheb_threads = cheb_lanes * kMolpotChebM;
    const int my_m = (tid < cheb_threads) ? (tid % kMolpotChebM) : 0;
    const int my_lane = tid / kMolpotChebM;
    double reg_cheb_rv = 0.0, reg_cheb_ro = 0.0;

    for (int s0 = 0; s0 < n_species; s0 += s_tile_cap) {
        const int s_cnt = min(s_tile_cap, n_species - s0);
        const int total_sp_elems = s_cnt * 441;
        for (int e = tid; e < total_sp_elems; e += bdim) {
            const int s_loc = e / 441;
            const int r_idx = e - s_loc * 441;
            const size_t g_idx = static_cast<size_t>(s0 + s_loc) * 441 + r_idx;
            sh_rad[e] = __ldg(&sp_rad[g_idx]);
            sh_xref[e] = __ldg(&sp_xref[g_idx]);
            sh_rv_a0[e] = __ldg(&sp_rv_a0[g_idx]);
            sh_roq_a0[e] = __ldg(&sp_roq_a0[g_idx]);
            sh_rv_a1_f[e] = __ldg(&sp_rv_a1_f[g_idx]);
            sh_rv_a2_f[e] = __ldg(&sp_rv_a2_f[g_idx]);
            sh_rv_a3_f[e] = __ldg(&sp_rv_a3_f[g_idx]);
            sh_roq_a1_f[e] = __ldg(&sp_roq_a1_f[g_idx]);
            sh_roq_a2_f[e] = __ldg(&sp_roq_a2_f[g_idx]);
            sh_roq_a3_f[e] = __ldg(&sp_roq_a3_f[g_idx]);
        }
        __syncthreads();

        // Zone 1 loop
        for (int k_base = z1_s; k_base < z1_e; k_base += kMolpotNbrTile) {
            const int tile_len = min(kMolpotNbrTile, z1_e - k_base);
            if (tid < tile_len) {
                const int gk = k_base + tid;
                const int sp_b = __ldg(&nbr_sp[gk]);
                const double ap = __ldg(&nbr_dist[gk]);
                const int mult = __ldg(&nbr_mult[gk]);
                sh_nbr_sp[tid] = sp_b;
                sh_nbr_dist[tid] = ap;
                sh_nbr_pref[tid] = static_cast<double>(mult) / (2.0 * ap);
                int js = 1;
                if (sp_b >= s0 && sp_b < s0 + s_cnt) {
                    const SpMolpotMeta m = sp_meta[sp_b];
                    const bool in_cheb_z1 = cheb_active && (ap >= 1.4 * r_max_a) && (ap + r_max_a <= m.r439) &&
                                            ((use_molpot_z3 != 0) || (ap <= m.r_z1_cut));
                    if (in_cheb_z1) {
                        js = imax;
                        const int fslot = atomicAdd(sh_far_cnt, 1);
                        sh_far_idx[fslot] = tid;
                    } else if (ap > m.r_z1_cut && ap + r_max_a <= m.r439) {
                        js = find_j_start_rad_d(sh_rad_a, imax, ap - m.r_z1_cut);
                        if (js > 1 && m.c_rv != 0.0) {
                            const double s = m.c_rv * static_cast<double>(mult) / ap;
                            atomicAdd(&sh_diff_slope[1], s);
                            atomicAdd(&sh_diff_slope[js], -s);
                        }
                    }
                }
                sh_nbr_jstart[tid] = js;
            }
            __syncthreads();

            const int n_far_tile = *sh_far_cnt;
            if (n_far_tile > 0) {
                if (use_molpot_z3 != 0) {
                    if (tid < cheb_threads) {
                        const double rm = r_max_a * c_molpot_rhat_d[my_m];
                        for (int f = my_lane; f < n_far_tile; f += cheb_lanes) {
                            const int t = sh_far_idx[f];
                            const int sp_b = sh_nbr_sp[t];
                            const int s_off = (sp_b - s0) * 441;
                            const SpMolpotMeta m = sp_meta[sp_b];
                            const double ap = sh_nbr_dist[t];
                            double v1_rv, v1_ro, v2_rv, v2_ro;
                            device_minterp_pair_hybrid(
                                ap + rm, sh_rad + s_off, sh_xref + s_off, sh_rv_a0 + s_off, sh_roq_a0 + s_off,
                                sh_rv_a1_f + s_off, sh_rv_a2_f + s_off, sh_rv_a3_f + s_off,
                                sh_roq_a1_f + s_off, sh_roq_a2_f + s_off, sh_roq_a3_f + s_off,
                                m, true, v1_rv, v1_ro);
                            device_minterp_pair_hybrid(
                                ap - rm, sh_rad + s_off, sh_xref + s_off, sh_rv_a0 + s_off, sh_roq_a0 + s_off,
                                sh_rv_a1_f + s_off, sh_rv_a2_f + s_off, sh_rv_a3_f + s_off,
                                sh_roq_a1_f + s_off, sh_roq_a2_f + s_off, sh_roq_a3_f + s_off,
                                m, true, v2_rv, v2_ro);
                            const double weight = sh_nbr_pref[t] / rm;
                            reg_cheb_rv += weight * (v1_rv - v2_rv);
                            reg_cheb_ro += weight * (v1_ro - v2_ro);
                        }
                    }
                } else {
                    const int total_w = n_far_tile * kMolpotChebM;
                    for (int w = tid; w < total_w; w += bdim) {
                        const int f = w / kMolpotChebM;
                        const int m_node = w - f * kMolpotChebM;
                        const int t = sh_far_idx[f];
                        const int sp_b = sh_nbr_sp[t];
                        const int s_off = (sp_b - s0) * 441;
                        const SpMolpotMeta m = sp_meta[sp_b];
                        const double ap = sh_nbr_dist[t];
                        const double rm = r_max_a * c_molpot_rhat_d[m_node];
                        double v1_rv, v1_ro, v2_rv, v2_ro;
                        device_minterp_pair_hybrid(
                            ap + rm, sh_rad + s_off, sh_xref + s_off, sh_rv_a0 + s_off, sh_roq_a0 + s_off,
                            sh_rv_a1_f + s_off, sh_rv_a2_f + s_off, sh_rv_a3_f + s_off,
                            sh_roq_a1_f + s_off, sh_roq_a2_f + s_off, sh_roq_a3_f + s_off,
                            m, true, v1_rv, v1_ro);
                        device_minterp_pair_hybrid(
                            ap - rm, sh_rad + s_off, sh_xref + s_off, sh_rv_a0 + s_off, sh_roq_a0 + s_off,
                            sh_rv_a1_f + s_off, sh_rv_a2_f + s_off, sh_rv_a3_f + s_off,
                            sh_roq_a1_f + s_off, sh_roq_a2_f + s_off, sh_roq_a3_f + s_off,
                            m, true, v2_rv, v2_ro);
                        const double weight = sh_nbr_pref[t] / rm;
                        atomicAdd(&sh_cheb_rv[m_node], weight * (v1_rv - v2_rv));
                        atomicAdd(&sh_cheb_ro[m_node], weight * (v1_ro - v2_ro));
                    }
                }
                if (tid == 0) *sh_has_far = 1;
            }

            for (int t = 0; t < tile_len; ++t) {
                const int sp_b = sh_nbr_sp[t];
                if (sp_b < s0 || sp_b >= s0 + s_cnt) continue;
                const int js = sh_nbr_jstart[t];
                if (js >= imax) continue;
                const int s_off = (sp_b - s0) * 441;
                const SpMolpotMeta m = sp_meta[sp_b];
                const double ap = sh_nbr_dist[t];
                const double pref = sh_nbr_pref[t];
                if (active_0 && warp_max_j0 >= js && j0 >= js) {
                    double v1_rv, v1_ro, v2_rv, v2_ro;
                    device_minterp_pair_hybrid(
                        ap + r_j0, sh_rad + s_off, sh_xref + s_off, sh_rv_a0 + s_off, sh_roq_a0 + s_off,
                        sh_rv_a1_f + s_off, sh_rv_a2_f + s_off, sh_rv_a3_f + s_off,
                        sh_roq_a1_f + s_off, sh_roq_a2_f + s_off, sh_roq_a3_f + s_off,
                        m, true, v1_rv, v1_ro);
                    device_minterp_pair_hybrid(
                        fabs(ap - r_j0), sh_rad + s_off, sh_xref + s_off, sh_rv_a0 + s_off, sh_roq_a0 + s_off,
                        sh_rv_a1_f + s_off, sh_rv_a2_f + s_off, sh_rv_a3_f + s_off,
                        sh_roq_a1_f + s_off, sh_roq_a2_f + s_off, sh_roq_a3_f + s_off,
                        m, true, v2_rv, v2_ro);
                    acc_rv_0 += pref * (v1_rv - v2_rv);
                    acc_ro_0 += pref * (v1_ro - v2_ro);
                }
                if (active_1 && warp_max_j1 >= js && j1 >= js) {
                    double v1_rv, v1_ro, v2_rv, v2_ro;
                    device_minterp_pair_hybrid(
                        ap + r_j1, sh_rad + s_off, sh_xref + s_off, sh_rv_a0 + s_off, sh_roq_a0 + s_off,
                        sh_rv_a1_f + s_off, sh_rv_a2_f + s_off, sh_rv_a3_f + s_off,
                        sh_roq_a1_f + s_off, sh_roq_a2_f + s_off, sh_roq_a3_f + s_off,
                        m, true, v1_rv, v1_ro);
                    device_minterp_pair_hybrid(
                        fabs(ap - r_j1), sh_rad + s_off, sh_xref + s_off, sh_rv_a0 + s_off, sh_roq_a0 + s_off,
                        sh_rv_a1_f + s_off, sh_rv_a2_f + s_off, sh_rv_a3_f + s_off,
                        sh_roq_a1_f + s_off, sh_roq_a2_f + s_off, sh_roq_a3_f + s_off,
                        m, true, v2_rv, v2_ro);
                    acc_rv_1 += pref * (v1_rv - v2_rv);
                    acc_ro_1 += pref * (v1_ro - v2_ro);
                }
            }
            if (tid == 0) *sh_far_cnt = 0;
            __syncthreads();
        }

        // Zone 3 loop
        for (int k_base = z3_s; k_base < z3_e; k_base += kMolpotNbrTile) {
            const int tile_len = min(kMolpotNbrTile, z3_e - k_base);
            if (tid < tile_len) {
                const int gk = k_base + tid;
                const int sp_b = __ldg(&nbr_sp[gk]);
                const double ap = __ldg(&nbr_dist[gk]);
                const int mult = __ldg(&nbr_mult[gk]);
                sh_nbr_sp[tid] = sp_b;
                sh_nbr_dist[tid] = ap;
                sh_nbr_pref[tid] = static_cast<double>(mult) / (2.0 * ap);
                int js = 1;
                if (sp_b >= s0 && sp_b < s0 + s_cnt) {
                    const SpMolpotMeta m = sp_meta[sp_b];
                    if (use_molpot_z3 != 0 && ap - r_max_a >= m.r_z1_cut && imax > 1) {
                        js = imax;
                        const double delta440 = m.snlo_rv_440 - m.snlo_rv_439;
                        const double s_full = m.c_rv * static_cast<double>(mult) / ap;
                        const double s_half = 0.5 * s_full;
                        const double c_off = (static_cast<double>(mult) / (2.0 * ap)) * (delta440 + m.c_rv * (m.r439 - ap));
                        if (ap <= m.r439) {
                            const int j_cut = find_j_start_rad_d(sh_rad_a, imax, m.r439 - ap);
                            if (s_full != 0.0) atomicAdd(&sh_diff_slope[1], s_full);
                            if (j_cut < imax) {
                                if (s_half != 0.0) atomicAdd(&sh_diff_slope[j_cut], -s_half);
                                if (c_off != 0.0) atomicAdd(&sh_diff_const[j_cut], c_off);
                            }
                        } else {
                            const int j_lo = find_j_ge_rad_d(sh_rad_a, imax, ap - m.r439);
                            if (j_lo < imax) {
                                if (s_half != 0.0) atomicAdd(&sh_diff_slope[j_lo], s_half);
                                if (c_off != 0.0) atomicAdd(&sh_diff_const[j_lo], c_off);
                            }
                        }
                    } else {
                        const double r_tail = m.r439 - ap;
                        if (r_tail > 0.0) {
                            js = find_j_start_rad_d(sh_rad_a, imax, r_tail);
                            if (js > 1 && m.c_rv != 0.0) {
                                const double s = m.c_rv * static_cast<double>(mult) / ap;
                                atomicAdd(&sh_diff_slope[1], s);
                                atomicAdd(&sh_diff_slope[js], -s);
                            }
                        }
                    }
                }
                sh_nbr_jstart[tid] = js;
            }
            __syncthreads();

            for (int t = 0; t < tile_len; ++t) {
                const int sp_b = sh_nbr_sp[t];
                if (sp_b < s0 || sp_b >= s0 + s_cnt) continue;
                const int js = sh_nbr_jstart[t];
                if (js >= imax) continue;
                const int s_off = (sp_b - s0) * 441;
                const SpMolpotMeta m = sp_meta[sp_b];
                const double ap = sh_nbr_dist[t];
                const double pref = sh_nbr_pref[t];
                if (active_0 && warp_max_j0 >= js && j0 >= js) {
                    double v1_rv, v2_rv, d1, d2;
                    device_minterp_pair_hybrid(
                        ap + r_j0, sh_rad + s_off, sh_xref + s_off, sh_rv_a0 + s_off, sh_roq_a0 + s_off,
                        sh_rv_a1_f + s_off, sh_rv_a2_f + s_off, sh_rv_a3_f + s_off,
                        nullptr, nullptr, nullptr,
                        m, false, v1_rv, d1);
                    device_minterp_pair_hybrid(
                        fabs(ap - r_j0), sh_rad + s_off, sh_xref + s_off, sh_rv_a0 + s_off, sh_roq_a0 + s_off,
                        sh_rv_a1_f + s_off, sh_rv_a2_f + s_off, sh_rv_a3_f + s_off,
                        nullptr, nullptr, nullptr,
                        m, false, v2_rv, d2);
                    acc_rv_0 += pref * (v1_rv - v2_rv);
                }
                if (active_1 && warp_max_j1 >= js && j1 >= js) {
                    double v1_rv, v2_rv, d1, d2;
                    device_minterp_pair_hybrid(
                        ap + r_j1, sh_rad + s_off, sh_xref + s_off, sh_rv_a0 + s_off, sh_roq_a0 + s_off,
                        sh_rv_a1_f + s_off, sh_rv_a2_f + s_off, sh_rv_a3_f + s_off,
                        nullptr, nullptr, nullptr,
                        m, false, v1_rv, d1);
                    device_minterp_pair_hybrid(
                        fabs(ap - r_j1), sh_rad + s_off, sh_xref + s_off, sh_rv_a0 + s_off, sh_roq_a0 + s_off,
                        sh_rv_a1_f + s_off, sh_rv_a2_f + s_off, sh_rv_a3_f + s_off,
                        nullptr, nullptr, nullptr,
                        m, false, v2_rv, d2);
                    acc_rv_1 += pref * (v1_rv - v2_rv);
                }
            }
            __syncthreads();
        }
    }

    if (use_molpot_z3 != 0 && *sh_has_far != 0) {
        if (tid < cheb_threads) {
            if (reg_cheb_rv != 0.0) atomicAdd(&sh_cheb_rv[my_m], reg_cheb_rv);
            if (reg_cheb_ro != 0.0) atomicAdd(&sh_cheb_ro[my_m], reg_cheb_ro);
        }
        __syncthreads();
    }

    if (*sh_has_far != 0) {
        if (tid < kMolpotChebM) {
            double arv = 0.0, aro = 0.0;
            #pragma unroll
            for (int m = 0; m < kMolpotChebM; ++m) {
                const double cm = c_molpot_dct_d[tid * kMolpotChebM + m];
                arv += cm * sh_cheb_rv[m];
                aro += cm * sh_cheb_ro[m];
            }
            sh_cheb_crv[tid] = arv;
            sh_cheb_cro[tid] = aro;
        }
        __syncthreads();
        const double inv_rmax2 = 1.0 / (r_max_a * r_max_a);
        if (active_0) {
            const double tj0 = 2.0 * (r_j0 * r_j0) * inv_rmax2 - 1.0;
            acc_rv_0 += r_j0 * gpu_clenshaw12_d(tj0, sh_cheb_crv);
            acc_ro_0 += r_j0 * gpu_clenshaw12_d(tj0, sh_cheb_cro);
        }
        if (active_1) {
            const double tj1 = 2.0 * (r_j1 * r_j1) * inv_rmax2 - 1.0;
            acc_rv_1 += r_j1 * gpu_clenshaw12_d(tj1, sh_cheb_crv);
            acc_ro_1 += r_j1 * gpu_clenshaw12_d(tj1, sh_cheb_cro);
        }
    }

    if (tid == 0) {
        double cur = (split_id == 0) ? tail_slope : 0.0;
        double cur_c = 0.0;
        for (int j = 1; j < imax; ++j) {
            cur += sh_diff_slope[j];
            sh_diff_slope[j] = cur;
            cur_c += sh_diff_const[j];
            sh_diff_const[j] = cur_c;
        }
    }
    __syncthreads();

    const size_t out_base = static_cast<size_t>(c) * 441;
    const size_t sp_base = static_cast<size_t>(sp_a) * 441;
    if (splits_per_center == 1) {
        if (j0 < 441) {
            if (j0 == 0) {
                out_zpalph[out_base] = (imax > 0) ? __ldg(&sp_rv[sp_base]) : 0.0;
                out_rototl[out_base] = (imax > 0) ? __ldg(&sp_ro[sp_base]) : 0.0;
            } else if (j0 < imax) {
                out_zpalph[out_base + j0] = acc_rv_0 + sh_diff_slope[j0] * r_j0 + sh_diff_const[j0] + __ldg(&sp_rv[sp_base + j0]);
                out_rototl[out_base + j0] = acc_ro_0 * r_j0 + __ldg(&sp_ro[sp_base + j0]);
            } else {
                out_zpalph[out_base + j0] = 0.0;
                out_rototl[out_base + j0] = 0.0;
            }
        }
        if (j1 < 441) {
            if (j1 < imax) {
                out_zpalph[out_base + j1] = acc_rv_1 + sh_diff_slope[j1] * r_j1 + sh_diff_const[j1] + __ldg(&sp_rv[sp_base + j1]);
                out_rototl[out_base + j1] = acc_ro_1 * r_j1 + __ldg(&sp_ro[sp_base + j1]);
            } else {
                out_zpalph[out_base + j1] = 0.0;
                out_rototl[out_base + j1] = 0.0;
            }
        }
    } else {
        if (j0 >= 1 && j0 < imax) {
            const double dz = acc_rv_0 + sh_diff_slope[j0] * r_j0 + sh_diff_const[j0];
            const double dr = acc_ro_0 * r_j0;
            if (dz != 0.0) atomicAdd(&out_zpalph[out_base + j0], dz);
            if (dr != 0.0) atomicAdd(&out_rototl[out_base + j0], dr);
        }
        if (j1 >= 1 && j1 < imax) {
            const double dz = acc_rv_1 + sh_diff_slope[j1] * r_j1 + sh_diff_const[j1];
            const double dr = acc_ro_1 * r_j1;
            if (dz != 0.0) atomicAdd(&out_zpalph[out_base + j1], dz);
            if (dr != 0.0) atomicAdd(&out_rototl[out_base + j1], dr);
        }
    }
}

__global__ void kernel_molpot_init_out(
    int n_centers,
    const int* __restrict__ center_sp,
    const int* __restrict__ center_imax,
    const double* __restrict__ sp_rv,
    const double* __restrict__ sp_ro,
    double* __restrict__ out_zpalph,
    double* __restrict__ out_rototl) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_centers * 441) return;
    const int c = idx / 441;
    const int j = idx - c * 441;
    const int imax = center_imax[c];
    if (j < imax) {
        const size_t sidx = static_cast<size_t>(center_sp[c]) * 441 + j;
        out_zpalph[idx] = __ldg(&sp_rv[sidx]);
        out_rototl[idx] = __ldg(&sp_ro[sidx]);
    } else {
        out_zpalph[idx] = 0.0;
        out_rototl[idx] = 0.0;
    }
}

__device__ __forceinline__ int find_j_start_rad_f(const float* __restrict__ rad_a, int imax, float r_tail) {
    if (r_tail <= 0.0f || imax <= 1) return 1;
    if (r_tail >= rad_a[imax - 1]) return imax;
    int lo = 1, hi = imax;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (rad_a[mid] > r_tail) hi = mid;
        else lo = mid + 1;
    }
    return lo;
}

__device__ __forceinline__ int find_j_ge_rad_f(const float* __restrict__ rad_a, int imax, float x) {
    if (x <= 0.0f || imax <= 1) return 1;
    if (x > rad_a[imax - 1]) return imax;
    int lo = 1, hi = imax;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (rad_a[mid] >= x) hi = mid;
        else lo = mid + 1;
    }
    return lo;
}

__device__ __forceinline__ int find_idx_hs_f32(float x, const float* __restrict__ rad, const SpMolpotMeta& meta) {
    const float u = x * meta.inv_r1_f;
    int b = 0;
    if (u > 40.0f) {
        const float t = x * meta.inv_40r1_f + 1.0f;
        b = (__float_as_int(t) >> 23) - 127;
        if (b < 0) b = 0;
        if (b > 10) b = 10;
    }
    const float base_u = 40.0f * static_cast<float>((1 << b) - 1);
    const float inv_pow2 = __int_as_float((127 - b) << 23);
    int idx = 40 * b + static_cast<int>((u - base_u) * inv_pow2);
    if (idx < 1) idx = 1;
    if (idx > 438) idx = 438;
    if (rad[idx] > x || rad[idx + 1] <= x) {
        if (idx > 1 && rad[idx] > x && rad[idx - 1] <= x) {
            idx -= 1;
        } else if (idx < 438 && rad[idx + 1] <= x && (idx + 1 == 438 || rad[idx + 2] > x)) {
            idx += 1;
        } else {
            int lo = 1, hi = 438;
            while (lo < hi) {
                const int mid = (lo + hi + 1) >> 1;
                if (rad[mid] <= x) lo = mid;
                else hi = mid - 1;
            }
            idx = lo;
        }
    }
    return idx;
}

__device__ __forceinline__ void eval_minterp_single_f32(
    float x,
    const float* __restrict__ rad,
    const float* __restrict__ xref,
    const float* __restrict__ rv_a0,
    const float* __restrict__ rv_a1,
    const float* __restrict__ rv_a2,
    const float* __restrict__ rv_a3,
    const float* __restrict__ roq_a0,
    const float* __restrict__ roq_a1,
    const float* __restrict__ roq_a2,
    const float* __restrict__ roq_a3,
    const SpMolpotMeta& meta,
    bool do_z2,
    float& out_rv,
    float& out_roq) {
    if (x < meta.r1_f) {
        out_rv = 0.0f;
        out_roq = 0.0f;
        return;
    }
    if (x > meta.r439_f) {
        out_rv = meta.snlo_rv_440_f;
        out_roq = do_z2 ? meta.snlo_roq_440_f : 0.0f;
        return;
    }
    if (x == meta.r439_f) {
        out_rv = meta.snlo_rv_439_f;
        out_roq = do_z2 ? meta.snlo_roq_439_f : 0.0f;
        return;
    }
    const int idx = find_idx_hs_f32(x, rad, meta);
    const float t = x - xref[idx];
    const float rv_adj = fmaf(t, fmaf(t, fmaf(t, rv_a3[idx], rv_a2[idx]), rv_a1[idx]), rv_a0[idx]);
    out_rv = fmaf(meta.c_rv_f, x, rv_adj);
    if (do_z2) {
        out_roq = fmaf(t, fmaf(t, fmaf(t, roq_a3[idx], roq_a2[idx]), roq_a1[idx]), roq_a0[idx]);
    } else {
        out_roq = 0.0f;
    }
}

/* Cancellation-free pure FP32 radial difference MINTERP(ap + rj) - MINTERP(|ap - rj|) */
__device__ __forceinline__ void device_minterp_diff_fp32(
    float ap,
    float rj,
    const float* __restrict__ rad,
    const float* __restrict__ xref,
    const float* __restrict__ rv_a0,
    const float* __restrict__ rv_a1,
    const float* __restrict__ rv_a2,
    const float* __restrict__ rv_a3,
    const float* __restrict__ roq_a0,
    const float* __restrict__ roq_a1,
    const float* __restrict__ roq_a2,
    const float* __restrict__ roq_a3,
    const SpMolpotMeta& meta,
    bool do_z2,
    float& diff_rv,
    float& diff_roq) {
    const float xp = ap + rj;
    const float xm = fabsf(ap - rj);
    if (xp < meta.r439_f && xm >= meta.r1_f) {
        const int idx_p = find_idx_hs_f32(xp, rad, meta);
        const int idx_m = find_idx_hs_f32(xm, rad, meta);
        if (idx_p == idx_m) {
            // Same spline interval: cancel constant a0 analytically to protect small-r accuracy
            const float dx = 2.0f * fminf(ap, rj);
            const float xr = xref[idx_m];
            const float tm = (ap >= rj) ? ((ap - xr) - rj) : ((rj - xr) - ap);
            const float tp = tm + dx;
            const float s = tp + tm;
            const float q = fmaf(tp, tp, fmaf(tp, tm, tm * tm));
            diff_rv = fmaf(
                dx,
                fmaf(q, rv_a3[idx_m], fmaf(s, rv_a2[idx_m], rv_a1[idx_m])),
                meta.c_rv_f * dx);
            if (do_z2) {
                diff_roq = dx * fmaf(q, roq_a3[idx_m], fmaf(s, roq_a2[idx_m], roq_a1[idx_m]));
            } else {
                diff_roq = 0.0f;
            }
            return;
        }
        const float tp = xp - xref[idx_p];
        const float tm = xm - xref[idx_m];
        const float v1_rv = fmaf(
            meta.c_rv_f, xp,
            fmaf(tp, fmaf(tp, fmaf(tp, rv_a3[idx_p], rv_a2[idx_p]), rv_a1[idx_p]), rv_a0[idx_p]));
        const float v2_rv = fmaf(
            meta.c_rv_f, xm,
            fmaf(tm, fmaf(tm, fmaf(tm, rv_a3[idx_m], rv_a2[idx_m]), rv_a1[idx_m]), rv_a0[idx_m]));
        diff_rv = v1_rv - v2_rv;
        if (do_z2) {
            const float v1_ro = fmaf(tp, fmaf(tp, fmaf(tp, roq_a3[idx_p], roq_a2[idx_p]), roq_a1[idx_p]), roq_a0[idx_p]);
            const float v2_ro = fmaf(tm, fmaf(tm, fmaf(tm, roq_a3[idx_m], roq_a2[idx_m]), roq_a1[idx_m]), roq_a0[idx_m]);
            diff_roq = v1_ro - v2_ro;
        } else {
            diff_roq = 0.0f;
        }
        return;
    }
    float v1_rv, v1_ro, v2_rv, v2_ro;
    eval_minterp_single_f32(xp, rad, xref, rv_a0, rv_a1, rv_a2, rv_a3,
                            roq_a0, roq_a1, roq_a2, roq_a3, meta, do_z2, v1_rv, v1_ro);
    eval_minterp_single_f32(xm, rad, xref, rv_a0, rv_a1, rv_a2, rv_a3,
                            roq_a0, roq_a1, roq_a2, roq_a3, meta, do_z2, v2_rv, v2_ro);
    diff_rv = v1_rv - v2_rv;
    diff_roq = do_z2 ? (v1_ro - v2_ro) : 0.0f;
}

__global__ void kernel_molpot_fp32(
    int n_species,
    int use_molpot_cheb,
    int use_molpot_z3,
    const SpMolpotMeta* __restrict__ sp_meta,
    const float* __restrict__ sp_rad_f,
    const float* __restrict__ sp_xref_f,
    const float* __restrict__ sp_rv_a0_f,
    const float* __restrict__ sp_rv_a1_f,
    const float* __restrict__ sp_rv_a2_f,
    const float* __restrict__ sp_rv_a3_f,
    const float* __restrict__ sp_roq_a0_f,
    const float* __restrict__ sp_roq_a1_f,
    const float* __restrict__ sp_roq_a2_f,
    const float* __restrict__ sp_roq_a3_f,
    const double* __restrict__ sp_rv,
    const double* __restrict__ sp_ro,
    int n_centers,
    int splits_per_center,
    const int* __restrict__ center_sp,
    const int* __restrict__ center_imax,
    const double* __restrict__ center_tail_slope,
    const int* __restrict__ center_nbr_off,
    const int* __restrict__ center_z1_end,
    const int* __restrict__ nbr_sp,
    const double* __restrict__ nbr_dist,
    const int* __restrict__ nbr_mult,
    double* __restrict__ out_zpalph,
    double* __restrict__ out_rototl) {
    const int c = blockIdx.x / splits_per_center;
    const int split_id = blockIdx.x - c * splits_per_center;
    if (c >= n_centers) return;

    const int tid = threadIdx.x;
    const int bdim = blockDim.x;
    const int sp_a = center_sp[c];
    const int imax = center_imax[c];
    const float tail_slope_f = static_cast<float>(center_tail_slope[c]);
    const int nbr_begin = center_nbr_off[c];
    const int z1_end = center_z1_end[c];
    const int nbr_end = center_nbr_off[c + 1];

    const int z1_cnt = z1_end - nbr_begin;
    const int z3_cnt = nbr_end - z1_end;
    const int z1_s = nbr_begin + (z1_cnt * split_id) / splits_per_center;
    const int z1_e = nbr_begin + (z1_cnt * (split_id + 1)) / splits_per_center;
    const int z3_s = z1_end + (z3_cnt * split_id) / splits_per_center;
    const int z3_e = z1_end + (z3_cnt * (split_id + 1)) / splits_per_center;

    const int s_tile_cap = (n_species == 1) ? 1 : 2;
    extern __shared__ char smem_raw[];
    double* sh_cheb_rv_d = reinterpret_cast<double*>(smem_raw);
    double* sh_cheb_ro_d = sh_cheb_rv_d + kMolpotChebM;
    double* sh_cheb_crv_d = sh_cheb_ro_d + kMolpotChebM;
    double* sh_cheb_cro_d = sh_cheb_crv_d + kMolpotChebM;
    float* sh_rad_f = reinterpret_cast<float*>(sh_cheb_cro_d + kMolpotChebM);
    float* sh_xref_f = sh_rad_f + static_cast<size_t>(s_tile_cap) * 441;
    float* sh_rv_a0_f = sh_xref_f + static_cast<size_t>(s_tile_cap) * 441;
    float* sh_rv_a1_f = sh_rv_a0_f + static_cast<size_t>(s_tile_cap) * 441;
    float* sh_rv_a2_f = sh_rv_a1_f + static_cast<size_t>(s_tile_cap) * 441;
    float* sh_rv_a3_f = sh_rv_a2_f + static_cast<size_t>(s_tile_cap) * 441;
    float* sh_roq_a0_f = sh_rv_a3_f + static_cast<size_t>(s_tile_cap) * 441;
    float* sh_roq_a1_f = sh_roq_a0_f + static_cast<size_t>(s_tile_cap) * 441;
    float* sh_roq_a2_f = sh_roq_a1_f + static_cast<size_t>(s_tile_cap) * 441;
    float* sh_roq_a3_f = sh_roq_a2_f + static_cast<size_t>(s_tile_cap) * 441;
    float* sh_rad_a_f = sh_roq_a3_f + static_cast<size_t>(s_tile_cap) * 441;
    float* sh_nbr_dist_f = sh_rad_a_f + 441;
    float* sh_nbr_pref_f = sh_nbr_dist_f + kMolpotNbrTile;
    float* sh_diff_slope_f = sh_nbr_pref_f + kMolpotNbrTile;
    float* sh_diff_const_f = sh_diff_slope_f + 442;
    int* sh_nbr_sp = reinterpret_cast<int*>(sh_diff_const_f + 442);
    int* sh_nbr_jstart = sh_nbr_sp + kMolpotNbrTile;
    int* sh_far_idx = sh_nbr_jstart + kMolpotNbrTile;
    int* sh_far_cnt = sh_far_idx + kMolpotNbrTile;
    int* sh_has_far = sh_far_cnt + 1;

    for (int e = tid; e < 441; e += bdim) {
        sh_rad_a_f[e] = __ldg(&sp_rad_f[static_cast<size_t>(sp_a) * 441 + e]);
    }
    for (int e = tid; e < 442; e += bdim) {
        sh_diff_slope_f[e] = 0.0f;
        sh_diff_const_f[e] = 0.0f;
    }
    if (tid < kMolpotChebM) {
        sh_cheb_rv_d[tid] = 0.0;
        sh_cheb_ro_d[tid] = 0.0;
    }
    if (tid == 0) {
        *sh_far_cnt = 0;
        *sh_has_far = 0;
    }
    __syncthreads();

    const int j0 = tid;
    const int j1 = tid + bdim;
    const float r_j0 = (j0 < imax) ? sh_rad_a_f[j0] : 0.0f;
    const float r_j1 = (j1 < imax) ? sh_rad_a_f[j1] : 0.0f;
    const float r_max_a_f = sh_rad_a_f[imax - 1];
    const bool cheb_active = (use_molpot_cheb != 0) && (imax >= 64);
    float acc_rv_0 = 0.0f, acc_ro_0 = 0.0f;
    float acc_rv_1 = 0.0f, acc_ro_1 = 0.0f;
    const bool active_0 = (j0 >= 1 && j0 < imax);
    const bool active_1 = (j1 >= 1 && j1 < imax);
    const int warp_max_j0 = tid | 31;
    const int warp_max_j1 = (tid + bdim) | 31;
    const int cheb_lanes = bdim / kMolpotChebM;
    const int cheb_threads = cheb_lanes * kMolpotChebM;
    const int my_m = (tid < cheb_threads) ? (tid % kMolpotChebM) : 0;
    const int my_lane = tid / kMolpotChebM;
    double reg_cheb_rv = 0.0, reg_cheb_ro = 0.0;

    for (int s0 = 0; s0 < n_species; s0 += s_tile_cap) {
        const int s_cnt = min(s_tile_cap, n_species - s0);
        const int total_sp_elems = s_cnt * 441;
        for (int e = tid; e < total_sp_elems; e += bdim) {
            const int s_loc = e / 441;
            const int r_idx = e - s_loc * 441;
            const size_t g_idx = static_cast<size_t>(s0 + s_loc) * 441 + r_idx;
            sh_rad_f[e] = __ldg(&sp_rad_f[g_idx]);
            sh_xref_f[e] = __ldg(&sp_xref_f[g_idx]);
            sh_rv_a0_f[e] = __ldg(&sp_rv_a0_f[g_idx]);
            sh_rv_a1_f[e] = __ldg(&sp_rv_a1_f[g_idx]);
            sh_rv_a2_f[e] = __ldg(&sp_rv_a2_f[g_idx]);
            sh_rv_a3_f[e] = __ldg(&sp_rv_a3_f[g_idx]);
            sh_roq_a0_f[e] = __ldg(&sp_roq_a0_f[g_idx]);
            sh_roq_a1_f[e] = __ldg(&sp_roq_a1_f[g_idx]);
            sh_roq_a2_f[e] = __ldg(&sp_roq_a2_f[g_idx]);
            sh_roq_a3_f[e] = __ldg(&sp_roq_a3_f[g_idx]);
        }
        __syncthreads();

        // Zone 1 loop
        for (int k_base = z1_s; k_base < z1_e; k_base += kMolpotNbrTile) {
            const int tile_len = min(kMolpotNbrTile, z1_e - k_base);
            if (tid < tile_len) {
                const int gk = k_base + tid;
                const int sp_b = __ldg(&nbr_sp[gk]);
                const float ap_f = static_cast<float>(__ldg(&nbr_dist[gk]));
                const int mult = __ldg(&nbr_mult[gk]);
                sh_nbr_sp[tid] = sp_b;
                sh_nbr_dist_f[tid] = ap_f;
                sh_nbr_pref_f[tid] = static_cast<float>(mult) / (2.0f * ap_f);
                int js = 1;
                if (sp_b >= s0 && sp_b < s0 + s_cnt) {
                    const SpMolpotMeta m = sp_meta[sp_b];
                    const bool in_cheb_z1 = cheb_active && (ap_f >= 1.4f * r_max_a_f) && (ap_f + r_max_a_f <= m.r439_f) &&
                                            ((use_molpot_z3 != 0) || (ap_f <= m.r_z1_cut_f));
                    if (in_cheb_z1) {
                        js = imax;
                        const int fslot = atomicAdd(sh_far_cnt, 1);
                        sh_far_idx[fslot] = tid;
                    } else if (ap_f > m.r_z1_cut_f && ap_f + r_max_a_f <= m.r439_f) {
                        js = find_j_start_rad_f(sh_rad_a_f, imax, ap_f - m.r_z1_cut_f);
                        if (js > 1 && m.c_rv_f != 0.0f) {
                            const float s = m.c_rv_f * static_cast<float>(mult) / ap_f;
                            atomicAdd(&sh_diff_slope_f[1], s);
                            atomicAdd(&sh_diff_slope_f[js], -s);
                        }
                    }
                }
                sh_nbr_jstart[tid] = js;
            }
            __syncthreads();

            const int n_far_tile = *sh_far_cnt;
            if (n_far_tile > 0) {
                if (use_molpot_z3 != 0) {
                    if (tid < cheb_threads) {
                        const float rm = r_max_a_f * c_molpot_rhat_f[my_m];
                        for (int f = my_lane; f < n_far_tile; f += cheb_lanes) {
                            const int t = sh_far_idx[f];
                            const int sp_b = sh_nbr_sp[t];
                            const int s_off = (sp_b - s0) * 441;
                            const SpMolpotMeta m = sp_meta[sp_b];
                            const float ap = sh_nbr_dist_f[t];
                            float d_rv, d_ro;
                            device_minterp_diff_fp32(
                                ap, rm, sh_rad_f + s_off, sh_xref_f + s_off,
                                sh_rv_a0_f + s_off, sh_rv_a1_f + s_off, sh_rv_a2_f + s_off, sh_rv_a3_f + s_off,
                                sh_roq_a0_f + s_off, sh_roq_a1_f + s_off, sh_roq_a2_f + s_off, sh_roq_a3_f + s_off,
                                m, true, d_rv, d_ro);
                            const double weight_d = static_cast<double>(sh_nbr_pref_f[t]) / static_cast<double>(rm);
                            reg_cheb_rv += weight_d * static_cast<double>(d_rv);
                            reg_cheb_ro += weight_d * static_cast<double>(d_ro);
                        }
                    }
                } else {
                    const int total_w = n_far_tile * kMolpotChebM;
                    for (int w = tid; w < total_w; w += bdim) {
                        const int f = w / kMolpotChebM;
                        const int m_node = w - f * kMolpotChebM;
                        const int t = sh_far_idx[f];
                        const int sp_b = sh_nbr_sp[t];
                        const int s_off = (sp_b - s0) * 441;
                        const SpMolpotMeta m = sp_meta[sp_b];
                        const float ap = sh_nbr_dist_f[t];
                        const float rm = r_max_a_f * c_molpot_rhat_f[m_node];
                        float d_rv, d_ro;
                        device_minterp_diff_fp32(
                            ap, rm, sh_rad_f + s_off, sh_xref_f + s_off,
                            sh_rv_a0_f + s_off, sh_rv_a1_f + s_off, sh_rv_a2_f + s_off, sh_rv_a3_f + s_off,
                            sh_roq_a0_f + s_off, sh_roq_a1_f + s_off, sh_roq_a2_f + s_off, sh_roq_a3_f + s_off,
                            m, true, d_rv, d_ro);
                        const double weight_d = static_cast<double>(sh_nbr_pref_f[t]) / static_cast<double>(rm);
                        atomicAdd(&sh_cheb_rv_d[m_node], weight_d * static_cast<double>(d_rv));
                        atomicAdd(&sh_cheb_ro_d[m_node], weight_d * static_cast<double>(d_ro));
                    }
                }
                if (tid == 0) *sh_has_far = 1;
            }

            for (int t = 0; t < tile_len; ++t) {
                const int sp_b = sh_nbr_sp[t];
                if (sp_b < s0 || sp_b >= s0 + s_cnt) continue;
                const int js = sh_nbr_jstart[t];
                if (js >= imax) continue;
                const int s_off = (sp_b - s0) * 441;
                const SpMolpotMeta m = sp_meta[sp_b];
                const float ap = sh_nbr_dist_f[t];
                const float pref = sh_nbr_pref_f[t];
                if (active_0 && warp_max_j0 >= js && j0 >= js) {
                    float d_rv, d_ro;
                    device_minterp_diff_fp32(
                        ap, r_j0, sh_rad_f + s_off, sh_xref_f + s_off,
                        sh_rv_a0_f + s_off, sh_rv_a1_f + s_off, sh_rv_a2_f + s_off, sh_rv_a3_f + s_off,
                        sh_roq_a0_f + s_off, sh_roq_a1_f + s_off, sh_roq_a2_f + s_off, sh_roq_a3_f + s_off,
                        m, true, d_rv, d_ro);
                    acc_rv_0 = fmaf(pref, d_rv, acc_rv_0);
                    acc_ro_0 = fmaf(pref, d_ro, acc_ro_0);
                }
                if (active_1 && warp_max_j1 >= js && j1 >= js) {
                    float d_rv, d_ro;
                    device_minterp_diff_fp32(
                        ap, r_j1, sh_rad_f + s_off, sh_xref_f + s_off,
                        sh_rv_a0_f + s_off, sh_rv_a1_f + s_off, sh_rv_a2_f + s_off, sh_rv_a3_f + s_off,
                        sh_roq_a0_f + s_off, sh_roq_a1_f + s_off, sh_roq_a2_f + s_off, sh_roq_a3_f + s_off,
                        m, true, d_rv, d_ro);
                    acc_rv_1 = fmaf(pref, d_rv, acc_rv_1);
                    acc_ro_1 = fmaf(pref, d_ro, acc_ro_1);
                }
            }
            if (tid == 0) *sh_far_cnt = 0;
            __syncthreads();
        }

        // Zone 3 loop
        for (int k_base = z3_s; k_base < z3_e; k_base += kMolpotNbrTile) {
            const int tile_len = min(kMolpotNbrTile, z3_e - k_base);
            if (tid < tile_len) {
                const int gk = k_base + tid;
                const int sp_b = __ldg(&nbr_sp[gk]);
                const float ap_f = static_cast<float>(__ldg(&nbr_dist[gk]));
                const int mult = __ldg(&nbr_mult[gk]);
                sh_nbr_sp[tid] = sp_b;
                sh_nbr_dist_f[tid] = ap_f;
                sh_nbr_pref_f[tid] = static_cast<float>(mult) / (2.0f * ap_f);
                int js = 1;
                if (sp_b >= s0 && sp_b < s0 + s_cnt) {
                    const SpMolpotMeta m = sp_meta[sp_b];
                    if (use_molpot_z3 != 0 && ap_f - r_max_a_f >= m.r_z1_cut_f && imax > 1) {
                        js = imax;
                        const float delta440 = m.snlo_rv_440_f - m.snlo_rv_439_f;
                        const float s_full = m.c_rv_f * static_cast<float>(mult) / ap_f;
                        const float s_half = 0.5f * s_full;
                        const float c_off = (static_cast<float>(mult) / (2.0f * ap_f)) * (delta440 + m.c_rv_f * (m.r439_f - ap_f));
                        if (ap_f <= m.r439_f) {
                            const int j_cut = find_j_start_rad_f(sh_rad_a_f, imax, m.r439_f - ap_f);
                            if (s_full != 0.0f) atomicAdd(&sh_diff_slope_f[1], s_full);
                            if (j_cut < imax) {
                                if (s_half != 0.0f) atomicAdd(&sh_diff_slope_f[j_cut], -s_half);
                                if (c_off != 0.0f) atomicAdd(&sh_diff_const_f[j_cut], c_off);
                            }
                        } else {
                            const int j_lo = find_j_ge_rad_f(sh_rad_a_f, imax, ap_f - m.r439_f);
                            if (j_lo < imax) {
                                if (s_half != 0.0f) atomicAdd(&sh_diff_slope_f[j_lo], s_half);
                                if (c_off != 0.0f) atomicAdd(&sh_diff_const_f[j_lo], c_off);
                            }
                        }
                    } else {
                        const float r_tail = m.r439_f - ap_f;
                        if (r_tail > 0.0f) {
                            js = find_j_start_rad_f(sh_rad_a_f, imax, r_tail);
                            if (js > 1 && m.c_rv_f != 0.0f) {
                                const float s = m.c_rv_f * static_cast<float>(mult) / ap_f;
                                atomicAdd(&sh_diff_slope_f[1], s);
                                atomicAdd(&sh_diff_slope_f[js], -s);
                            }
                        }
                    }
                }
                sh_nbr_jstart[tid] = js;
            }
            __syncthreads();

            for (int t = 0; t < tile_len; ++t) {
                const int sp_b = sh_nbr_sp[t];
                if (sp_b < s0 || sp_b >= s0 + s_cnt) continue;
                const int js = sh_nbr_jstart[t];
                if (js >= imax) continue;
                const int s_off = (sp_b - s0) * 441;
                const SpMolpotMeta m = sp_meta[sp_b];
                const float ap = sh_nbr_dist_f[t];
                const float pref = sh_nbr_pref_f[t];
                if (active_0 && warp_max_j0 >= js && j0 >= js) {
                    float d_rv, d_ro;
                    device_minterp_diff_fp32(
                        ap, r_j0, sh_rad_f + s_off, sh_xref_f + s_off,
                        sh_rv_a0_f + s_off, sh_rv_a1_f + s_off, sh_rv_a2_f + s_off, sh_rv_a3_f + s_off,
                        nullptr, nullptr, nullptr, nullptr,
                        m, false, d_rv, d_ro);
                    acc_rv_0 = fmaf(pref, d_rv, acc_rv_0);
                }
                if (active_1 && warp_max_j1 >= js && j1 >= js) {
                    float d_rv, d_ro;
                    device_minterp_diff_fp32(
                        ap, r_j1, sh_rad_f + s_off, sh_xref_f + s_off,
                        sh_rv_a0_f + s_off, sh_rv_a1_f + s_off, sh_rv_a2_f + s_off, sh_rv_a3_f + s_off,
                        nullptr, nullptr, nullptr, nullptr,
                        m, false, d_rv, d_ro);
                    acc_rv_1 = fmaf(pref, d_rv, acc_rv_1);
                }
            }
            __syncthreads();
        }
    }

    if (use_molpot_z3 != 0 && *sh_has_far != 0) {
        if (tid < cheb_threads) {
            if (reg_cheb_rv != 0.0) atomicAdd(&sh_cheb_rv_d[my_m], reg_cheb_rv);
            if (reg_cheb_ro != 0.0) atomicAdd(&sh_cheb_ro_d[my_m], reg_cheb_ro);
        }
        __syncthreads();
    }

    if (*sh_has_far != 0) {
        if (tid < kMolpotChebM) {
            double arv = 0.0, aro = 0.0;
            #pragma unroll
            for (int m = 0; m < kMolpotChebM; ++m) {
                const double cm = c_molpot_dct_d[tid * kMolpotChebM + m];
                arv += cm * sh_cheb_rv_d[m];
                aro += cm * sh_cheb_ro_d[m];
            }
            sh_cheb_crv_d[tid] = arv;
            sh_cheb_cro_d[tid] = aro;
        }
        __syncthreads();
        const double r_max_a_d = static_cast<double>(r_max_a_f);
        const double inv_rmax2 = 1.0 / (r_max_a_d * r_max_a_d);
        if (active_0) {
            const double r0_d = static_cast<double>(r_j0);
            const double tj0 = 2.0 * (r0_d * r0_d) * inv_rmax2 - 1.0;
            acc_rv_0 += static_cast<float>(r0_d * gpu_clenshaw12_d(tj0, sh_cheb_crv_d));
            acc_ro_0 += static_cast<float>(r0_d * gpu_clenshaw12_d(tj0, sh_cheb_cro_d));
        }
        if (active_1) {
            const double r1_d = static_cast<double>(r_j1);
            const double tj1 = 2.0 * (r1_d * r1_d) * inv_rmax2 - 1.0;
            acc_rv_1 += static_cast<float>(r1_d * gpu_clenshaw12_d(tj1, sh_cheb_crv_d));
            acc_ro_1 += static_cast<float>(r1_d * gpu_clenshaw12_d(tj1, sh_cheb_cro_d));
        }
    }

    if (tid == 0) {
        float cur = (split_id == 0) ? tail_slope_f : 0.0f;
        float cur_c = 0.0f;
        for (int j = 1; j < imax; ++j) {
            cur += sh_diff_slope_f[j];
            sh_diff_slope_f[j] = cur;
            cur_c += sh_diff_const_f[j];
            sh_diff_const_f[j] = cur_c;
        }
    }
    __syncthreads();

    const size_t out_base = static_cast<size_t>(c) * 441;
    const size_t sp_base = static_cast<size_t>(sp_a) * 441;
    if (splits_per_center == 1) {
        if (j0 < 441) {
            if (j0 == 0) {
                out_zpalph[out_base] = (imax > 0) ? __ldg(&sp_rv[sp_base]) : 0.0;
                out_rototl[out_base] = (imax > 0) ? __ldg(&sp_ro[sp_base]) : 0.0;
            } else if (j0 < imax) {
                out_zpalph[out_base + j0] = static_cast<double>(fmaf(sh_diff_slope_f[j0], r_j0, acc_rv_0 + sh_diff_const_f[j0])) +
                                             __ldg(&sp_rv[sp_base + j0]);
                out_rototl[out_base + j0] = static_cast<double>(acc_ro_0 * r_j0) + __ldg(&sp_ro[sp_base + j0]);
            } else {
                out_zpalph[out_base + j0] = 0.0;
                out_rototl[out_base + j0] = 0.0;
            }
        }
        if (j1 < 441) {
            if (j1 < imax) {
                out_zpalph[out_base + j1] = static_cast<double>(fmaf(sh_diff_slope_f[j1], r_j1, acc_rv_1 + sh_diff_const_f[j1])) +
                                             __ldg(&sp_rv[sp_base + j1]);
                out_rototl[out_base + j1] = static_cast<double>(acc_ro_1 * r_j1) + __ldg(&sp_ro[sp_base + j1]);
            } else {
                out_zpalph[out_base + j1] = 0.0;
                out_rototl[out_base + j1] = 0.0;
            }
        }
    } else {
        if (j0 >= 1 && j0 < imax) {
            const double dz = static_cast<double>(fmaf(sh_diff_slope_f[j0], r_j0, acc_rv_0 + sh_diff_const_f[j0]));
            const double dr = static_cast<double>(acc_ro_0 * r_j0);
            if (dz != 0.0) atomicAdd(&out_zpalph[out_base + j0], dz);
            if (dr != 0.0) atomicAdd(&out_rototl[out_base + j0], dr);
        }
        if (j1 >= 1 && j1 < imax) {
            const double dz = static_cast<double>(fmaf(sh_diff_slope_f[j1], r_j1, acc_rv_1 + sh_diff_const_f[j1]));
            const double dr = static_cast<double>(acc_ro_1 * r_j1);
            if (dz != 0.0) atomicAdd(&out_zpalph[out_base + j1], dz);
            if (dr != 0.0) atomicAdd(&out_rototl[out_base + j1], dr);
        }
    }
}

/* ===================== LLMESH + VXC + VREL KERNELS ===================== */

__global__ void kernel_llmesh(
    int n_centers,
    int rx_stride,
    double alpha,
    double beta,
    const int* __restrict__ center_z,
    const double* __restrict__ rs_mt,
    const int* __restrict__ kmx_ll,
    const int* __restrict__ kplx_ll,
    const double* __restrict__ hx_ll,
    double* __restrict__ rx_all) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(n_centers) * rx_stride;
    if (tid >= total) return;

    const int c = static_cast<int>(tid / rx_stride);
    const int i = static_cast<int>(tid - static_cast<size_t>(c) * rx_stride);
    const int km = kmx_ll[c];
    if (i >= km) {
        rx_all[tid] = 0.0;
        return;
    }
    const int kp = kplx_ll[c];
    const double r_sub = rs_mt[c];
    if (i == kp) {
        rx_all[tid] = r_sub;
        return;
    }

    const double zat = static_cast<double>(center_z[c]);
    const double x0 = (zat == 0.0) ? 9.0 : (9.0 + log(zat));
    const double rho_1 = -beta * x0;
    const double drho = hx_ll[c];
    const double rho_i = rho_1 + static_cast<double>(i) * drho;

    // Strictly concave f(r) = alpha*r + beta*log(r) - rho_i: upper guess ensures f(rn) > 0 and monotonic convergence
    double rn = (rho_i < 0.0) ? exp(rho_i / beta) : ((2.0 * rho_i + 1.0) / alpha);
    if (rn <= 1.0e-30) rn = 1.0e-30;
    for (int it = 0; it < 24; ++it) {
        const double eps = (alpha * rn + beta * log(rn) - rho_i) / (alpha * rn + beta);
        rn = rn * (1.0 - eps);
        if (fabs(eps) <= 1.0e-10) break;
    }
    rx_all[tid] = rn;
}

__device__ __forceinline__ double f1_d(double x, double wp2, double xk, double e, double eta2) {
    const double yi = 1.0 / x;
    const double yi2 = yi * yi;
    const double wq = sqrt(wp2 + kOtVxc * yi2 + 0.25 * yi2 * yi2);
    const double t1 = 0.5 * (xk + yi) * (xk + yi) - e + wq;
    const double t2 = 0.5 * (xk - yi) * (xk - yi) - e + wq;
    const double r = (t1 * t1 + eta2) / (t2 * t2 + eta2);
    return 0.5 * log(r) * yi / wq;
}

__device__ __forceinline__ double f2_d(double x, double wp2, double xk, double e, double eta2) {
    const double x2 = x * x;
    const double wq = sqrt(wp2 + kOtVxc * x2 + 0.25 * x2 * x2);
    const double t1 = 0.5 - e - wq;
    const double t2 = 0.5 * (xk - x) * (xk - x) - e - wq;
    const double t3 = t2 + 2.0 * wq;
    const double t4 = 0.5 - e + wq;
    const double r = ((t1 * t1 + eta2) * (t3 * t3 + eta2)) /
                     ((t2 * t2 + eta2) * (t4 * t4 + eta2));
    return 0.5 * log(r) / (wq * x);
}

__device__ __forceinline__ double f3_d(double x, double wp2, double xk, double e, double eta2) {
    const double x2 = x * x;
    const double wq = sqrt(wp2 + kOtVxc * x2 + 0.25 * x2 * x2);
    const double t1 = 0.5 * (xk + x) * (xk + x) - e + wq;
    const double t2 = 0.5 * (xk - x) * (xk - x) - e + wq;
    const double r = (t1 * t1 + eta2) / (t2 * t2 + eta2);
    return 0.5 * log(r) / (wq * x);
}

__constant__ double c_gauss_W[12] = {
    0.10122853629037626, 0.22238103445337447, 0.31370664587788729, 0.36268378337836198,
    0.02715245941175409, 0.06225352393864789, 0.09515851168249278, 0.12462897125553387,
    0.14959598881657673, 0.16915651939500254, 0.18260341504492359, 0.18945061045506850
};
__constant__ double c_gauss_X[12] = {
    0.96028985649753623, 0.79666647741362674, 0.52553240991632899, 0.18343464249564980,
    0.98940093499164993, 0.94457502307323258, 0.86563120238783174, 0.75540440835500303,
    0.61787624440264375, 0.45801677765722739, 0.28160355077925891, 0.09501250983763744
};
__constant__ float c_gauss_Wf[12] = {
    0.101228536f, 0.222381034f, 0.313706646f, 0.362683783f,
    0.027152459f, 0.062253524f, 0.095158512f, 0.124628971f,
    0.149595989f, 0.169156519f, 0.182603415f, 0.189450610f
};
__constant__ float c_gauss_Xf[12] = {
    0.960289856f, 0.796666477f, 0.525532410f, 0.183434642f,
    0.989400935f, 0.944575023f, 0.865631202f, 0.755404408f,
    0.617876244f, 0.458016778f, 0.281603551f, 0.095012510f
};

template <int FID>
__device__ double gauss_adapt_d(double a, double b, double eps, double wp2, double xk, double e, double eta2) {
    if (b == a) return 0.0;
    double gauss = 0.0;
    const double cst = 0.005 / (b - a);
    double bb = a;
    while (true) {
        double aa = bb;
        bb = b;
        while (true) {
            const double c1 = 0.5 * (bb + aa);
            const double c2 = 0.5 * (bb - aa);
            double s8 = 0.0;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const double u = c2 * c_gauss_X[i];
                if constexpr (FID == 1) s8 += c_gauss_W[i] * (f1_d(c1 + u, wp2, xk, e, eta2) + f1_d(c1 - u, wp2, xk, e, eta2));
                else if constexpr (FID == 2) s8 += c_gauss_W[i] * (f2_d(c1 + u, wp2, xk, e, eta2) + f2_d(c1 - u, wp2, xk, e, eta2));
                else s8 += c_gauss_W[i] * (f3_d(c1 + u, wp2, xk, e, eta2) + f3_d(c1 - u, wp2, xk, e, eta2));
            }
            s8 *= c2;
            double s16 = 0.0;
            #pragma unroll
            for (int i = 4; i < 12; ++i) {
                const double u = c2 * c_gauss_X[i];
                if constexpr (FID == 1) s16 += c_gauss_W[i] * (f1_d(c1 + u, wp2, xk, e, eta2) + f1_d(c1 - u, wp2, xk, e, eta2));
                else if constexpr (FID == 2) s16 += c_gauss_W[i] * (f2_d(c1 + u, wp2, xk, e, eta2) + f2_d(c1 - u, wp2, xk, e, eta2));
                else s16 += c_gauss_W[i] * (f3_d(c1 + u, wp2, xk, e, eta2) + f3_d(c1 - u, wp2, xk, e, eta2));
            }
            s16 *= c2;
            if (fabs(s16 - s8) <= eps * (1.0 + fabs(s16))) {
                gauss += s16;
                if (bb == b) return gauss;
                break;
            }
            bb = c1;
            if (1.0 + fabs(cst * c2) == 1.0) return gauss + s16;
        }
    }
}

__device__ __forceinline__ float f1_f(float x, float wp2, float xk, float e, float eta2) {
    const float yi = 1.0f / x;
    const float yi2 = yi * yi;
    const float wq = sqrtf(wp2 + (1.0f / 3.0f) * yi2 + 0.25f * yi2 * yi2);
    const float t1 = 0.5f * (xk + yi) * (xk + yi) - e + wq;
    const float t2 = 0.5f * (xk - yi) * (xk - yi) - e + wq;
    const float r = (t1 * t1 + eta2) / (t2 * t2 + eta2);
    return 0.5f * __logf(r) * yi / wq;
}

__device__ __forceinline__ float f2_f(float x, float wp2, float xk, float e, float eta2) {
    const float x2 = x * x;
    const float wq = sqrtf(wp2 + (1.0f / 3.0f) * x2 + 0.25f * x2 * x2);
    const float t1 = 0.5f - e - wq;
    const float t2 = 0.5f * (xk - x) * (xk - x) - e - wq;
    const float t3 = t2 + 2.0f * wq;
    const float t4 = 0.5f - e + wq;
    const float r = ((t1 * t1 + eta2) * (t3 * t3 + eta2)) /
                    ((t2 * t2 + eta2) * (t4 * t4 + eta2));
    return 0.5f * __logf(r) / (wq * x);
}

__device__ __forceinline__ float f3_f(float x, float wp2, float xk, float e, float eta2) {
    const float x2 = x * x;
    const float wq = sqrtf(wp2 + (1.0f / 3.0f) * x2 + 0.25f * x2 * x2);
    const float t1 = 0.5f * (xk + x) * (xk + x) - e + wq;
    const float t2 = 0.5f * (xk - x) * (xk - x) - e + wq;
    const float r = (t1 * t1 + eta2) / (t2 * t2 + eta2);
    return 0.5f * __logf(r) / (wq * x);
}

template <int FID, bool GUARD_FP64>
__device__ float gauss_adapt_f(float a, float b, float eps, float wp2, float xk, float e, float eta2, bool& near_boundary) {
    if (b == a) return 0.0f;
    float gauss = 0.0f;
    const float cst = 0.005f / (b - a);
    float bb = a;
    while (true) {
        float aa = bb;
        bb = b;
        while (true) {
            const float c1 = 0.5f * (bb + aa);
            const float c2 = 0.5f * (bb - aa);
            float s8 = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float u = c2 * c_gauss_Xf[i];
                if constexpr (FID == 1) s8 += c_gauss_Wf[i] * (f1_f(c1 + u, wp2, xk, e, eta2) + f1_f(c1 - u, wp2, xk, e, eta2));
                else if constexpr (FID == 2) s8 += c_gauss_Wf[i] * (f2_f(c1 + u, wp2, xk, e, eta2) + f2_f(c1 - u, wp2, xk, e, eta2));
                else s8 += c_gauss_Wf[i] * (f3_f(c1 + u, wp2, xk, e, eta2) + f3_f(c1 - u, wp2, xk, e, eta2));
            }
            s8 *= c2;
            float s16 = 0.0f;
            #pragma unroll
            for (int i = 4; i < 12; ++i) {
                const float u = c2 * c_gauss_Xf[i];
                if constexpr (FID == 1) s16 += c_gauss_Wf[i] * (f1_f(c1 + u, wp2, xk, e, eta2) + f1_f(c1 - u, wp2, xk, e, eta2));
                else if constexpr (FID == 2) s16 += c_gauss_Wf[i] * (f2_f(c1 + u, wp2, xk, e, eta2) + f2_f(c1 - u, wp2, xk, e, eta2));
                else s16 += c_gauss_Wf[i] * (f3_f(c1 + u, wp2, xk, e, eta2) + f3_f(c1 - u, wp2, xk, e, eta2));
            }
            s16 *= c2;
            const float diff = fabsf(s16 - s8);
            const float thresh = eps * (1.0f + fabsf(s16));
            if constexpr (GUARD_FP64) {
                if (fabsf(diff - thresh) <= 1.5e-5f * (1.0f + fabsf(s16))) {
                    near_boundary = true;
                    return 0.0f;
                }
            }
            if (diff <= thresh) {
                gauss += s16;
                if (bb == b) return gauss;
                break;
            }
            bb = c1;
            if (1.0f + fabsf(cst * c2) == 1.0f) return gauss + s16;
        }
    }
}

__device__ double eval_hl_real_d(double rsp, double eken, int nedhlp, double a_hl) {
    constexpr double eta2 = kEtaVxc * kEtaVxc;
    const double ef = 1.0 / ((a_hl * rsp) * (a_hl * rsp));
    const double xk = (eken < 0.0) ? 1.0 : sqrt(1.0 + eken / ef);
    const double wp2 = 4.0 * a_hl * rsp / (3.0 * kPi);
    const double xk2 = xk * xk;
    const double xkp = xk + 1.0;
    const double xkm = xk - 1.0;
    const double xkpi = 1.0 / xkp;
    const double flg = log((xkp + eta2) / (xkm + eta2));
    const double edxc = (1.0 - xk2) / xk * 0.5 * flg;
    const double vedx = 1.5 * wp2 * (1.0 + edxc);
    double vsex = 0.0, vch = 0.0;
    if (nedhlp == 0) {
        const double e_hl = 0.5 * xk2;
        vsex = 0.75 * wp2 * wp2 / xk * gauss_adapt_d<2>(xkm, xkp, kEpsVxc, wp2, xk, e_hl, eta2);
        const double vch1 = gauss_adapt_d<3>(0.0, xkp, kEpsVxc, wp2, xk, e_hl, eta2);
        const double vch2 = gauss_adapt_d<1>(0.0, xkpi, kEpsVxc, wp2, xk, e_hl, eta2);
        vch = 0.75 * wp2 * wp2 / xk * (vch1 + vch2);
    }
    return -ef * (vedx + vsex + vch);
}

template <bool GUARD_FP64>
__device__ __forceinline__ double eval_hl_real_f32_only(double rsp_d, double eken_d, int nedhlp, double a_hl, bool& nb) {
    const float a_f = static_cast<float>(a_hl);
    constexpr float eta2 = 1.0e-6f;
    const float rsp = static_cast<float>(rsp_d);
    const float eken = static_cast<float>(eken_d);
    const float ef = 1.0f / ((a_f * rsp) * (a_f * rsp));
    const float xk = (eken < 0.0f) ? 1.0f : sqrtf(1.0f + eken / ef);
    const float wp2 = 4.0f * a_f * rsp / (3.0f * static_cast<float>(kPi));
    const float xk2 = xk * xk;
    const float xkp = xk + 1.0f;
    const float xkm = xk - 1.0f;
    const float xkpi = 1.0f / xkp;
    const float flg = __logf((xkp + eta2) / (xkm + eta2));
    const float edxc = (1.0f - xk2) / xk * 0.5f * flg;
    const float vedx = 1.5f * wp2 * (1.0f + edxc);
    float vsex = 0.0f, vch = 0.0f;
    if (nedhlp == 0) {
        const float e_hl = 0.5f * xk2;
        const float c_fac = 0.75f * wp2 * wp2 / xk;
        vsex = c_fac * gauss_adapt_f<2, GUARD_FP64>(xkm, xkp, 1.0e-3f, wp2, xk, e_hl, eta2, nb);
        const float vch1 = (GUARD_FP64 && nb) ? 0.0f : gauss_adapt_f<3, GUARD_FP64>(0.0f, xkp, 1.0e-3f, wp2, xk, e_hl, eta2, nb);
        const float vch2 = (GUARD_FP64 && nb) ? 0.0f : gauss_adapt_f<1, GUARD_FP64>(0.0f, xkpi, 1.0e-3f, wp2, xk, e_hl, eta2, nb);
        if constexpr (GUARD_FP64) {
            if (nb) return 0.0;
        }
        vch = c_fac * (vch1 + vch2);
    }
    return -static_cast<double>(ef * (vedx + vsex + vch));
}

__device__ double eval_hl_real_guarded_f32(double rsp_d, double eken_d, int nedhlp, double a_hl) {
    if (nedhlp != 0) return eval_hl_real_d(rsp_d, eken_d, nedhlp, a_hl);
    bool nb = false;
    const double val = eval_hl_real_f32_only<true>(rsp_d, eken_d, nedhlp, a_hl, nb);
    if (nb) return eval_hl_real_d(rsp_d, eken_d, nedhlp, a_hl);
    return val;
}

__device__ double eval_hl_real_unguarded_f32(double rsp_d, double eken_d, int nedhlp, double a_hl) {
    bool nb = false;
    return eval_hl_real_f32_only<false>(rsp_d, eken_d, nedhlp, a_hl, nb);
}

__device__ double eval_hl_imag_d(double rsp, double eken, double a_hl, double sqr3) {
    constexpr double ts2 = 729.0;
    constexpr double t2 = 32.0;
    const double ef = 1.0 / ((a_hl * rsp) * (a_hl * rsp));
    const double xk = (eken < 0.0) ? 1.0 : sqrt(1.0 + eken / ef);
    const double wp2 = 4.0 * a_hl * rsp / (3.0 * kPi);
    const double wp = sqrt(wp2);
    const double xk2 = xk * xk;

    double xkl = 0.0;
    if (wp2 < t2 / ts2) {
        const double c1 = ts2 * wp2 / 16.0;
        const double v = fmin(1.0, fmax(-1.0, 1.0 - c1));
        const double phit = acos(v) * kOtVxc;
        double s, c;
        sincos(phit, &s, &c);
        xkl = 1.0 + (2.0 / 9.0) * (-1.0 + c + sqr3 * s);
    } else {
        const double q = (16.0 - ts2 * wp2) / 54.0;
        const double del = (ts2 * wp2 - t2) * wp2 / 4.0;
        const double srdel = sqrt(fmax(0.0, del));
        const double v2 = -q - srdel;
        const double v1 = -q + srdel;
        xkl = 7.0 / 9.0 + kOtVxc * (cbrt(fmax(0.0, v1)) + cbrt(v2));
    }
    if (xk <= xkl) return 0.0;
    const double rad_m2 = 4.0 / 9.0 - 4.0 * wp2 + (xk2 - 1.0) * (xk2 - 1.0);
    const double xm2 = -2.0 * kOtVxc + sqrt(fmax(0.0, rad_m2));
    const double denom = 2.0 * (xk2 - kOtVxc) * (xk2 - kOtVxc) * (xk2 - kOtVxc);
    const double c1 = (27.0 * xk2 * wp2) / denom;
    const double v = fmin(1.0, fmax(-1.0, 1.0 - c1));
    const double phit = kOtVxc * acos(v);
    double s, c;
    sincos(phit, &s, &c);
    const double xk1 = (1.0 - c + sqr3 * s) * (xk2 - kOtVxc) / (3.0 * xk);
    const double xk12 = xk1 * xk1;
    const double an = xm2 * (xk12 * (1.0 - 3.0 * wp) + 6.0 * wp * (wp + xk * xk1));
    const double ad = xk12 * (xm2 + 3.0 * wp * (xk2 - 1.0 + 2.0 * wp));
    return ef * (3.0 * kPi / 8.0 * (wp * wp * wp) / xk * log(an / ad));
}

__device__ double eval_hl_imag_f32(double rsp_d, double eken_d, double a_hl) {
    const float a_f = static_cast<float>(a_hl);
    const float sqr3 = sqrtf(3.0f);
    constexpr float ot = 1.0f / 3.0f;
    constexpr float ts2 = 729.0f;
    constexpr float t2 = 32.0f;
    constexpr float pi_f = static_cast<float>(kPi);
    const float rsp = static_cast<float>(rsp_d);
    const float eken = static_cast<float>(eken_d);
    const float ef = 1.0f / ((a_f * rsp) * (a_f * rsp));
    const float xk = (eken < 0.0f) ? 1.0f : sqrtf(1.0f + eken / ef);
    const float wp2 = 4.0f * a_f * rsp / (3.0f * pi_f);
    const float wp = sqrtf(wp2);
    const float xk2 = xk * xk;

    float xkl = 0.0f;
    if (wp2 < t2 / ts2) {
        const float c1 = ts2 * wp2 / 16.0f;
        const float v = fminf(1.0f, fmaxf(-1.0f, 1.0f - c1));
        const float phit = acosf(v) * ot;
        float s, c;
        __sincosf(phit, &s, &c);
        xkl = 1.0f + (2.0f / 9.0f) * (-1.0f + c + sqr3 * s);
    } else {
        const float q = (16.0f - ts2 * wp2) / 54.0f;
        const float del = (ts2 * wp2 - t2) * wp2 / 4.0f;
        const float srdel = sqrtf(fmaxf(0.0f, del));
        const float v2 = -q - srdel;
        const float v1 = -q + srdel;
        xkl = 7.0f / 9.0f + ot * (cbrtf(fmaxf(0.0f, v1)) + cbrtf(v2));
    }
    if (xk <= xkl) return 0.0;
    const float rad_m2 = 4.0f / 9.0f - 4.0f * wp2 + (xk2 - 1.0f) * (xk2 - 1.0f);
    const float xm2 = -2.0f * ot + sqrtf(fmaxf(0.0f, rad_m2));
    const float denom = 2.0f * (xk2 - ot) * (xk2 - ot) * (xk2 - ot);
    const float c1 = (27.0f * xk2 * wp2) / denom;
    const float v = fminf(1.0f, fmaxf(-1.0f, 1.0f - c1));
    const float phit = ot * acosf(v);
    float s, c;
    __sincosf(phit, &s, &c);
    const float xk1 = (1.0f - c + sqr3 * s) * (xk2 - ot) / (3.0f * xk);
    const float xk12 = xk1 * xk1;
    const float an = xm2 * (xk12 * (1.0f - 3.0f * wp) + 6.0f * wp * (wp + xk * xk1));
    const float ad = xk12 * (xm2 + 3.0f * wp * (xk2 - 1.0f + 2.0f * wp));
    return static_cast<double>(ef * (3.0f * pi_f / 8.0f * (wp * wp * wp) / xk * __logf(an / ad)));
}

__global__ void kernel_vxc_ref(
    int sub_ne,
    int n_species,
    const int* __restrict__ sp_ref_env,
    const int* __restrict__ env_kmax_max,
    const double* __restrict__ rs_vxc_env,
    const double* __restrict__ eken_arr,
    int imvhl,
    int nedhlp,
    int prec_mode,
    double a_hl,
    double sqr3,
    double* __restrict__ ref_re,
    double* __restrict__ ref_im) {
    const int st = blockIdx.x;
    const int sb = st / n_species;
    const int s = st - sb * n_species;
    const int ref_e = sp_ref_env[s];
    if (ref_e < 0) return;

    const int km = env_kmax_max[ref_e];
    const double eken = eken_arr[sb];
    const double* rsv = rs_vxc_env + static_cast<size_t>(ref_e) * 441;
    const size_t out_off = (static_cast<size_t>(sb) * n_species + s) * 441;

    for (int k = 1 + threadIdx.x; k <= km; k += blockDim.x) {
        const double rsp = __ldg(&rsv[k]);
        ref_re[out_off + k] = (prec_mode == PHAGEN_PRECISION_SINGLE)
            ? eval_hl_real_unguarded_f32(rsp, eken, nedhlp, a_hl)
            : eval_hl_real_d(rsp, eken, nedhlp, a_hl);
        if (imvhl != 0) {
            ref_im[out_off + k] = (prec_mode == PHAGEN_PRECISION_SINGLE)
                ? eval_hl_imag_f32(rsp, eken, a_hl)
                : eval_hl_imag_d(rsp, eken, a_hl, sqr3);
        }
    }
}

constexpr int kVxcChebPanels = 64;
constexpr int kVxcChebNodes = 12;
constexpr int kVxcChebMaxRefine = 16;
constexpr int kVxcChebSub = 8;
constexpr double kVxcChebRsMin = 1.0e-4;
constexpr double kVxcChebRsMax = 16.0;

__device__ __forceinline__ const double* vxc_cheb_lookup(
    double rsp,
    double cheb_umin,
    double cheb_umax,
    double cheb_inv_h,
    const double* cheb_c,
    const unsigned char* cheb_ok,
    const double* cheb_fc,
    const unsigned char* cheb_fok,
    double& t_out) {
    if (!cheb_ok) return nullptr;
    const double u = log(rsp);
    if (u < cheb_umin || u > cheb_umax) return nullptr;
    const double pos = (u - cheb_umin) * cheb_inv_h;
    int p = static_cast<int>(pos);
    if (p < 0) p = 0;
    if (p >= kVxcChebPanels) p = kVxcChebPanels - 1;
    const unsigned char status = cheb_ok[p];
    if (status == 0) return nullptr;
    const double frac = pos - static_cast<double>(p);
    if (status == 1) {
        t_out = 2.0 * frac - 1.0;
        return cheb_c ? (cheb_c + p * kVxcChebNodes) : reinterpret_cast<const double*>(1);
    }
    const int slot = static_cast<int>(status) - 2;
    const double fsub = frac * static_cast<double>(kVxcChebSub);
    int s = static_cast<int>(fsub);
    if (s < 0) s = 0;
    if (s >= kVxcChebSub) s = kVxcChebSub - 1;
    const int fidx = slot * kVxcChebSub + s;
    if (!cheb_fok || !cheb_fok[fidx]) return nullptr;
    t_out = 2.0 * (fsub - static_cast<double>(s)) - 1.0;
    return cheb_fc ? (cheb_fc + fidx * kVxcChebNodes) : reinterpret_cast<const double*>(1);
}

__device__ __forceinline__ bool eval_hl_cheb_d(
    double rsp,
    double eken,
    double a_hl,
    double cheb_umin,
    double cheb_umax,
    double cheb_inv_h,
    const double* cheb_c,
    const unsigned char* cheb_ok,
    const double* cheb_fc,
    const unsigned char* cheb_fok,
    double& out_re) {
    double t = 0.0;
    const double* c = vxc_cheb_lookup(rsp, cheb_umin, cheb_umax, cheb_inv_h, cheb_c, cheb_ok, cheb_fc, cheb_fok, t);
    if (!c) return false;
    const double two_t = 2.0 * t;
    double b1 = 0.0, b2 = 0.0;
    #pragma unroll
    for (int k = kVxcChebNodes - 1; k >= 1; --k) {
        const double b0 = __ldg(&c[k]) + two_t * b1 - b2;
        b2 = b1;
        b1 = b0;
    }
    const double g_val = __ldg(&c[0]) + t * b1 - b2;
    constexpr double eta2 = kEtaVxc * kEtaVxc;
    const double ef = 1.0 / ((a_hl * rsp) * (a_hl * rsp));
    const double xk = (eken < 0.0) ? 1.0 : sqrt(1.0 + eken / ef);
    const double wp2 = 4.0 * a_hl * rsp / (3.0 * kPi);
    const double flg = log((xk + 1.0 + eta2) / (xk - 1.0 + eta2));
    const double vedx = 1.5 * wp2 * (1.0 + (1.0 - xk * xk) / xk * 0.5 * flg);
    out_re = -ef * (vedx + g_val);
    return true;
}

__device__ __forceinline__ bool eval_hl_cheb_f32(
    double rsp_d,
    double eken_d,
    double a_hl_d,
    double cheb_umin,
    double cheb_umax,
    double cheb_inv_h,
    const double* cheb_c,
    const unsigned char* cheb_ok,
    const double* cheb_fc,
    const unsigned char* cheb_fok,
    double& out_re) {
    double t_d = 0.0;
    const double* c = vxc_cheb_lookup(rsp_d, cheb_umin, cheb_umax, cheb_inv_h, cheb_c, cheb_ok, cheb_fc, cheb_fok, t_d);
    if (!c) return false;
    const float t = static_cast<float>(t_d);
    const float two_t = 2.0f * t;
    float b1 = 0.0f, b2 = 0.0f;
    #pragma unroll
    for (int k = kVxcChebNodes - 1; k >= 1; --k) {
        const float b0 = static_cast<float>(__ldg(&c[k])) + two_t * b1 - b2;
        b2 = b1;
        b1 = b0;
    }
    const float g_val = static_cast<float>(__ldg(&c[0])) + t * b1 - b2;
    constexpr float eta2 = 1.0e-6f;
    constexpr float pi_f = static_cast<float>(kPi);
    const float rsp = static_cast<float>(rsp_d);
    const float eken = static_cast<float>(eken_d);
    const float a_f = static_cast<float>(a_hl_d);
    const float ef = 1.0f / ((a_f * rsp) * (a_f * rsp));
    const float xk = (eken < 0.0f) ? 1.0f : sqrtf(1.0f + eken / ef);
    const float wp2 = 4.0f * a_f * rsp / (3.0f * pi_f);
    const float flg = __logf((xk + 1.0f + eta2) / (xk - 1.0f + eta2));
    const float vedx = 1.5f * wp2 * (1.0f + (1.0f - xk * xk) / xk * 0.5f * flg);
    out_re = -static_cast<double>(ef * (vedx + g_val));
    return true;
}

__global__ void kernel_vxc(
    int sub_ne,
    int n_envs,
    int n_species,
    const int* __restrict__ env_sp,
    const int* __restrict__ env_z,
    const int* __restrict__ env_kmax_max,
    const int* __restrict__ sp_ref_env,
    const double* __restrict__ sp_rad,
    const double* __restrict__ vcoul_env,
    const double* __restrict__ rs_vxc_env,
    const double* __restrict__ ref_re,
    const double* __restrict__ ref_im,
    const double* __restrict__ eken_arr,
    const double* __restrict__ cheb_c_all,
    const unsigned char* __restrict__ cheb_ok_all,
    const double* __restrict__ cheb_fc_all,
    const unsigned char* __restrict__ cheb_fok_all,
    double cheb_umin,
    double cheb_umax,
    double cheb_inv_h,
    int irho,
    int imvhl,
    int nedhlp,
    double gamma_val,
    int prec_mode,
    double a_hl,
    double sqr3,
    double2* __restrict__ ztmp_batch) {
    const int task = blockIdx.x;
    const int sb = task / n_envs;
    const int e = task - sb * n_envs;
    const int s = env_sp[e];
    const int km = env_kmax_max[e];
    const double eken = eken_arr[sb];
    const double* rad = sp_rad + static_cast<size_t>(s) * 441;
    const double* vc = vcoul_env + static_cast<size_t>(e) * 441;
    double2* dst = ztmp_batch + (static_cast<size_t>(sb) * n_envs + e) * 442;

    if (threadIdx.x == 0) {
        dst[0] = make_double2(2.0 * static_cast<double>(env_z[e]), 0.0);
    }

    const int ref_e = (irho != 0) ? sp_ref_env[s] : -1;
    const int km_ref = (ref_e >= 0) ? env_kmax_max[ref_e] : 0;
    const double* rsv = (irho != 0) ? (rs_vxc_env + static_cast<size_t>(e) * 441) : nullptr;
    const double* rs_ref = (ref_e >= 0) ? (rs_vxc_env + static_cast<size_t>(ref_e) * 441) : nullptr;
    const size_t ref_off = (ref_e >= 0) ? ((static_cast<size_t>(sb) * n_species + s) * 441) : 0;
    const double* cheb_c = cheb_c_all ? (cheb_c_all + static_cast<size_t>(sb) * kVxcChebPanels * kVxcChebNodes) : nullptr;
    const unsigned char* cheb_ok = cheb_ok_all ? (cheb_ok_all + static_cast<size_t>(sb) * kVxcChebPanels) : nullptr;
    const double* cheb_fc = cheb_fc_all ? (cheb_fc_all + static_cast<size_t>(sb) * kVxcChebMaxRefine * kVxcChebSub * kVxcChebNodes) : nullptr;
    const unsigned char* cheb_fok = cheb_fok_all ? (cheb_fok_all + static_cast<size_t>(sb) * kVxcChebMaxRefine * kVxcChebSub) : nullptr;

    for (int k = 1 + threadIdx.x; k <= km; k += blockDim.x) {
        double vr = __ldg(&vc[k]);
        double vi = gamma_val;
        if (irho != 0) {
            const double rsp = __ldg(&rsv[k]);
            double re_cheb = 0.0;
            const bool cheb_hit = (k <= km_ref && fabs(rsp - __ldg(&rs_ref[k])) <= 1.0e-9 * __ldg(&rs_ref[k]))
                ? false
                : ((prec_mode == PHAGEN_PRECISION_SINGLE)
                    ? eval_hl_cheb_f32(rsp, eken, a_hl, cheb_umin, cheb_umax, cheb_inv_h, cheb_c, cheb_ok, cheb_fc, cheb_fok, re_cheb)
                    : eval_hl_cheb_d(rsp, eken, a_hl, cheb_umin, cheb_umax, cheb_inv_h, cheb_c, cheb_ok, cheb_fc, cheb_fok, re_cheb));
            if (k <= km_ref && fabs(rsp - __ldg(&rs_ref[k])) <= 1.0e-9 * __ldg(&rs_ref[k])) {
                vr += __ldg(&ref_re[ref_off + k]);
                if (imvhl != 0) vi += __ldg(&ref_im[ref_off + k]);
            } else if (cheb_hit) {
                vr += re_cheb;
                if (imvhl != 0) {
                    vi += (prec_mode == PHAGEN_PRECISION_DOUBLE)
                        ? eval_hl_imag_d(rsp, eken, a_hl, sqr3)
                        : eval_hl_imag_f32(rsp, eken, a_hl);
                }
            } else {
                vr += (prec_mode == PHAGEN_PRECISION_DOUBLE)
                    ? eval_hl_real_d(rsp, eken, nedhlp, a_hl)
                    : ((prec_mode == PHAGEN_PRECISION_SINGLE)
                        ? eval_hl_real_unguarded_f32(rsp, eken, nedhlp, a_hl)
                        : eval_hl_real_guarded_f32(rsp, eken, nedhlp, a_hl));
                if (imvhl != 0) {
                    vi += (prec_mode == PHAGEN_PRECISION_DOUBLE)
                        ? eval_hl_imag_d(rsp, eken, a_hl, sqr3)
                        : eval_hl_imag_f32(rsp, eken, a_hl);
                }
            }
        }
        const double rk = __ldg(&rad[k]);
        dst[k] = make_double2(-vr * rk, -vi * rk);
    }
}

__device__ __forceinline__ int vxc_rs_bin(double rsp) {
    int b = __float2int_rd((__log2f(fmaxf(static_cast<float>(rsp), 1.0e-4f)) + 14.0f) * (255.0f / 18.0f));
    if (b < 0) b = 0;
    if (b > 255) b = 255;
    return b;
}

__global__ void kernel_vxc_collect_count(
    int sub_ne,
    int n_envs,
    int n_species,
    const int* __restrict__ env_sp,
    const int* __restrict__ env_z,
    const int* __restrict__ env_kmax_max,
    const int* __restrict__ sp_ref_env,
    const double* __restrict__ sp_rad,
    const double* __restrict__ vcoul_env,
    const double* __restrict__ rs_vxc_env,
    const double* __restrict__ ref_re,
    const double* __restrict__ ref_im,
    const double* __restrict__ eken_arr,
    const double* __restrict__ cheb_c_all,
    const unsigned char* __restrict__ cheb_ok_all,
    const double* __restrict__ cheb_fc_all,
    const unsigned char* __restrict__ cheb_fok_all,
    double cheb_umin,
    double cheb_umax,
    double cheb_inv_h,
    int imvhl,
    double gamma_val,
    int prec_mode,
    double a_hl,
    double sqr3,
    double2* __restrict__ ztmp_batch,
    int* __restrict__ bin_counts) {
    const int task = blockIdx.x;
    const int sb = task / n_envs;
    const int e = task - sb * n_envs;
    const int s = env_sp[e];
    const int km = env_kmax_max[e];
    const double eken = eken_arr[sb];
    const double* rad = sp_rad + static_cast<size_t>(s) * 441;
    const double* vc = vcoul_env + static_cast<size_t>(e) * 441;
    double2* dst = ztmp_batch + (static_cast<size_t>(sb) * n_envs + e) * 442;

    if (threadIdx.x == 0) {
        dst[0] = make_double2(2.0 * static_cast<double>(env_z[e]), 0.0);
    }

    const int ref_e = sp_ref_env[s];
    const int km_ref = (ref_e >= 0) ? env_kmax_max[ref_e] : 0;
    const double* rsv = rs_vxc_env + static_cast<size_t>(e) * 441;
    const double* rs_ref = (ref_e >= 0) ? (rs_vxc_env + static_cast<size_t>(ref_e) * 441) : nullptr;
    const size_t ref_off = (ref_e >= 0) ? ((static_cast<size_t>(sb) * n_species + s) * 441) : 0;
    const double* cheb_c = cheb_c_all ? (cheb_c_all + static_cast<size_t>(sb) * kVxcChebPanels * kVxcChebNodes) : nullptr;
    const unsigned char* cheb_ok = cheb_ok_all ? (cheb_ok_all + static_cast<size_t>(sb) * kVxcChebPanels) : nullptr;
    const double* cheb_fc = cheb_fc_all ? (cheb_fc_all + static_cast<size_t>(sb) * kVxcChebMaxRefine * kVxcChebSub * kVxcChebNodes) : nullptr;
    const unsigned char* cheb_fok = cheb_fok_all ? (cheb_fok_all + static_cast<size_t>(sb) * kVxcChebMaxRefine * kVxcChebSub) : nullptr;

    for (int k = 1 + threadIdx.x; k <= km; k += blockDim.x) {
        const double rsp = __ldg(&rsv[k]);
        double re_cheb = 0.0;
        const bool is_ref = (k <= km_ref && fabs(rsp - __ldg(&rs_ref[k])) <= 1.0e-9 * __ldg(&rs_ref[k]));
        const bool is_cheb = !is_ref && ((prec_mode == PHAGEN_PRECISION_SINGLE)
            ? eval_hl_cheb_f32(rsp, eken, a_hl, cheb_umin, cheb_umax, cheb_inv_h, cheb_c, cheb_ok, cheb_fc, cheb_fok, re_cheb)
            : eval_hl_cheb_d(rsp, eken, a_hl, cheb_umin, cheb_umax, cheb_inv_h, cheb_c, cheb_ok, cheb_fc, cheb_fok, re_cheb));
        if (is_ref) {
            const double vr = __ldg(&vc[k]) + __ldg(&ref_re[ref_off + k]);
            const double vi = gamma_val + ((imvhl != 0) ? __ldg(&ref_im[ref_off + k]) : 0.0);
            const double rk = __ldg(&rad[k]);
            dst[k] = make_double2(-vr * rk, -vi * rk);
        } else if (is_cheb) {
            const double vr = __ldg(&vc[k]) + re_cheb;
            const double vi = gamma_val + ((imvhl != 0)
                ? ((prec_mode == PHAGEN_PRECISION_SINGLE)
                    ? eval_hl_imag_f32(rsp, eken, a_hl)
                    : eval_hl_imag_d(rsp, eken, a_hl, sqr3))
                : 0.0);
            const double rk = __ldg(&rad[k]);
            dst[k] = make_double2(-vr * rk, -vi * rk);
        } else {
            const int bin = sb * 256 + vxc_rs_bin(rsp);
            atomicAdd(&bin_counts[bin], 1);
        }
    }
}

__global__ void kernel_vxc_prefix_sum(
    int n_bins,
    const int* __restrict__ bin_counts,
    int* __restrict__ bin_offsets,
    int* __restrict__ bin_cursor,
    int* __restrict__ fp64_count) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        int acc = 0;
        for (int i = 0; i < n_bins; ++i) {
            bin_offsets[i] = acc;
            bin_cursor[i] = acc;
            acc += bin_counts[i];
        }
        bin_offsets[n_bins] = acc;
        *fp64_count = 0;
    }
}

__global__ void kernel_vxc_scatter(
    int sub_ne,
    int n_envs,
    int n_species,
    const int* __restrict__ env_sp,
    const int* __restrict__ env_kmax_max,
    const int* __restrict__ sp_ref_env,
    const double* __restrict__ rs_vxc_env,
    const unsigned char* __restrict__ cheb_ok_all,
    const unsigned char* __restrict__ cheb_fok_all,
    double cheb_umin,
    double cheb_umax,
    double cheb_inv_h,
    int* __restrict__ bin_cursor,
    int* __restrict__ miss_tasks) {
    const int task = blockIdx.x;
    const int sb = task / n_envs;
    const int e = task - sb * n_envs;
    const int s = env_sp[e];
    const int km = env_kmax_max[e];
    const int ref_e = sp_ref_env[s];
    const int km_ref = (ref_e >= 0) ? env_kmax_max[ref_e] : 0;
    const double* rsv = rs_vxc_env + static_cast<size_t>(e) * 441;
    const double* rs_ref = (ref_e >= 0) ? (rs_vxc_env + static_cast<size_t>(ref_e) * 441) : nullptr;
    const unsigned char* cheb_ok = cheb_ok_all ? (cheb_ok_all + static_cast<size_t>(sb) * kVxcChebPanels) : nullptr;
    const unsigned char* cheb_fok = cheb_fok_all ? (cheb_fok_all + static_cast<size_t>(sb) * kVxcChebMaxRefine * kVxcChebSub) : nullptr;

    for (int k = 1 + threadIdx.x; k <= km; k += blockDim.x) {
        const double rsp = __ldg(&rsv[k]);
        double t_unused = 0.0;
        const bool is_ref = (k <= km_ref && fabs(rsp - __ldg(&rs_ref[k])) <= 1.0e-9 * __ldg(&rs_ref[k]));
        const bool is_cheb = !is_ref && (vxc_cheb_lookup(rsp, cheb_umin, cheb_umax, cheb_inv_h, nullptr, cheb_ok, nullptr, cheb_fok, t_unused) != nullptr);
        if (!is_ref && !is_cheb) {
            const int bin = sb * 256 + vxc_rs_bin(rsp);
            const int slot = atomicAdd(&bin_cursor[bin], 1);
            miss_tasks[slot] = task * 441 + k;
        }
    }
}

template <bool GUARD_FP64>
__global__ void kernel_vxc_eval_fp32(
    int n_misses,
    int n_envs,
    const int* __restrict__ miss_tasks,
    const int* __restrict__ env_sp,
    const double* __restrict__ sp_rad,
    const double* __restrict__ vcoul_env,
    const double* __restrict__ rs_vxc_env,
    const double* __restrict__ eken_arr,
    int imvhl,
    int nedhlp,
    double gamma_val,
    double a_hl,
    double2* __restrict__ ztmp_batch,
    int* __restrict__ fp64_count,
    int* __restrict__ fp64_tasks) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_misses) return;

    const int packed = __ldg(&miss_tasks[idx]);
    const int task = packed / 441;
    const int k = packed - task * 441;
    const int sb = task / n_envs;
    const int e = task - sb * n_envs;
    const int s = __ldg(&env_sp[e]);

    const double rsp = __ldg(&rs_vxc_env[static_cast<size_t>(e) * 441 + k]);
    const double eken = __ldg(&eken_arr[sb]);

    bool nb = false;
    const double re_xc = eval_hl_real_f32_only<GUARD_FP64>(rsp, eken, nedhlp, a_hl, nb);
    if constexpr (GUARD_FP64) {
        if (nb) {
            const int fslot = atomicAdd(fp64_count, 1);
            fp64_tasks[fslot] = packed;
            return;
        }
    }

    const double vr = __ldg(&vcoul_env[static_cast<size_t>(e) * 441 + k]) + re_xc;
    const double vi = gamma_val + ((imvhl != 0) ? eval_hl_imag_f32(rsp, eken, a_hl) : 0.0);
    const double rk = __ldg(&sp_rad[static_cast<size_t>(s) * 441 + k]);
    ztmp_batch[static_cast<size_t>(task) * 442 + k] = make_double2(-vr * rk, -vi * rk);
}

__global__ void kernel_vxc_eval_fp64(
    int n_fp64,
    int n_envs,
    const int* __restrict__ fp64_tasks,
    const int* __restrict__ env_sp,
    const double* __restrict__ sp_rad,
    const double* __restrict__ vcoul_env,
    const double* __restrict__ rs_vxc_env,
    const double* __restrict__ eken_arr,
    int imvhl,
    int nedhlp,
    double gamma_val,
    double a_hl,
    double sqr3,
    double2* __restrict__ ztmp_batch) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_fp64) return;

    const int packed = __ldg(&fp64_tasks[idx]);
    const int task = packed / 441;
    const int k = packed - task * 441;
    const int sb = task / n_envs;
    const int e = task - sb * n_envs;
    const int s = __ldg(&env_sp[e]);

    const double rsp = __ldg(&rs_vxc_env[static_cast<size_t>(e) * 441 + k]);
    const double eken = __ldg(&eken_arr[sb]);
    const double vr = __ldg(&vcoul_env[static_cast<size_t>(e) * 441 + k]) +
                      eval_hl_real_d(rsp, eken, nedhlp, a_hl);
    const double vi = gamma_val + ((imvhl != 0) ? eval_hl_imag_d(rsp, eken, a_hl, sqr3) : 0.0);
    const double rk = __ldg(&sp_rad[static_cast<size_t>(s) * 441 + k]);
    ztmp_batch[static_cast<size_t>(task) * 442 + k] = make_double2(-vr * rk, -vi * rk);
}

__global__ void kernel_vxc_scatter_vals(
    int n_tasks,
    const int* __restrict__ tasks,
    const double2* __restrict__ vals,
    double2* __restrict__ ztmp_batch) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_tasks) return;
    const int packed = __ldg(&tasks[idx]);
    const int task = packed / 441;
    const int k = packed - task * 441;
    ztmp_batch[static_cast<size_t>(task) * 442 + k] = vals[idx];
}

__device__ __forceinline__ void cinterp_quad_d(
    double x1, double2 y1,
    double x2, double2 y2,
    double x3, double2 y3,
    double x4,
    double2& y4, double2& dy4, double2& d2y4) {
    const double x1_2 = x1 * x1, x2_2 = x2 * x2, x3_2 = x3 * x3;
    const double dx32_2 = x3_2 - x2_2;
    const double dx21_2 = x2_2 - x1_2;
    const double2 dy21 = csub(y2, y1);
    const double2 dy32 = csub(y3, y2);
    const double2 top = csub(cscale(dy21, dx32_2), cscale(dy32, dx21_2));
    const double bottom = (x2 - x1) * dx32_2 - (x3 - x2) * dx21_2;
    const double inv_bot = 1.0 / bottom;
    const double2 b = cscale(top, inv_bot);
    const double2 a = cscale(csub(dy21, cscale(b, x2 - x1)), 1.0 / dx21_2);
    const double2 c = csub(y3, cadd(cscale(a, x3_2), cscale(b, x3)));
    y4 = cadd(cscale(a, x4 * x4), cadd(cscale(b, x4), c));
    dy4 = cadd(cscale(a, 2.0 * x4), b);
    d2y4 = cscale(a, 2.0);
}

template <int REL_MODE>
__global__ void kernel_vrel(
    int sub_ne,
    int n_envs,
    int n_centers,
    int rx_stride,
    const double* __restrict__ e_ryd,
    const int* __restrict__ center_sp,
    const int* __restrict__ center_env,
    const int* __restrict__ kmax_hs,
    const int* __restrict__ kmx_ll,
    const double* __restrict__ sp_rad,
    const double* __restrict__ rx_all,
    const double2* __restrict__ ztmp_batch,
    double2* __restrict__ v_main,
    double2* __restrict__ bx,
    double2* __restrict__ vxso) {
    __shared__ double sh_rad[441];
    __shared__ double2 sh_ztmp[442];

    const int task = blockIdx.x;
    const int sb = task / n_centers;
    const int c = task - sb * n_centers;
    const int tid = threadIdx.x;

    const int sp_c = __ldg(&center_sp[c]);
    const int e_c = __ldg(&center_env[c]);
    const int km = __ldg(&kmax_hs[c]);
    const int kmx = __ldg(&kmx_ll[c]);

    const double* g_rad = sp_rad + static_cast<size_t>(sp_c) * 441;
    const double2* g_ztmp = ztmp_batch + (static_cast<size_t>(sb) * n_envs + e_c) * 442;
    for (int k = tid; k <= km; k += blockDim.x) {
        sh_rad[k] = __ldg(&g_rad[k]);
        sh_ztmp[k] = load_double2_ldg(&g_ztmp[k]);
    }
    __syncthreads();

    const double ev = __ldg(&e_ryd[sb]);
    const double esafe = (ev == 0.0) ? 1.0e-8 : ev;
    const double h0 = sh_rad[1];
    const double inv_40h0 = 1.0 / (40.0 * h0);
    const size_t rx_base = static_cast<size_t>(c) * rx_stride;
    const size_t dst_base = (static_cast<size_t>(sb) * n_centers + c) * rx_stride;

    for (int i = tid; i < kmx; i += blockDim.x) {
        const double rxi = __ldg(&rx_all[rx_base + i]);
        int jlo = 0;
        if (rxi >= h0) {
            const double scaled = rxi * inv_40h0 + 1.0;
            int b = (__double2hiint(scaled) >> 20) - 1023;
            if (b < 0) b = 0;
            if (b > 10) b = 10;
            while (b > 0 && rxi < sh_rad[40 * b]) --b;
            while (b < 10 && rxi >= sh_rad[40 * (b + 1)]) ++b;
            const int base = 40 * b;
            const double inv_hb = __hiloint2double((1023 - b) << 20, 0) / h0;
            int off = static_cast<int>((rxi - sh_rad[base]) * inv_hb);
            if (off < 0) off = 0;
            if (off > 39) off = 39;
            jlo = base + off;
        }
        if (jlo > km - 1) jlo = km - 1;
        while (jlo > 0 && sh_rad[jlo] > rxi) --jlo;
        while (jlo < km - 1 && sh_rad[jlo + 1] <= rxi) ++jlo;

        int ip1 = jlo;
        if (ip1 < 0) ip1 = 0;
        if (ip1 > km - 2) ip1 = km - 2;

        double2 zx, dzx, d2zx;
        cinterp_quad_d(sh_rad[ip1], sh_ztmp[ip1], sh_rad[ip1 + 1], sh_ztmp[ip1 + 1],
                       sh_rad[ip1 + 2], sh_ztmp[ip1 + 2], rxi, zx, dzx, d2zx);
        const double inv_r = 1.0 / rxi;
        const double2 vx_v = cscale(zx, -inv_r);
        if constexpr (REL_MODE == 0) {
            v_main[dst_base + i] = vx_v;
        } else {
            const double2 e_diff = make_double2(esafe - vx_v.x, -vx_v.y);
            const double2 denom = make_double2(1.0 + kFscs4 * e_diff.x, kFscs4 * e_diff.y);
            const double2 bx_v = cdiv(make_double2(kFscs4, 0.0), denom);
            const double2 dvx_v = cscale(csub(cscale(vx_v, 1.0), cscale(dzx, inv_r)), inv_r);
            // dvx_v = -(dzx/r - zx/r^2) = -(dzx/r + vx_v) / r
            const double2 dvx_exact = make_double2((-dzx.x * inv_r + zx.x * inv_r * inv_r),
                                                   (-dzx.y * inv_r + zx.y * inv_r * inv_r));
            (void)dvx_v;
            const double2 e_diff2 = cmul(e_diff, e_diff);
            const double2 dvx2 = cmul(dvx_exact, dvx_exact);
            const double2 term_inner = cadd(cscale(d2zx, -inv_r), cscale(cmul(bx_v, dvx2), 1.5));
            const double2 vxr_v = cadd(csub(vx_v, cscale(e_diff2, kFscs4)),
                                       cscale(cmul(bx_v, term_inner), 0.5));
            v_main[dst_base + i] = vxr_v;
            bx[dst_base + i] = bx_v;
            if constexpr (REL_MODE == 2) {
                vxso[dst_base + i] = cscale(cmul(bx_v, dvx_exact), inv_r);
            }
        }
    }
}

__device__ __forceinline__ void cinterp_quad_f(
    float x1, float2 y1,
    float x2, float2 y2,
    float x3, float2 y3,
    float x4,
    float2& y4, float2& dy4, float2& d2y4) {
    // Shift origin to center node x2 so (x_i - x2) avoids x3^2 - x2^2 cancellation in FP32
    const float u1 = x1 - x2;
    const float u3 = x3 - x2;
    const float inv_neg_u1 = -1.0f / u1;
    const float inv_u3 = 1.0f / u3;
    const float inv_span = 1.0f / (u3 - u1);
    const float2 s1 = cscale_f(csub_f(y2, y1), inv_neg_u1);
    const float2 s3 = cscale_f(csub_f(y3, y2), inv_u3);
    const float2 a = cscale_f(csub_f(s3, s1), inv_span);
    const float2 b = cscale_f(csub_f(cscale_f(s1, u3), cscale_f(s3, u1)), inv_span);
    const float u = x4 - x2;
    y4 = cadd_f(y2, cscale_f(cadd_f(b, cscale_f(a, u)), u));
    dy4 = cadd_f(b, cscale_f(a, 2.0f * u));
    d2y4 = cscale_f(a, 2.0f);
}

template <int REL_MODE>
__global__ void kernel_vrel_fp32(
    int sub_ne,
    int n_envs,
    int n_centers,
    int rx_stride,
    const double* __restrict__ e_ryd,
    const int* __restrict__ center_sp,
    const int* __restrict__ center_env,
    const int* __restrict__ kmax_hs,
    const int* __restrict__ kmx_ll,
    const double* __restrict__ sp_rad,
    const double* __restrict__ rx_all,
    const double2* __restrict__ ztmp_batch,
    float2* __restrict__ v_main_f,
    float2* __restrict__ bx_f,
    float2* __restrict__ vxso_f) {
    __shared__ float sh_rad_f[441];
    __shared__ float2 sh_ztmp_f[442];

    const int task = blockIdx.x;
    const int sb = task / n_centers;
    const int c = task - sb * n_centers;
    const int tid = threadIdx.x;

    const int sp_c = __ldg(&center_sp[c]);
    const int e_c = __ldg(&center_env[c]);
    const int km = __ldg(&kmax_hs[c]);
    const int kmx = __ldg(&kmx_ll[c]);

    const double* g_rad = sp_rad + static_cast<size_t>(sp_c) * 441;
    const double2* g_ztmp = ztmp_batch + (static_cast<size_t>(sb) * n_envs + e_c) * 442;
    for (int k = tid; k <= km; k += blockDim.x) {
        sh_rad_f[k] = static_cast<float>(__ldg(&g_rad[k]));
        const double2 zv = load_double2_ldg(&g_ztmp[k]);
        sh_ztmp_f[k] = make_float2(static_cast<float>(zv.x), static_cast<float>(zv.y));
    }
    __syncthreads();

    const double ev = __ldg(&e_ryd[sb]);
    const float esafe_f = static_cast<float>((ev == 0.0) ? 1.0e-8 : ev);
    const float h0_f = sh_rad_f[1];
    const float inv_40h0_f = 1.0f / (40.0f * h0_f);
    const size_t rx_base = static_cast<size_t>(c) * rx_stride;
    const size_t dst_base = (static_cast<size_t>(sb) * n_centers + c) * rx_stride;

    for (int i = tid; i < kmx; i += blockDim.x) {
        const float rxi_f = static_cast<float>(__ldg(&rx_all[rx_base + i]));
        int jlo = 0;
        if (rxi_f >= h0_f) {
            const float scaled = rxi_f * inv_40h0_f + 1.0f;
            int b = (__float_as_int(scaled) >> 23) - 127;
            if (b < 0) b = 0;
            if (b > 10) b = 10;
            while (b > 0 && rxi_f < sh_rad_f[40 * b]) --b;
            while (b < 10 && rxi_f >= sh_rad_f[40 * (b + 1)]) ++b;
            const int base = 40 * b;
            const float inv_hb = __int_as_float((127 - b) << 23) / h0_f;
            int off = static_cast<int>((rxi_f - sh_rad_f[base]) * inv_hb);
            if (off < 0) off = 0;
            if (off > 39) off = 39;
            jlo = base + off;
        }
        if (jlo > km - 1) jlo = km - 1;
        while (jlo > 0 && sh_rad_f[jlo] > rxi_f) --jlo;
        while (jlo < km - 1 && sh_rad_f[jlo + 1] <= rxi_f) ++jlo;

        int ip1 = jlo;
        if (ip1 < 0) ip1 = 0;
        if (ip1 > km - 2) ip1 = km - 2;

        float2 zx, dzx, d2zx;
        cinterp_quad_f(sh_rad_f[ip1], sh_ztmp_f[ip1], sh_rad_f[ip1 + 1], sh_ztmp_f[ip1 + 1],
                       sh_rad_f[ip1 + 2], sh_ztmp_f[ip1 + 2], rxi_f, zx, dzx, d2zx);
        const float inv_r = 1.0f / rxi_f;
        const float2 vx_v = cscale_f(zx, -inv_r);
        if constexpr (REL_MODE == 0) {
            v_main_f[dst_base + i] = vx_v;
        } else {
            const float kFscs4_f = static_cast<float>(kFscs4);
            const float2 e_diff = make_float2(esafe_f - vx_v.x, -vx_v.y);
            const float2 denom = make_float2(fmaf(kFscs4_f, e_diff.x, 1.0f), kFscs4_f * e_diff.y);
            const float2 bx_v = cdiv_f(make_float2(kFscs4_f, 0.0f), denom);
            const float2 dvx_exact = make_float2((-dzx.x + zx.x * inv_r) * inv_r,
                                                 (-dzx.y + zx.y * inv_r) * inv_r);
            const float2 e_diff2 = cmul_f(e_diff, e_diff);
            const float2 dvx2 = cmul_f(dvx_exact, dvx_exact);
            const float2 term_inner = cadd_f(cscale_f(d2zx, -inv_r), cscale_f(cmul_f(bx_v, dvx2), 1.5f));
            const float2 vxr_v = cadd_f(csub_f(vx_v, cscale_f(e_diff2, kFscs4_f)),
                                        cscale_f(cmul_f(bx_v, term_inner), 0.5f));
            v_main_f[dst_base + i] = vxr_v;
            bx_f[dst_base + i] = bx_v;
            if constexpr (REL_MODE == 2) {
                vxso_f[dst_base + i] = cscale_f(cmul_f(bx_v, dvx_exact), inv_r);
            }
        }
    }
}

__global__ void kernel_cast_d2_to_f2(size_t n, const double2* __restrict__ src, float2* __restrict__ dst) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const double2 v = load_double2_ldg(&src[i]);
        dst[i] = make_float2(static_cast<float>(v.x), static_cast<float>(v.y));
    }
}

__global__ void kernel_cast_abs_f2_to_d2(
    int bne,
    int n_centers,
    int rx_stride,
    int kmx0,
    int rel_mode,
    const float2* __restrict__ v_main_f,
    const float2* __restrict__ bx_f,
    const float2* __restrict__ vxso_f,
    double2* __restrict__ abs_v,
    double2* __restrict__ abs_bx,
    double2* __restrict__ abs_vxso) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(bne) * kmx0;
    if (idx >= total) return;
    const int sb = static_cast<int>(idx / kmx0);
    const int k = static_cast<int>(idx - static_cast<size_t>(sb) * kmx0);
    const size_t src_off = static_cast<size_t>(sb) * n_centers * rx_stride + k;
    const float2 vf = v_main_f[src_off];
    abs_v[idx] = make_double2(static_cast<double>(vf.x), static_cast<double>(vf.y));
    if (rel_mode >= 1 && abs_bx) {
        const float2 bf = bx_f[src_off];
        abs_bx[idx] = make_double2(static_cast<double>(bf.x), static_cast<double>(bf.y));
    }
    if (rel_mode == 2 && abs_vxso) {
        const float2 sf = vxso_f[src_off];
        abs_vxso[idx] = make_double2(static_cast<double>(sf.x), static_cast<double>(sf.y));
    }
}

/* ===================== CONTINUUM KERNELS ===================== */

__global__ void kernel_bessel_hankel(
    int b_ne,
    int b_nc,
    int l_stride,
    const double2* __restrict__ ek_complex,
    const double* __restrict__ center_rs,
    const int* __restrict__ lmax_ie_ia,
    double2* __restrict__ out_sbf,
    double2* __restrict__ out_dsbf,
    double2* __restrict__ out_shf,
    double2* __restrict__ out_dshf) {
    const size_t pair_idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(b_ne) * b_nc;
    if (pair_idx >= total) return;

    const int ie = static_cast<int>(pair_idx / b_nc);
    const int ia = static_cast<int>(pair_idx - static_cast<size_t>(ie) * b_nc);
    const int lm = __ldg(&lmax_ie_ia[pair_idx]);
    const int max_n = (lm + 1 < 3) ? 3 : (lm + 1);
    const double2 y = load_double2_ldg(&ek_complex[ie]);
    const double rs = __ldg(&center_rs[ia]);
    const double2 x = cscale(y, rs);
    const double ax = cabs_d(x);
    const double2 inv_x = cdiv(make_double2(1.0, 0.0), x);
    const size_t base = pair_idx * l_stride;
    const int n_store = lm + 1;

    // 1. Spherical Bessel j_l(x) into out_sbf[base + 0..n_store-1]
    double2 j0 = make_double2(0.0, 0.0), j1 = make_double2(0.0, 0.0);
    if (ax >= 0.5) {
        const int jmin = 15 + static_cast<int>(ax);
        const int kmax = max_n + jmin - 1;
        double2 sbf2 = make_double2(0.0, 0.0);
        const double init_s = (ax < 2.0) ? 1e-38 : 1e-25;
        double2 sbf1 = make_double2(0.5 * init_s, 0.5 * init_s);
        double xf1 = static_cast<double>(2 * kmax + 1);
        int k = max_n - 1;
        double2 s_0 = make_double2(0.0, 0.0), s_1 = make_double2(0.0, 0.0);
        #pragma unroll 1
        for (int j = 1; j <= kmax; ++j) {
            const double2 sbfk = csub(cscale(cmul(sbf1, inv_x), xf1), sbf2);
            sbf2 = sbf1;
            sbf1 = sbfk;
            xf1 -= 2.0;
            if (j >= jmin) {
                if (k == 0) s_0 = sbfk;
                if (k == 1) s_1 = sbfk;
                if (k < n_store) out_sbf[base + k] = sbfk;
                --k;
            }
            if (fabs(sbf1.x) > 0x1.0p+200 || fabs(sbf1.y) > 0x1.0p+200) {
                constexpr double kDown = 0x1.0p-300;
                sbf1 = cscale(sbf1, kDown);
                sbf2 = cscale(sbf2, kDown);
                s_0 = cscale(s_0, kDown);
                s_1 = cscale(s_1, kDown);
                for (int m = k + 1; m < n_store; ++m) out_sbf[base + m] = cscale(out_sbf[base + m], kDown);
            }
        }
        const double2 sx = csin_d(x);
        const double2 cx = ccos_d(x);
        const double2 rat = (cabs2(sx) >= cabs2(cx))
            ? cdiv(sx, cmul(x, s_0))
            : cdiv(cx, csub(s_0, cmul(x, s_1)));
        for (int m = 0; m < n_store; ++m) out_sbf[base + m] = cmul(out_sbf[base + m], rat);
        j0 = cmul(s_0, rat);
        j1 = cmul(s_1, rat);
    } else {
        const double2 z = cscale(cmul(x, x), -0.5);
        double2 a = make_double2(1.0, 0.0);
        for (int j = 1; j <= max_n; ++j) {
            double2 sbfj = a, b = a;
            #pragma unroll 1
            for (int i = 1; i <= 20; ++i) {
                b = cscale(cmul(b, z), 1.0 / static_cast<double>(i * (2 * (j + i) - 1)));
                sbfj = cadd(sbfj, b);
                if (cabs2(b) <= 1e-30 * cabs2(sbfj)) break;
            }
            if (j == 1) j0 = sbfj;
            if (j == 2) j1 = sbfj;
            if (j - 1 < n_store) out_sbf[base + j - 1] = sbfj;
            a = cscale(cmul(a, x), 1.0 / static_cast<double>(2 * j + 1));
        }
    }

    // 2. Derivatives dsbf & upward Neumann -> shf, dshf
    const double2 sx = csin_d(x);
    const double2 cx = ccos_d(x);
    double2 n_prev = cmul(make_double2(-cx.x, -cx.y), inv_x);
    double2 n_curr = cmul(csub(n_prev, sx), inv_x);

    // l == 0
    if (n_store > 0) {
        const double2 sh0 = make_double2(n_prev.x - j0.y, n_prev.y + j0.x);
        const double2 sh1 = make_double2(n_curr.x - j1.y, n_curr.y + j1.x);
        out_dsbf[base + 0] = cscale(cmul(y, j1), -1.0);
        out_shf[base + 0] = sh0;
        out_dshf[base + 0] = cscale(cmul(y, sh1), -1.0);
    }
    // l == 1
    if (n_store > 1) {
        const double2 sh1 = make_double2(n_curr.x - j1.y, n_curr.y + j1.x);
        const double2 sh0 = out_shf[base + 0];
        out_dsbf[base + 1] = cmul(y, csub(j0, cscale(cmul(j1, inv_x), 2.0)));
        out_shf[base + 1] = sh1;
        out_dshf[base + 1] = cmul(y, csub(sh0, cscale(cmul(sh1, inv_x), 2.0)));
    }
    // l >= 2
    double xf1 = 3.0;
    for (int m = 2; m < n_store; ++m) {
        const double2 n_next = csub(cscale(cmul(n_curr, inv_x), xf1), n_prev);
        n_prev = n_curr;
        n_curr = n_next;
        xf1 += 2.0;

        const double2 jm = out_sbf[base + m];
        const double2 jm1 = out_sbf[base + m - 1];
        const double2 shm = make_double2(n_curr.x - jm.y, n_curr.y + jm.x);
        const double2 shm1 = out_shf[base + m - 1];
        const double fl1 = static_cast<double>(m + 1);
        out_dsbf[base + m] = cmul(y, csub(jm1, cscale(cmul(jm, inv_x), fl1)));
        out_shf[base + m] = shm;
        out_dshf[base + m] = cmul(y, csub(shm1, cscale(cmul(shm, inv_x), fl1)));
    }
}

template <int REL_MODE>
struct ContPairSmem {
    double2 am0[kContStepTile];
    double2 vso_scaled[kContStepTile];
    double  scale[kContStepTile];
    double2 st_fac[7];
    double  st_rx[7];
    double  st_wps[7];
    double  st_wdps[7];
};

template <>
struct ContPairSmem<0> {
    double2 am0[kContStepTile];
    double  scale[kContStepTile];
    double2 st_fac[7];
    double  st_rx[7];
    double  st_wps[7];
    double  st_wdps[7];
};

template <>
struct ContPairSmem<1> {
    double2 am0[kContStepTile];
    double  scale[kContStepTile];
    double2 st_fac[7];
    double  st_rx[7];
    double  st_wps[7];
    double  st_wdps[7];
};

template <int REL_MODE, int PAIRS_PER_WARP, bool FAST_DIV>
__global__ void kernel_continuum(
    int n_energies,
    const double* __restrict__ e_ryd,
    int n_centers,
    int rx_stride,
    double alpha,
    double beta,
    const int* __restrict__ center_z,
    const double* __restrict__ center_rs,
    const double* __restrict__ center_hx,
    const int* __restrict__ center_kmx,
    const int* __restrict__ center_kplx,
    const double* __restrict__ center_rx,
    const int* __restrict__ lmax_ie_ia,
    int max_lmax,
    int warps_per_ia,
    const double2* __restrict__ v_main,
    const double2* __restrict__ bx,
    const double2* __restrict__ vxso,
    const double2* __restrict__ sbf_arr,
    const double2* __restrict__ dsbf_arr,
    const double2* __restrict__ shf_arr,
    const double2* __restrict__ dshf_arr,
    double2* __restrict__ out_tmat_p,
    double2* __restrict__ out_tmat_a) {
    __shared__ ContPairSmem<REL_MODE> smem[kContWarpsPerBlock * PAIRS_PER_WARP];

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int sub_w = (PAIRS_PER_WARP == 2) ? (lane >> 4) : 0;
    const int sub_lane = (PAIRS_PER_WARP == 2) ? (lane & 15) : lane;
    const unsigned sub_mask = (PAIRS_PER_WARP == 2)
        ? (sub_w == 0 ? 0x0000ffffu : 0xffff0000u)
        : 0xffffffffu;
    const int smem_idx = warp_id * PAIRS_PER_WARP + sub_w;

    const size_t global_sub_warp =
        (static_cast<size_t>(blockIdx.x) * kContWarpsPerBlock + warp_id) * PAIRS_PER_WARP + sub_w;
    const size_t total_sub_warps =
        static_cast<size_t>(n_energies) * static_cast<size_t>(n_centers) * static_cast<size_t>(warps_per_ia);
    if (global_sub_warp >= total_sub_warps) return;

    ContPairSmem<REL_MODE>& ws = smem[smem_idx];

    const size_t pair_idx = global_sub_warp / static_cast<size_t>(warps_per_ia);
    const int ch_tile = static_cast<int>(global_sub_warp % static_cast<size_t>(warps_per_ia));
    const int ie = static_cast<int>(pair_idx / static_cast<size_t>(n_centers));
    const int ia = static_cast<int>(pair_idx - static_cast<size_t>(ie) * n_centers);

    const int l_stride = max_lmax + 1;
    const int n_ch = (REL_MODE == 2) ? (2 * l_stride) : l_stride;
    const int tile_width = (PAIRS_PER_WARP == 2) ? 16 : 32;
    const int ch = ch_tile * tile_width + sub_lane;
    const int l = (REL_MODE == 2) ? (ch >> 1) : ch;
    const int chan = (REL_MODE == 2) ? (ch & 1) : 0;

    const int lmax_this = __ldg(&lmax_ie_ia[pair_idx]);
    const int kplx = __ldg(&center_kplx[ia]);
    const int kmx = __ldg(&center_kmx[ia]);
    const int st_start = kplx - 3;
    const int i_stop = kplx + 3;

    const size_t rx_base = static_cast<size_t>(ia) * rx_stride;
    const size_t pot_base = pair_idx * rx_stride;
    const double en = __ldg(&e_ryd[ie]);
    const double rs = __ldg(&center_rs[ia]);
    const double hx = __ldg(&center_hx[ia]);
    const double hsq12 = hx * hx * (1.0 / 12.0);

    if (sub_lane < 7) {
        ws.st_rx[sub_lane] = __ldg(&center_rx[rx_base + st_start + sub_lane]);
    }
    __syncwarp(sub_mask);
    if (sub_lane < 7) {
        const double rj = ws.st_rx[sub_lane];
        double term = 1.0, denom = 1.0, dterm = 0.0;
        #pragma unroll 1
        for (int i = 0; i < 7; ++i) {
            if (i == sub_lane) continue;
            const double ri = ws.st_rx[i];
            denom *= (rj - ri);
            term *= (rs - ri);
            double dterm1 = 1.0;
            #pragma unroll 1
            for (int k = 0; k < 7; ++k) {
                if (k == sub_lane || k == i) continue;
                dterm1 *= (rs - ws.st_rx[k]);
            }
            dterm += dterm1;
        }
        ws.st_wps[sub_lane] = term / denom;
        ws.st_wdps[sub_lane] = dterm / denom;

        const double gfac = sqrt(rj / (alpha * rj + beta)) / rj;
        if constexpr (REL_MODE == 0) {
            ws.st_fac[sub_lane] = make_double2(gfac, 0.0);
        } else {
            const double2 bi = load_double2_ldg(bx + pot_base + st_start + sub_lane);
            const double2 sb = csqrt_d(bi);
            ws.st_fac[sub_lane] = cdiv(make_double2(gfac, 0.0), sb);
        }
    }
    __syncwarp(sub_mask);

    const bool valid_slot = (ch < n_ch);
    const bool zero_slot = valid_slot && (l > lmax_this || (REL_MODE == 2 && chan == 1 && l == 0));
    const bool active = valid_slot && !zero_slot && (st_start >= 0) && (i_stop < kmx);

    const double a_ll = static_cast<double>(l) * (static_cast<double>(l) + 1.0);
    const double fscz = kFsc * static_cast<double>(__ldg(&center_z[ia]));
    const double fscz2 = fscz * fscz;
    double c_so = 0.0;
    double expr = 0.0;
    if constexpr (REL_MODE == 0) {
        expr = static_cast<double>(l + 1);
    } else if constexpr (REL_MODE == 1) {
        expr = 0.5 + sqrt(static_cast<double>(l) * static_cast<double>(l + 1) + 1.0 - fscz2);
    } else {
        if (chan == 0) {
            c_so = static_cast<double>(l);
            expr = 0.5 + sqrt(static_cast<double>(l + 1) * static_cast<double>(l + 1) - fscz2);
        } else {
            c_so = -static_cast<double>(l + 1);
            expr = 0.5 + sqrt(static_cast<double>(l) * static_cast<double>(l) - fscz2);
        }
    }

    double2 ps = make_double2(0.0, 0.0);
    double2 dps = make_double2(0.0, 0.0);
    {
        double2 p_prev = make_double2(1.0, 0.0);
        double2 p_curr = make_double2(0.0, 0.0);
        if (active) {
            const double r0 = __ldg(&center_rx[rx_base]);
            const double r1 = __ldg(&center_rx[rx_base + 1]);
            p_curr = make_double2(exp(expr * log(r1 / r0)) * sqrt((alpha + beta / r1) / (alpha + beta / r0)), 0.0);
        }

        double2 am_prev = make_double2(0.0, 0.0);
        double2 am_curr = make_double2(0.0, 0.0);
        double2 bm_curr = make_double2(0.0, 0.0);

        #pragma unroll 1
        for (int i_base = 0; i_base <= i_stop; i_base += kContStepTile) {
            const int chunk_len = min(kContStepTile, i_stop + 1 - i_base);
            for (int off = sub_lane; off < chunk_len; off += tile_width) {
                const int g_idx = i_base + off;
                const double rxi = __ldg(&center_rx[rx_base + g_idx]);
                const double ar_b = alpha * rxi + beta;
                const double inv_arb2 = 1.0 / (ar_b * ar_b);
                const double sc = hsq12 * inv_arb2;
                const double2 vi = load_double2_ldg(v_main + pot_base + g_idx);
                const double r2 = rxi * rxi;
                const double re_inner = r2 * (en - vi.x) - beta * (alpha * rxi + 0.25 * beta) * inv_arb2;
                const double im_inner = -r2 * vi.y;
                ws.am0[off] = make_double2(1.0 + re_inner * sc, im_inner * sc);
                ws.scale[off] = sc;
                if constexpr (REL_MODE == 2) {
                    const double2 vso = load_double2_ldg(vxso + pot_base + g_idx);
                    ws.vso_scaled[off] = make_double2(r2 * vso.x * sc, r2 * vso.y * sc);
                }
            }
            __syncwarp(sub_mask);

            if (active) {
                #pragma unroll 1
                for (int k = 0; k < chunk_len; ++k) {
                    const int i_cur = i_base + k;
                    double2 am_next = ws.am0[k];
                    am_next.x -= a_ll * ws.scale[k];
                    if constexpr (REL_MODE == 2) {
                        am_next = csub(am_next, cscale(ws.vso_scaled[k], c_so));
                    }

                    if (i_cur == 0) {
                        am_prev = am_next;
                        if (0 >= st_start) {
                            const int j_st = -st_start;
                            const double2 p_phys = cmul(p_prev, ws.st_fac[j_st]);
                            ps = cadd(ps, cscale(p_phys, ws.st_wps[j_st]));
                            dps = cadd(dps, cscale(p_phys, ws.st_wdps[j_st]));
                        }
                    } else if (i_cur == 1) {
                        am_curr = am_next;
                        bm_curr = make_double2(12.0 - 10.0 * am_next.x, -10.0 * am_next.y);
                        if (1 >= st_start) {
                            const int j_st = 1 - st_start;
                            const double2 p_phys = cmul(p_curr, ws.st_fac[j_st]);
                            ps = cadd(ps, cscale(p_phys, ws.st_wps[j_st]));
                            dps = cadd(dps, cscale(p_phys, ws.st_wdps[j_st]));
                        }
                    } else {
                        const double2 num = csub(cmul(bm_curr, p_curr), cmul(am_prev, p_prev));
                        const double2 p_next = FAST_DIV ? cdiv_numerov(num, am_next) : cdiv(num, am_next);
                        p_prev = p_curr;
                        p_curr = p_next;
                        am_prev = am_curr;
                        am_curr = am_next;
                        bm_curr = make_double2(12.0 - 10.0 * am_next.x, -10.0 * am_next.y);

                        const double maxp = fmax(fabs(p_curr.x), fabs(p_curr.y));
                        if (maxp > 0x1.0p+100) {
                            constexpr double kDown = 0x1.0p-100;
                            p_prev = cscale(p_prev, kDown);
                            p_curr = cscale(p_curr, kDown);
                            ps = cscale(ps, kDown);
                            dps = cscale(dps, kDown);
                        } else if (maxp > 0.0 && maxp < 0x1.0p-100) {
                            constexpr double kUp = 0x1.0p+100;
                            p_prev = cscale(p_prev, kUp);
                            p_curr = cscale(p_curr, kUp);
                            ps = cscale(ps, kUp);
                            dps = cscale(dps, kUp);
                        }

                        if (i_cur >= st_start) {
                            const int j_st = i_cur - st_start;
                            const double2 p_phys = cmul(p_curr, ws.st_fac[j_st]);
                            ps = cadd(ps, cscale(p_phys, ws.st_wps[j_st]));
                            dps = cadd(dps, cscale(p_phys, ws.st_wdps[j_st]));
                        }
                    }
                }
            }
            __syncwarp(sub_mask);
        }
    }

    if (!valid_slot) return;
    const size_t out_idx = pair_idx * l_stride + l;
    double2* dst = (REL_MODE == 2 && chan == 1) ? out_tmat_a : out_tmat_p;
    if (zero_slot || !active) {
        dst[out_idx] = make_double2(0.0, 0.0);
        return;
    }

    const double2 x_log = cdiv(dps, ps);
    const double2 jl = load_double2_ldg(&sbf_arr[out_idx]);
    const double2 djl = load_double2_ldg(&dsbf_arr[out_idx]);
    const double2 shf = load_double2_ldg(&shf_arr[out_idx]);
    const double2 dshf = load_double2_ldg(&dshf_arr[out_idx]);

    const double2 ramff = csub(cmul(jl, x_log), djl);
    const double2 denom = csub(cmul(shf, x_log), dshf);
    dst[out_idx] = cdiv(ramff, denom);
}

template <int REL_MODE>
int launch_continuum_batch(
    cudaStream_t stream,
    int b_ne,
    const double* d_e_ryd,
    const double2* d_ek_complex,
    int b_nc,
    int rx_stride,
    double alpha,
    double beta,
    const int* d_center_z,
    const double* d_center_rs,
    const double* d_center_hx,
    const int* d_center_kmx,
    const int* d_center_kplx,
    const double* d_center_rx,
    const int* d_lmax_ie_ia,
    int max_lmax,
    bool fast_div,
    const double2* d_v_main,
    const double2* d_bx,
    const double2* d_vxso,
    double2* d_sbf,
    double2* d_dsbf,
    double2* d_shf,
    double2* d_dshf,
    double2* d_out_p,
    double2* d_out_a) {
    const int l_stride = max_lmax + 1;
    const size_t total_pairs = static_cast<size_t>(b_ne) * b_nc;
    if (total_pairs == 0) return 0;

    const int bh_blocks = static_cast<int>((total_pairs + 127) / 128);
    kernel_bessel_hankel<<<bh_blocks, 128, 0, stream>>>(
        b_ne, b_nc, l_stride, d_ek_complex, d_center_rs, d_lmax_ie_ia,
        d_sbf, d_dsbf, d_shf, d_dshf);
    if (!check_cuda(cudaGetLastError(), "kernel_bessel_hankel")) return -1;

    const int n_ch = (REL_MODE == 2) ? (2 * l_stride) : l_stride;
    if (n_ch <= 16) {
        const int warps_per_ia = 1;
        const size_t total_sub_warps = total_pairs;
        const size_t total_warps = (total_sub_warps + 1) / 2;
        const int grid_blocks = static_cast<int>((total_warps + kContWarpsPerBlock - 1) / kContWarpsPerBlock);
        if (fast_div) {
            kernel_continuum<REL_MODE, 2, true><<<grid_blocks, kContThreads, 0, stream>>>(
                b_ne, d_e_ryd, b_nc, rx_stride, alpha, beta,
                d_center_z, d_center_rs, d_center_hx, d_center_kmx, d_center_kplx, d_center_rx,
                d_lmax_ie_ia, max_lmax, warps_per_ia,
                d_v_main, d_bx, d_vxso, d_sbf, d_dsbf, d_shf, d_dshf, d_out_p, d_out_a);
        } else {
            kernel_continuum<REL_MODE, 2, false><<<grid_blocks, kContThreads, 0, stream>>>(
                b_ne, d_e_ryd, b_nc, rx_stride, alpha, beta,
                d_center_z, d_center_rs, d_center_hx, d_center_kmx, d_center_kplx, d_center_rx,
                d_lmax_ie_ia, max_lmax, warps_per_ia,
                d_v_main, d_bx, d_vxso, d_sbf, d_dsbf, d_shf, d_dshf, d_out_p, d_out_a);
        }
    } else {
        const int warps_per_ia = (n_ch + 31) / 32;
        const size_t total_warps = total_pairs * static_cast<size_t>(warps_per_ia);
        const int grid_blocks = static_cast<int>((total_warps + kContWarpsPerBlock - 1) / kContWarpsPerBlock);
        if (fast_div) {
            kernel_continuum<REL_MODE, 1, true><<<grid_blocks, kContThreads, 0, stream>>>(
                b_ne, d_e_ryd, b_nc, rx_stride, alpha, beta,
                d_center_z, d_center_rs, d_center_hx, d_center_kmx, d_center_kplx, d_center_rx,
                d_lmax_ie_ia, max_lmax, warps_per_ia,
                d_v_main, d_bx, d_vxso, d_sbf, d_dsbf, d_shf, d_dshf, d_out_p, d_out_a);
        } else {
            kernel_continuum<REL_MODE, 1, false><<<grid_blocks, kContThreads, 0, stream>>>(
                b_ne, d_e_ryd, b_nc, rx_stride, alpha, beta,
                d_center_z, d_center_rs, d_center_hx, d_center_kmx, d_center_kplx, d_center_rx,
                d_lmax_ie_ia, max_lmax, warps_per_ia,
                d_v_main, d_bx, d_vxso, d_sbf, d_dsbf, d_shf, d_dshf, d_out_p, d_out_a);
        }
    }
    if (!check_cuda(cudaGetLastError(), "kernel_continuum")) return -1;
    return 0;
}

template <int REL_MODE>
struct ContPairSmemFp32 {
    float2 g0[kContStepTile];
    float2 vso_sc[kContStepTile];
    float  sc[kContStepTile];
    double2 st_fac[7];
    double  st_rx[7];
    double  st_wps[7];
    double  st_wdps[7];
};

template <>
struct ContPairSmemFp32<0> {
    float2 g0[kContStepTile];
    float  sc[kContStepTile];
    double2 st_fac[7];
    double  st_rx[7];
    double  st_wps[7];
    double  st_wdps[7];
};

template <>
struct ContPairSmemFp32<1> {
    float2 g0[kContStepTile];
    float  sc[kContStepTile];
    double2 st_fac[7];
    double  st_rx[7];
    double  st_wps[7];
    double  st_wdps[7];
};

/* Pure-FP32 Summed First-Difference Numerov bypassing 1:64 FP64 Ampere bottleneck */
template <int REL_MODE, int PAIRS_PER_WARP>
__global__ void kernel_continuum_fp32(
    int n_energies,
    const double* __restrict__ e_ryd,
    int n_centers,
    int rx_stride,
    double alpha,
    double beta,
    const int* __restrict__ center_z,
    const double* __restrict__ center_rs,
    const double* __restrict__ center_hx,
    const int* __restrict__ center_kmx,
    const int* __restrict__ center_kplx,
    const double* __restrict__ center_rx,
    const int* __restrict__ lmax_ie_ia,
    int max_lmax,
    int warps_per_ia,
    const float2* __restrict__ v_main_f,
    const float2* __restrict__ bx_f,
    const float2* __restrict__ vxso_f,
    const double2* __restrict__ sbf_arr,
    const double2* __restrict__ dsbf_arr,
    const double2* __restrict__ shf_arr,
    const double2* __restrict__ dshf_arr,
    double2* __restrict__ out_tmat_p,
    double2* __restrict__ out_tmat_a) {
    __shared__ ContPairSmemFp32<REL_MODE> smem[kContWarpsPerBlock * PAIRS_PER_WARP];

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int sub_w = (PAIRS_PER_WARP == 2) ? (lane >> 4) : 0;
    const int sub_lane = (PAIRS_PER_WARP == 2) ? (lane & 15) : lane;
    const unsigned sub_mask = (PAIRS_PER_WARP == 2)
        ? (sub_w == 0 ? 0x0000ffffu : 0xffff0000u)
        : 0xffffffffu;
    const int smem_idx = warp_id * PAIRS_PER_WARP + sub_w;

    const size_t global_sub_warp =
        (static_cast<size_t>(blockIdx.x) * kContWarpsPerBlock + warp_id) * PAIRS_PER_WARP + sub_w;
    const size_t total_sub_warps =
        static_cast<size_t>(n_energies) * static_cast<size_t>(n_centers) * static_cast<size_t>(warps_per_ia);
    if (global_sub_warp >= total_sub_warps) return;

    ContPairSmemFp32<REL_MODE>& ws = smem[smem_idx];

    const size_t pair_idx = global_sub_warp / static_cast<size_t>(warps_per_ia);
    const int ch_tile = static_cast<int>(global_sub_warp % static_cast<size_t>(warps_per_ia));
    const int ie = static_cast<int>(pair_idx / static_cast<size_t>(n_centers));
    const int ia = static_cast<int>(pair_idx - static_cast<size_t>(ie) * n_centers);

    const int l_stride = max_lmax + 1;
    const int n_ch = (REL_MODE == 2) ? (2 * l_stride) : l_stride;
    const int tile_width = (PAIRS_PER_WARP == 2) ? 16 : 32;
    const int ch = ch_tile * tile_width + sub_lane;
    const int l = (REL_MODE == 2) ? (ch >> 1) : ch;
    const int chan = (REL_MODE == 2) ? (ch & 1) : 0;

    const int lmax_this = __ldg(&lmax_ie_ia[pair_idx]);
    const int kplx = __ldg(&center_kplx[ia]);
    const int kmx = __ldg(&center_kmx[ia]);
    const int st_start = kplx - 3;
    const int i_stop = kplx + 3;

    const size_t rx_base = static_cast<size_t>(ia) * rx_stride;
    const size_t pot_base = pair_idx * rx_stride;
    const float en_f = static_cast<float>(__ldg(&e_ryd[ie]));
    const float alpha_f = static_cast<float>(alpha);
    const float beta_f = static_cast<float>(beta);
    const double rs = __ldg(&center_rs[ia]);
    const float hx_f = static_cast<float>(__ldg(&center_hx[ia]));
    const float hsq12_f = hx_f * hx_f * (1.0f / 12.0f);

    if (sub_lane < 7) {
        ws.st_rx[sub_lane] = __ldg(&center_rx[rx_base + st_start + sub_lane]);
    }
    __syncwarp(sub_mask);
    if (sub_lane < 7) {
        const double rj = ws.st_rx[sub_lane];
        double term = 1.0, denom = 1.0, dterm = 0.0;
        #pragma unroll 1
        for (int i = 0; i < 7; ++i) {
            if (i == sub_lane) continue;
            const double ri = ws.st_rx[i];
            denom *= (rj - ri);
            term *= (rs - ri);
            double dterm1 = 1.0;
            #pragma unroll 1
            for (int k = 0; k < 7; ++k) {
                if (k == sub_lane || k == i) continue;
                dterm1 *= (rs - ws.st_rx[k]);
            }
            dterm += dterm1;
        }
        ws.st_wps[sub_lane] = term / denom;
        ws.st_wdps[sub_lane] = dterm / denom;

        const double gfac = sqrt(rj / (alpha * rj + beta)) / rj;
        if constexpr (REL_MODE == 0) {
            ws.st_fac[sub_lane] = make_double2(gfac, 0.0);
        } else {
            const float2 bi_f = bx_f[pot_base + st_start + sub_lane];
            const double2 bi = make_double2(static_cast<double>(bi_f.x), static_cast<double>(bi_f.y));
            const double2 sb = csqrt_d(bi);
            ws.st_fac[sub_lane] = cdiv(make_double2(gfac, 0.0), sb);
        }
    }
    __syncwarp(sub_mask);

    const bool valid_slot = (ch < n_ch);
    const bool zero_slot = valid_slot && (l > lmax_this || (REL_MODE == 2 && chan == 1 && l == 0));
    const bool active = valid_slot && !zero_slot && (st_start >= 0) && (i_stop < kmx);

    const float a_ll_f = static_cast<float>(l) * static_cast<float>(l + 1);
    const float fscz_f = static_cast<float>(kFsc) * static_cast<float>(__ldg(&center_z[ia]));
    const float fscz2_f = fscz_f * fscz_f;
    float c_so_f = 0.0f;
    float expr_f = 0.0f;
    if constexpr (REL_MODE == 0) {
        expr_f = static_cast<float>(l + 1);
    } else if constexpr (REL_MODE == 1) {
        expr_f = 0.5f + sqrtf(static_cast<float>(l) * static_cast<float>(l + 1) + 1.0f - fscz2_f);
    } else {
        if (chan == 0) {
            c_so_f = static_cast<float>(l);
            expr_f = 0.5f + sqrtf(static_cast<float>(l + 1) * static_cast<float>(l + 1) - fscz2_f);
        } else {
            c_so_f = -static_cast<float>(l + 1);
            expr_f = 0.5f + sqrtf(static_cast<float>(l) * static_cast<float>(l) - fscz2_f);
        }
    }

    double2 ps = make_double2(0.0, 0.0);
    double2 dps = make_double2(0.0, 0.0);
    {
        float2 p_curr = make_float2(1.0f, 0.0f);
        float2 y_curr = make_float2(0.0f, 0.0f);
        float2 delta = make_float2(0.0f, 0.0f);
        float2 g_curr = make_float2(0.0f, 0.0f);
        float2 g0_chan = make_float2(0.0f, 0.0f);
        float dp10 = 0.0f;
        float2 p1_init = make_float2(1.0f, 0.0f);
        if (active) {
            const float r0 = static_cast<float>(__ldg(&center_rx[rx_base]));
            const float r1 = static_cast<float>(__ldg(&center_rx[rx_base + 1]));
            const float ratio_ab = sqrtf((alpha_f + beta_f / r1) / (alpha_f + beta_f / r0));
            dp10 = fmaf(expm1f(expr_f * logf(r1 / r0)), ratio_ab, ratio_ab - 1.0f);
            p1_init = make_float2(1.0f + dp10, 0.0f);
        }

        #pragma unroll 1
        for (int i_base = 0; i_base <= i_stop; i_base += kContStepTile) {
            const int chunk_len = min(kContStepTile, i_stop + 1 - i_base);
            for (int off = sub_lane; off < chunk_len; off += tile_width) {
                const int g_idx = i_base + off;
                const float rxi = static_cast<float>(__ldg(&center_rx[rx_base + g_idx]));
                const float ar_b = fmaf(alpha_f, rxi, beta_f);
                const float inv_arb2 = 1.0f / (ar_b * ar_b);
                const float sc = hsq12_f * inv_arb2;
                const float2 vi = v_main_f[pot_base + g_idx];
                const float r2 = rxi * rxi;
                const float re_inner = fmaf(r2, en_f - vi.x, -beta_f * fmaf(alpha_f, rxi, 0.25f * beta_f) * inv_arb2);
                const float im_inner = -r2 * vi.y;
                ws.g0[off] = make_float2(re_inner * sc, im_inner * sc);
                ws.sc[off] = sc;
                if constexpr (REL_MODE == 2) {
                    const float2 vso = vxso_f[pot_base + g_idx];
                    ws.vso_sc[off] = make_float2(r2 * vso.x * sc, r2 * vso.y * sc);
                }
            }
            __syncwarp(sub_mask);

            if (active) {
                #pragma unroll 1
                for (int k = 0; k < chunk_len; ++k) {
                    const int i_cur = i_base + k;
                    float2 g_next = ws.g0[k];
                    g_next.x = fmaf(-a_ll_f, ws.sc[k], g_next.x);
                    if constexpr (REL_MODE == 2) {
                        g_next = csub_f(g_next, cscale_f(ws.vso_sc[k], c_so_f));
                    }

                    if (i_cur == 0) {
                        g0_chan = g_next;
                        if (0 >= st_start) {
                            const int j_st = -st_start;
                            const double2 p_phys = ws.st_fac[j_st];
                            ps = cadd(ps, cscale(p_phys, ws.st_wps[j_st]));
                            dps = cadd(dps, cscale(p_phys, ws.st_wdps[j_st]));
                        }
                    } else if (i_cur == 1) {
                        p_curr = p1_init;
                        g_curr = g_next;
                        const float2 g1_p1 = cmul_f(g_next, p_curr);
                        y_curr = cadd_f(p_curr, g1_p1);
                        delta = cadd_f(make_float2(dp10, 0.0f), csub_f(g1_p1, g0_chan));
                        if (1 >= st_start) {
                            const int j_st = 1 - st_start;
                            const double2 pc_d = make_double2(static_cast<double>(p_curr.x), static_cast<double>(p_curr.y));
                            const double2 p_phys = cmul(pc_d, ws.st_fac[j_st]);
                            ps = cadd(ps, cscale(p_phys, ws.st_wps[j_st]));
                            dps = cadd(dps, cscale(p_phys, ws.st_wdps[j_st]));
                        }
                    } else {
                        delta = csub_f(delta, cscale_f(cmul_f(g_curr, p_curr), 12.0f));
                        y_curr = cadd_f(y_curr, delta);
                        p_curr = cdiv_f(y_curr, make_float2(1.0f + g_next.x, g_next.y));
                        g_curr = g_next;

                        const float maxy = fmaxf(fabsf(y_curr.x), fabsf(y_curr.y));
                        if (maxy > 0x1.0p+64f) {
                            constexpr float kDownF = 0x1.0p-64f;
                            constexpr double kDownD = 0x1.0p-64;
                            y_curr = cscale_f(y_curr, kDownF);
                            delta = cscale_f(delta, kDownF);
                            p_curr = cscale_f(p_curr, kDownF);
                            ps = cscale(ps, kDownD);
                            dps = cscale(dps, kDownD);
                        } else if (maxy > 0.0f && maxy < 0x1.0p-64f) {
                            constexpr float kUpF = 0x1.0p+64f;
                            constexpr double kUpD = 0x1.0p+64;
                            y_curr = cscale_f(y_curr, kUpF);
                            delta = cscale_f(delta, kUpF);
                            p_curr = cscale_f(p_curr, kUpF);
                            ps = cscale(ps, kUpD);
                            dps = cscale(dps, kUpD);
                        }

                        if (i_cur >= st_start) {
                            const int j_st = i_cur - st_start;
                            const double2 pc_d = make_double2(static_cast<double>(p_curr.x), static_cast<double>(p_curr.y));
                            const double2 p_phys = cmul(pc_d, ws.st_fac[j_st]);
                            ps = cadd(ps, cscale(p_phys, ws.st_wps[j_st]));
                            dps = cadd(dps, cscale(p_phys, ws.st_wdps[j_st]));
                        }
                    }
                }
            }
            __syncwarp(sub_mask);
        }
    }

    if (!valid_slot) return;
    const size_t out_idx = pair_idx * l_stride + l;
    double2* dst = (REL_MODE == 2 && chan == 1) ? out_tmat_a : out_tmat_p;
    if (zero_slot || !active) {
        dst[out_idx] = make_double2(0.0, 0.0);
        return;
    }

    const double2 x_log = cdiv(dps, ps);
    const double2 jl = load_double2_ldg(&sbf_arr[out_idx]);
    const double2 djl = load_double2_ldg(&dsbf_arr[out_idx]);
    const double2 shf = load_double2_ldg(&shf_arr[out_idx]);
    const double2 dshf = load_double2_ldg(&dshf_arr[out_idx]);

    const double2 ramff = csub(cmul(jl, x_log), djl);
    const double2 denom = csub(cmul(shf, x_log), dshf);
    dst[out_idx] = cdiv(ramff, denom);
}

template <int REL_MODE>
int launch_continuum_batch_fp32(
    cudaStream_t stream,
    int b_ne,
    const double* d_e_ryd,
    const double2* d_ek_complex,
    int b_nc,
    int rx_stride,
    double alpha,
    double beta,
    const int* d_center_z,
    const double* d_center_rs,
    const double* d_center_hx,
    const int* d_center_kmx,
    const int* d_center_kplx,
    const double* d_center_rx,
    const int* d_lmax_ie_ia,
    int max_lmax,
    const float2* d_v_main_f,
    const float2* d_bx_f,
    const float2* d_vxso_f,
    double2* d_sbf,
    double2* d_dsbf,
    double2* d_shf,
    double2* d_dshf,
    double2* d_out_p,
    double2* d_out_a) {
    const int l_stride = max_lmax + 1;
    const size_t total_pairs = static_cast<size_t>(b_ne) * b_nc;
    if (total_pairs == 0) return 0;

    const int bh_blocks = static_cast<int>((total_pairs + 127) / 128);
    kernel_bessel_hankel<<<bh_blocks, 128, 0, stream>>>(
        b_ne, b_nc, l_stride, d_ek_complex, d_center_rs, d_lmax_ie_ia,
        d_sbf, d_dsbf, d_shf, d_dshf);
    if (!check_cuda(cudaGetLastError(), "kernel_bessel_hankel")) return -1;

    const int n_ch = (REL_MODE == 2) ? (2 * l_stride) : l_stride;
    if (n_ch <= 16) {
        const int warps_per_ia = 1;
        const size_t total_sub_warps = total_pairs;
        const size_t total_warps = (total_sub_warps + 1) / 2;
        const int grid_blocks = static_cast<int>((total_warps + kContWarpsPerBlock - 1) / kContWarpsPerBlock);
        kernel_continuum_fp32<REL_MODE, 2><<<grid_blocks, kContThreads, 0, stream>>>(
            b_ne, d_e_ryd, b_nc, rx_stride, alpha, beta,
            d_center_z, d_center_rs, d_center_hx, d_center_kmx, d_center_kplx, d_center_rx,
            d_lmax_ie_ia, max_lmax, warps_per_ia,
            d_v_main_f, d_bx_f, d_vxso_f, d_sbf, d_dsbf, d_shf, d_dshf, d_out_p, d_out_a);
    } else {
        const int warps_per_ia = (n_ch + 31) / 32;
        const size_t total_warps = total_pairs * static_cast<size_t>(warps_per_ia);
        const int grid_blocks = static_cast<int>((total_warps + kContWarpsPerBlock - 1) / kContWarpsPerBlock);
        kernel_continuum_fp32<REL_MODE, 1><<<grid_blocks, kContThreads, 0, stream>>>(
            b_ne, d_e_ryd, b_nc, rx_stride, alpha, beta,
            d_center_z, d_center_rs, d_center_hx, d_center_kmx, d_center_kplx, d_center_rx,
            d_lmax_ie_ia, max_lmax, warps_per_ia,
            d_v_main_f, d_bx_f, d_vxso_f, d_sbf, d_dsbf, d_shf, d_dshf, d_out_p, d_out_a);
    }
    if (!check_cuda(cudaGetLastError(), "kernel_continuum_fp32")) return -1;
    return 0;
}

/* ===================== HUNT #10: GPU 2-PASS CSR + MOLPOT HELPERS ===================== */

template <typename NodeT>
__device__ __forceinline__ double dev_aabb_min_dist_sq(double cx0, double cy0, double cz0, const NodeT& n) {
    const double qx = (cx0 < n.minx) ? (n.minx - cx0) : ((cx0 > n.maxx) ? (cx0 - n.maxx) : 0.0);
    const double qy = (cy0 < n.miny) ? (n.miny - cy0) : ((cy0 > n.maxy) ? (cy0 - n.maxy) : 0.0);
    const double qz = (cz0 < n.minz) ? (n.minz - cz0) : ((cz0 > n.maxz) ? (cz0 - n.maxz) : 0.0);
    return qx * qx + qy * qy + qz * qz;
}

template <typename NodeT>
__device__ __forceinline__ double dev_aabb_max_dist_sq(double cx0, double cy0, double cz0, const NodeT& n) {
    const double mx = fmax(cx0 - n.minx, n.maxx - cx0);
    const double my = fmax(cy0 - n.miny, n.maxy - cy0);
    const double mz = fmax(cz0 - n.minz, n.maxz - cz0);
    return mx * mx + my * my + mz * mz;
}

template <typename NodeT>
__device__ __forceinline__ bool dev_eval_multipole_zone2(
    const NodeT& n, double px0, double py0, double pz0, double& tail_acc) {
    if (!n.has_nonzero_crv) return true;
    const double Rx = px0 - n.cx;
    const double Ry = py0 - n.cy;
    const double Rz = pz0 - n.cz;
    const double R2 = Rx * Rx + Ry * Ry + Rz * Rz;
    const double R = sqrt(R2);
    if (n.rho >= 0.35 * R) return false;
    const double ratio = n.rho / R;
    const double err_bound = n.q_abs * (ratio * ratio * ratio) / (R * (1.0 - ratio));
    if (err_bound > 1.0e-8) return false;
    const double invR = 1.0 / R;
    const double invR2 = invR * invR;
    const double invR3 = invR2 * invR;
    const double invR5 = invR3 * invR2;
    const double rMr = Rx * (n.mxx * Rx + 2.0 * n.mxy * Ry + 2.0 * n.mxz * Rz)
                     + Ry * (n.myy * Ry + 2.0 * n.myz * Rz)
                     + Rz * (n.mzz * Rz);
    const double rP = Rx * n.px + Ry * n.py + Rz * n.pz;
    tail_acc += n.q_sum * invR + rP * invR3 + 0.5 * (3.0 * rMr - n.tr_m * R2) * invR5;
    return true;
}

constexpr int kCsrWarpsPerBlock = 4;
constexpr int kCsrThreadsPerBlock = kCsrWarpsPerBlock * 32;

template <bool kCountOnly>
__device__ __forceinline__ void dev_csr_traverse_env(
    int lane,
    int rep_a,
    double cx0,
    double cy0,
    double cz0,
    double r_lim,
    double r_max_a,
    double max_z1_cut,
    double min_rad437,
    double cl_minx, double cl_maxx,
    double cl_miny, double cl_maxy,
    double cl_minz, double cl_maxz,
    double origin_x, double origin_y, double origin_z,
    float pad_f,
    const double* __restrict__ sp_r_z1_cut,
    const double* __restrict__ sp_rad437,
    const double* __restrict__ sp_rad439,
    const double* __restrict__ sp_crv,
    const double* __restrict__ gx,
    const double* __restrict__ gy,
    const double* __restrict__ gz,
    const float* __restrict__ fx,
    const float* __restrict__ fy,
    const float* __restrict__ fz,
    const int* __restrict__ gsp,
    const int* __restrict__ gorig,
    const double* __restrict__ gcrv,
    const PhagenGridCell* __restrict__ cells,
    int n_macro,
    const PhagenGridMacroCell* __restrict__ macro_cells,
    const int* __restrict__ macro_child_ids,
    int& z1_cnt_or_cur,
    int& z3_cnt_or_cur,
    double& tail_acc,
    int* __restrict__ out_nbr_sp,
    double* __restrict__ out_nbr_dist,
    int* __restrict__ out_nbr_mult) {

    const double r2 = r_lim * r_lim;
    const double max_z1_lim = max_z1_cut + r_max_a;
    const double min_z2_hi = min_rad437 - r_max_a;
    const bool can_skip_z2 = (max_z1_lim < min_z2_hi);
    const double z1_lim_pad = max_z1_lim + 1.0e-9;
    const double z1_lim2 = z1_lim_pad * z1_lim_pad;
    const double z2_hi_pad = fmax(0.0, min_z2_hi - 1.0e-9);
    const double z2_hi2 = fmin(r2, z2_hi_pad * z2_hi_pad);

    struct ClBox { double minx, maxx, miny, maxy, minz, maxz; };
    const ClBox clbox{cl_minx, cl_maxx, cl_miny, cl_maxy, cl_minz, cl_maxz};
    const double d2_max_cl = dev_aabb_max_dist_sq(cx0, cy0, cz0, clbox);
    const bool zone3_empty = (min_z2_hi > 0.0) && (d2_max_cl < z2_hi_pad * z2_hi_pad);

    const float ex_f = __double2float_rn(cx0 - origin_x);
    const float ey_f = __double2float_rn(cy0 - origin_y);
    const float ez_f = __double2float_rn(cz0 - origin_z);
    const float r_lim_pad_f = __double2float_ru(r_lim) + pad_f;
    const float r_lim_pad_f2 = r_lim_pad_f * r_lim_pad_f;
    const unsigned lo_mask = (1u << lane) - 1u;

    for (int m = 0; m < n_macro; ++m) {
        const PhagenGridMacroCell mc = macro_cells[m];
        const double d2_min = dev_aabb_min_dist_sq(cx0, cy0, cz0, mc);
        if (d2_min > r2) continue;
        if (can_skip_z2 && d2_min > z1_lim2) {
            const double d2_max = dev_aabb_max_dist_sq(cx0, cy0, cz0, mc);
            const bool inside_z2 = zone3_empty ? (d2_max <= r2) : (d2_max < z2_hi2);
            if (inside_z2) {
                if (!mc.has_nonzero_crv) continue;
                if constexpr (!kCountOnly) {
                    continue;
                } else {
                    double t_mp = 0.0;
                    if (dev_eval_multipole_zone2(mc, cx0, cy0, cz0, t_mp)) {
                        if (lane == 0) tail_acc += t_mp;
                        continue;
                    }
                }
            }
        }

        const int ch_beg = mc.child_off;
        const int ch_end = ch_beg + mc.child_cnt;
        for (int ci = ch_beg; ci < ch_end; ++ci) {
            const int cid = macro_child_ids[ci];
            const PhagenGridCell c = cells[cid];
            const double cd2_min = dev_aabb_min_dist_sq(cx0, cy0, cz0, c);
            if (cd2_min > r2) continue;
            if (can_skip_z2 && cd2_min > z1_lim2) {
                const double cd2_max = dev_aabb_max_dist_sq(cx0, cy0, cz0, c);
                const bool c_inside_z2 = zone3_empty ? (cd2_max <= r2) : (cd2_max < z2_hi2);
                if (c_inside_z2) {
                    if (!c.has_nonzero_crv) continue;
                    if constexpr (!kCountOnly) {
                        continue;
                    } else {
                        double t_mp = 0.0;
                        if (dev_eval_multipole_zone2(c, cx0, cy0, cz0, t_mp)) {
                            if (lane == 0) tail_acc += t_mp;
                        } else {
                            for (int idx = c.start + lane; idx < c.end; idx += 32) {
                                const double q = __ldg(&gcrv[idx]);
                                if (q != 0.0 && __ldg(&gorig[idx]) != rep_a) {
                                    const double rx = __ldg(&gx[idx]) - cx0;
                                    const double ry = __ldg(&gy[idx]) - cy0;
                                    const double rz = __ldg(&gz[idx]) - cz0;
                                    tail_acc += q / sqrt(rx * rx + ry * ry + rz * rz);
                                }
                            }
                        }
                        continue;
                    }
                }
            }

            // Boundary fine cell: warp-uniform loop with FP32 shifted pre-filter + exact FP64 check
            for (int base = c.start; base < c.end; base += 32) {
                const int idx = base + lane;
                bool is_z1 = false;
                bool is_z3 = false;
                int sp_b = 0;
                double d_out = 0.0;
                if (idx < c.end) {
                    const float dxf = __ldg(&fx[idx]) - ex_f;
                    const float dyf = __ldg(&fy[idx]) - ey_f;
                    const float dzf = __ldg(&fz[idx]) - ez_f;
                    const float d2_f = fmaf(dzf, dzf, fmaf(dyf, dyf, dxf * dxf));
                    if (d2_f <= r_lim_pad_f2) {
                        const int orig = __ldg(&gorig[idx]);
                        if (orig != rep_a) {
                            const double rx = __ldg(&gx[idx]) - cx0;
                            const double ry = __ldg(&gy[idx]) - cy0;
                            const double rz = __ldg(&gz[idx]) - cz0;
                            const double d2 = rx * rx + ry * ry + rz * rz;
                            if (d2 <= r2) {
                                sp_b = __ldg(&gsp[idx]);
                                const double z1_lim = __ldg(&sp_r_z1_cut[sp_b]) + r_max_a;
                                if (d2 <= z1_lim * z1_lim) {
                                    is_z1 = true;
                                    d_out = sqrt(d2);
                                } else {
                                    const double z2_hi = __ldg(&sp_rad437[sp_b]) - r_max_a;
                                    if (zone3_empty || d2 < z2_hi * z2_hi) {
                                        if constexpr (kCountOnly) {
                                            const double q = __ldg(&sp_crv[sp_b]);
                                            if (q != 0.0) tail_acc += q / sqrt(d2);
                                        }
                                    } else {
                                        const double z3_hi = __ldg(&sp_rad439[sp_b]) + r_max_a;
                                        if (d2 <= z3_hi * z3_hi) {
                                            is_z3 = true;
                                            d_out = sqrt(d2);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                const unsigned m1 = __ballot_sync(0xffffffffu, is_z1);
                const unsigned m3 = __ballot_sync(0xffffffffu, is_z3);
                if constexpr (kCountOnly) {
                    z1_cnt_or_cur += __popc(m1);
                    z3_cnt_or_cur += __popc(m3);
                } else {
                    if (is_z1) {
                        const int pos = z1_cnt_or_cur + __popc(m1 & lo_mask);
                        out_nbr_sp[pos] = sp_b;
                        out_nbr_dist[pos] = d_out;
                        out_nbr_mult[pos] = 1;
                    }
                    if (is_z3) {
                        const int pos = z3_cnt_or_cur + __popc(m3 & lo_mask);
                        out_nbr_sp[pos] = sp_b;
                        out_nbr_dist[pos] = d_out;
                        out_nbr_mult[pos] = 1;
                    }
                    z1_cnt_or_cur += __popc(m1);
                    z3_cnt_or_cur += __popc(m3);
                }
            }
        }
    }
}

__global__ void kernel_csr_count_tail(
    int n_envs,
    double max_z1_cut,
    double min_rad437,
    double cl_minx, double cl_maxx,
    double cl_miny, double cl_maxy,
    double cl_minz, double cl_maxz,
    double origin_x, double origin_y, double origin_z,
    float pad_f,
    const double* __restrict__ sp_r_z1_cut,
    const double* __restrict__ sp_rad437,
    const double* __restrict__ sp_rad439,
    const double* __restrict__ sp_crv,
    const double* __restrict__ gx,
    const double* __restrict__ gy,
    const double* __restrict__ gz,
    const float* __restrict__ fx,
    const float* __restrict__ fy,
    const float* __restrict__ fz,
    const int* __restrict__ gsp,
    const int* __restrict__ gorig,
    const double* __restrict__ gcrv,
    const PhagenGridCell* __restrict__ cells,
    int n_macro,
    const PhagenGridMacroCell* __restrict__ macro_cells,
    const int* __restrict__ macro_child_ids,
    const int* __restrict__ env_rep,
    const double* __restrict__ env_pos_x,
    const double* __restrict__ env_pos_y,
    const double* __restrict__ env_pos_z,
    const double* __restrict__ env_rlim,
    const double* __restrict__ env_rmax_a,
    int* __restrict__ out_z1_cnt,
    int* __restrict__ out_z3_cnt,
    double* __restrict__ out_tail_slope) {

    const int global_warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (global_warp >= n_envs) return;
    const int lane = threadIdx.x & 31;
    const int e = global_warp;

    int z1_cnt = 0;
    int z3_cnt = 0;
    double tail_acc = 0.0;
    dev_csr_traverse_env<true>(
        lane, env_rep[e], env_pos_x[e], env_pos_y[e], env_pos_z[e],
        env_rlim[e], env_rmax_a[e], max_z1_cut, min_rad437,
        cl_minx, cl_maxx, cl_miny, cl_maxy, cl_minz, cl_maxz,
        origin_x, origin_y, origin_z, pad_f,
        sp_r_z1_cut, sp_rad437, sp_rad439, sp_crv,
        gx, gy, gz, fx, fy, fz, gsp, gorig, gcrv,
        cells, n_macro, macro_cells, macro_child_ids,
        z1_cnt, z3_cnt, tail_acc,
        nullptr, nullptr, nullptr);

    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        tail_acc += __shfl_down_sync(0xffffffffu, tail_acc, off);
    }
    if (lane == 0) {
        out_z1_cnt[e] = z1_cnt;
        out_z3_cnt[e] = z3_cnt;
        out_tail_slope[e] = tail_acc;
    }
}

__global__ void kernel_csr_fill(
    int c0,
    int bc,
    double max_z1_cut,
    double min_rad437,
    double cl_minx, double cl_maxx,
    double cl_miny, double cl_maxy,
    double cl_minz, double cl_maxz,
    double origin_x, double origin_y, double origin_z,
    float pad_f,
    const double* __restrict__ sp_r_z1_cut,
    const double* __restrict__ sp_rad437,
    const double* __restrict__ sp_rad439,
    const double* __restrict__ sp_crv,
    const double* __restrict__ gx,
    const double* __restrict__ gy,
    const double* __restrict__ gz,
    const float* __restrict__ fx,
    const float* __restrict__ fy,
    const float* __restrict__ fz,
    const int* __restrict__ gsp,
    const int* __restrict__ gorig,
    const double* __restrict__ gcrv,
    const PhagenGridCell* __restrict__ cells,
    int n_macro,
    const PhagenGridMacroCell* __restrict__ macro_cells,
    const int* __restrict__ macro_child_ids,
    const int* __restrict__ env_rep,
    const double* __restrict__ env_pos_x,
    const double* __restrict__ env_pos_y,
    const double* __restrict__ env_pos_z,
    const double* __restrict__ env_rlim,
    const double* __restrict__ env_rmax_a,
    const int* __restrict__ chunk_nbr_off,
    const int* __restrict__ chunk_z1_end,
    int* __restrict__ out_nbr_sp,
    double* __restrict__ out_nbr_dist,
    int* __restrict__ out_nbr_mult) {

    const int global_warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (global_warp >= bc) return;
    const int lane = threadIdx.x & 31;
    const int lc = global_warp;
    const int e = c0 + lc;

    int z1_cur = chunk_nbr_off[lc];
    int z3_cur = chunk_z1_end[lc];
    double dummy_tail = 0.0;
    dev_csr_traverse_env<false>(
        lane, env_rep[e], env_pos_x[e], env_pos_y[e], env_pos_z[e],
        env_rlim[e], env_rmax_a[e], max_z1_cut, min_rad437,
        cl_minx, cl_maxx, cl_miny, cl_maxy, cl_minz, cl_maxz,
        origin_x, origin_y, origin_z, pad_f,
        sp_r_z1_cut, sp_rad437, sp_rad439, sp_crv,
        gx, gy, gz, fx, fy, fz, gsp, gorig, gcrv,
        cells, n_macro, macro_cells, macro_child_ids,
        z1_cur, z3_cur, dummy_tail,
        out_nbr_sp, out_nbr_dist, out_nbr_mult);
}

struct MolpotHostTables {
    bool use_fp64 = false;
    bool use_fp32 = false;
    bool use_hybrid = false;
    size_t sz_sp_all = 0;
    std::vector<SpMolpotMeta> h_meta;
    std::vector<double> h_xref, h_rv_a0, h_roq_a0;
    std::vector<float> h_rad_f, h_xref_f, h_rv_a0_f, h_roq_a0_f;
    std::vector<float> h_rv_a1_f, h_rv_a2_f, h_rv_a3_f, h_roq_a1_f, h_roq_a2_f, h_roq_a3_f;
};

inline void build_molpot_host_tables(
    int eff_prec, int n_species, int n_centers, int nnbr_total,
    const double* sp_rad, const double* sp_rv, const double* sp_ro,
    const double* sp_snlo_rv, const double* sp_snlo_roq,
    MolpotHostTables& t) {
    t.use_fp64 = (eff_prec == PHAGEN_PRECISION_DOUBLE) ||
                 (eff_prec == PHAGEN_PRECISION_MIXED && nnbr_total <= 2000 && n_centers <= 16);
    t.use_fp32 = (eff_prec == PHAGEN_PRECISION_SINGLE);
    t.use_hybrid = !t.use_fp64 && !t.use_fp32;

    t.h_meta.resize(n_species);
    double z1_tol = 1.0e-8;
    if (const char* zt = std::getenv("MSSPEC_PHAGEN_Z1_TOL")) {
        double v = std::strtod(zt, nullptr);
        if (v > 0.0) z1_tol = v;
    }
    if (!t.use_fp64) {
        const size_t n_sp_pts = static_cast<size_t>(n_species) * 441;
        if (t.use_hybrid) {
            t.h_xref.assign(n_sp_pts, 0.0);
            t.h_rv_a0.assign(n_sp_pts, 0.0);
            t.h_roq_a0.assign(n_sp_pts, 0.0);
        } else {
            t.h_rad_f.assign(n_sp_pts, 0.0f);
            t.h_xref_f.assign(n_sp_pts, 0.0f);
            t.h_rv_a0_f.assign(n_sp_pts, 0.0f);
            t.h_roq_a0_f.assign(n_sp_pts, 0.0f);
        }
        t.h_rv_a1_f.assign(n_sp_pts, 0.0f);
        t.h_rv_a2_f.assign(n_sp_pts, 0.0f);
        t.h_rv_a3_f.assign(n_sp_pts, 0.0f);
        t.h_roq_a1_f.assign(n_sp_pts, 0.0f);
        t.h_roq_a2_f.assign(n_sp_pts, 0.0f);
        t.h_roq_a3_f.assign(n_sp_pts, 0.0f);
    }
    for (int s = 0; s < n_species; ++s) {
        const double* r = sp_rad + static_cast<size_t>(s) * 441;
        const double* rv = sp_rv + static_cast<size_t>(s) * 441;
        const double* ro = sp_ro + static_cast<size_t>(s) * 441;
        const double* sn_rv = sp_snlo_rv + static_cast<size_t>(s) * 441;
        const double* sn_roq = sp_snlo_roq + static_cast<size_t>(s) * 441;
        SpMolpotMeta m{};
        m.r1 = r[1];
        m.inv_r1 = (m.r1 > 0.0) ? (1.0 / m.r1) : 0.0;
        m.inv_40r1 = (m.r1 > 0.0) ? (1.0 / (40.0 * m.r1)) : 0.0;
        m.r439 = r[439];
        m.c_rv = rv[440];
        int j_last = 1;
        for (int j = 1; j < 441; ++j) {
            if (std::abs(ro[j]) > z1_tol || std::abs(rv[j] - m.c_rv) > std::max(1.0e-12, z1_tol)) {
                j_last = j;
            }
        }
        m.r_z1_cut = r[std::min(439, j_last + 5)];
        m.snlo_rv_439 = sn_rv[439];
        m.snlo_rv_440 = sn_rv[440];
        m.snlo_roq_440 = sn_roq[440];
        m.r1_f = static_cast<float>(m.r1);
        m.inv_r1_f = (m.r1_f > 0.0f) ? (1.0f / m.r1_f) : 0.0f;
        m.inv_40r1_f = (m.r1_f > 0.0f) ? (1.0f / (40.0f * m.r1_f)) : 0.0f;
        m.r439_f = static_cast<float>(m.r439);
        m.c_rv_f = static_cast<float>(m.c_rv);
        m.r_z1_cut_f = static_cast<float>(m.r_z1_cut);
        m.snlo_rv_439_f = static_cast<float>(sn_rv[439]);
        m.snlo_roq_439_f = static_cast<float>(sn_roq[439]);
        m.snlo_rv_440_f = static_cast<float>(sn_rv[440]);
        m.snlo_roq_440_f = static_cast<float>(sn_roq[440]);
        t.h_meta[s] = m;
        if (!t.use_fp64) {
            const size_t s_off = static_cast<size_t>(s) * 441;
            double rv_adj[441];
            for (int j = 0; j < 441; ++j) {
                rv_adj[j] = sn_rv[j] - m.c_rv * r[j];
                if (t.use_fp32) t.h_rad_f[s_off + j] = static_cast<float>(r[j]);
            }
            for (int idx = 1; idx <= 438; ++idx) {
                int s0, s1, s2, s3;
                double h, xref;
                if (idx >= 40 && (idx % 40) == 0) {
                    s0 = idx - 2; s1 = idx; s2 = idx + 1; s3 = idx + 2;
                    h = r[idx + 1] - r[idx]; xref = r[idx];
                } else if ((idx % 40) == 39 && idx < 439) {
                    s0 = idx - 3; s1 = idx - 1; s2 = idx + 1; s3 = idx + 2;
                    h = r[idx + 2] - r[idx + 1]; xref = r[idx - 1];
                } else {
                    s0 = idx - 1; s1 = idx; s2 = idx + 1; s3 = idx + 2;
                    h = r[idx + 1] - r[idx]; xref = r[idx];
                }
                if (t.use_hybrid) t.h_xref[s_off + idx] = xref;
                else t.h_xref_f[s_off + idx] = static_cast<float>(xref);
                const double ih = 1.0 / h, ih2 = ih * ih, ih3 = ih2 * ih;
                auto fill_c = [&](const double* z, double* a0_d, float* a0_f,
                                  float* a1f, float* a2f, float* a3f) {
                    const double y0 = z[s0], y1 = z[s1], y2 = z[s2], y3 = z[s3];
                    const double k0 = -y0 / 6.0 + 0.5 * y1 - 0.5 * y2 + y3 / 6.0;
                    const double k2 =  0.5 * y0 - y1 + 0.5 * y2;
                    const double k1 = -y0 / 3.0 - 0.5 * y1 + y2 - y3 / 6.0;
                    if (a0_d) a0_d[s_off + idx] = y1;
                    if (a0_f) a0_f[s_off + idx] = static_cast<float>(y1);
                    a1f[s_off + idx] = static_cast<float>(k1 * ih);
                    a2f[s_off + idx] = static_cast<float>(k2 * ih2);
                    a3f[s_off + idx] = static_cast<float>(k0 * ih3);
                };
                fill_c(rv_adj, t.use_hybrid ? t.h_rv_a0.data() : nullptr, t.use_fp32 ? t.h_rv_a0_f.data() : nullptr,
                       t.h_rv_a1_f.data(), t.h_rv_a2_f.data(), t.h_rv_a3_f.data());
                fill_c(sn_roq, t.use_hybrid ? t.h_roq_a0.data() : nullptr, t.use_fp32 ? t.h_roq_a0_f.data() : nullptr,
                       t.h_roq_a1_f.data(), t.h_roq_a2_f.data(), t.h_roq_a3_f.data());
            }
        }
    }

    const size_t sz_sp_d = align256(static_cast<size_t>(n_species) * 441 * sizeof(double));
    const size_t sz_sp_f = align256(static_cast<size_t>(n_species) * 441 * sizeof(float));
    const size_t sz_meta = align256(static_cast<size_t>(n_species) * sizeof(SpMolpotMeta));
    t.sz_sp_all = sz_meta + (
        t.use_fp64 ? (5 * sz_sp_d)
                   : (t.use_hybrid ? (6 * sz_sp_d + 6 * sz_sp_f) : (2 * sz_sp_d + 10 * sz_sp_f)));
}

struct MolpotDevicePtrs {
    SpMolpotMeta* d_meta = nullptr;
    double *d_sp_rad = nullptr, *d_sp_rv = nullptr, *d_sp_ro = nullptr;
    double *d_sp_snlo_rv = nullptr, *d_sp_snlo_roq = nullptr;
    double *d_sp_xref = nullptr, *d_sp_rv_a0 = nullptr, *d_sp_roq_a0 = nullptr;
    float *d_sp_rad_f = nullptr, *d_sp_xref_f = nullptr, *d_sp_rv_a0_f = nullptr, *d_sp_roq_a0_f = nullptr;
    float *d_sp_rv_a1_f = nullptr, *d_sp_rv_a2_f = nullptr, *d_sp_rv_a3_f = nullptr;
    float *d_sp_roq_a1_f = nullptr, *d_sp_roq_a2_f = nullptr, *d_sp_roq_a3_f = nullptr;
};

inline bool place_and_upload_molpot_tables(
    char* d_arena, size_t& cur, int n_species,
    const double* sp_rad, const double* sp_rv, const double* sp_ro,
    const double* sp_snlo_rv, const double* sp_snlo_roq,
    const MolpotHostTables& t, cudaStream_t stream, MolpotDevicePtrs& p) {
    const size_t raw_sp_bytes_d = static_cast<size_t>(n_species) * 441 * sizeof(double);
    const size_t raw_sp_bytes_f = static_cast<size_t>(n_species) * 441 * sizeof(float);
    place_ptr(d_arena, cur, p.d_meta, static_cast<size_t>(n_species) * sizeof(SpMolpotMeta));
    if (t.use_fp64) {
        place_ptr(d_arena, cur, p.d_sp_rad, raw_sp_bytes_d);
        place_ptr(d_arena, cur, p.d_sp_rv, raw_sp_bytes_d);
        place_ptr(d_arena, cur, p.d_sp_ro, raw_sp_bytes_d);
        place_ptr(d_arena, cur, p.d_sp_snlo_rv, raw_sp_bytes_d);
        place_ptr(d_arena, cur, p.d_sp_snlo_roq, raw_sp_bytes_d);
    } else if (t.use_hybrid) {
        place_ptr(d_arena, cur, p.d_sp_rad, raw_sp_bytes_d);
        place_ptr(d_arena, cur, p.d_sp_rv, raw_sp_bytes_d);
        place_ptr(d_arena, cur, p.d_sp_ro, raw_sp_bytes_d);
        place_ptr(d_arena, cur, p.d_sp_xref, raw_sp_bytes_d);
        place_ptr(d_arena, cur, p.d_sp_rv_a0, raw_sp_bytes_d);
        place_ptr(d_arena, cur, p.d_sp_roq_a0, raw_sp_bytes_d);
        place_ptr(d_arena, cur, p.d_sp_rv_a1_f, raw_sp_bytes_f);
        place_ptr(d_arena, cur, p.d_sp_rv_a2_f, raw_sp_bytes_f);
        place_ptr(d_arena, cur, p.d_sp_rv_a3_f, raw_sp_bytes_f);
        place_ptr(d_arena, cur, p.d_sp_roq_a1_f, raw_sp_bytes_f);
        place_ptr(d_arena, cur, p.d_sp_roq_a2_f, raw_sp_bytes_f);
        place_ptr(d_arena, cur, p.d_sp_roq_a3_f, raw_sp_bytes_f);
    } else {
        place_ptr(d_arena, cur, p.d_sp_rv, raw_sp_bytes_d);
        place_ptr(d_arena, cur, p.d_sp_ro, raw_sp_bytes_d);
        place_ptr(d_arena, cur, p.d_sp_rad_f, raw_sp_bytes_f);
        place_ptr(d_arena, cur, p.d_sp_xref_f, raw_sp_bytes_f);
        place_ptr(d_arena, cur, p.d_sp_rv_a0_f, raw_sp_bytes_f);
        place_ptr(d_arena, cur, p.d_sp_rv_a1_f, raw_sp_bytes_f);
        place_ptr(d_arena, cur, p.d_sp_rv_a2_f, raw_sp_bytes_f);
        place_ptr(d_arena, cur, p.d_sp_rv_a3_f, raw_sp_bytes_f);
        place_ptr(d_arena, cur, p.d_sp_roq_a0_f, raw_sp_bytes_f);
        place_ptr(d_arena, cur, p.d_sp_roq_a1_f, raw_sp_bytes_f);
        place_ptr(d_arena, cur, p.d_sp_roq_a2_f, raw_sp_bytes_f);
        place_ptr(d_arena, cur, p.d_sp_roq_a3_f, raw_sp_bytes_f);
    }

    if (!check_cuda(cudaMemcpyAsync(p.d_meta, t.h_meta.data(), static_cast<size_t>(n_species) * sizeof(SpMolpotMeta), cudaMemcpyHostToDevice, stream), "cpy meta")) {
        return false;
    }
    if (t.use_fp64) {
        if (!check_cuda(cudaMemcpyAsync(p.d_sp_rad, sp_rad, raw_sp_bytes_d, cudaMemcpyHostToDevice, stream), "cpy sp_rad") ||
            !check_cuda(cudaMemcpyAsync(p.d_sp_rv, sp_rv, raw_sp_bytes_d, cudaMemcpyHostToDevice, stream), "cpy sp_rv") ||
            !check_cuda(cudaMemcpyAsync(p.d_sp_ro, sp_ro, raw_sp_bytes_d, cudaMemcpyHostToDevice, stream), "cpy sp_ro") ||
            !check_cuda(cudaMemcpyAsync(p.d_sp_snlo_rv, sp_snlo_rv, raw_sp_bytes_d, cudaMemcpyHostToDevice, stream), "cpy sp_snlo_rv") ||
            !check_cuda(cudaMemcpyAsync(p.d_sp_snlo_roq, sp_snlo_roq, raw_sp_bytes_d, cudaMemcpyHostToDevice, stream), "cpy sp_snlo_roq")) {
            return false;
        }
    } else if (t.use_hybrid) {
        if (!check_cuda(cudaMemcpyAsync(p.d_sp_rad, sp_rad, raw_sp_bytes_d, cudaMemcpyHostToDevice, stream), "cpy sp_rad") ||
            !check_cuda(cudaMemcpyAsync(p.d_sp_rv, sp_rv, raw_sp_bytes_d, cudaMemcpyHostToDevice, stream), "cpy sp_rv") ||
            !check_cuda(cudaMemcpyAsync(p.d_sp_ro, sp_ro, raw_sp_bytes_d, cudaMemcpyHostToDevice, stream), "cpy sp_ro") ||
            !check_cuda(cudaMemcpyAsync(p.d_sp_xref, t.h_xref.data(), raw_sp_bytes_d, cudaMemcpyHostToDevice, stream), "cpy xref") ||
            !check_cuda(cudaMemcpyAsync(p.d_sp_rv_a0, t.h_rv_a0.data(), raw_sp_bytes_d, cudaMemcpyHostToDevice, stream), "cpy rv_a0") ||
            !check_cuda(cudaMemcpyAsync(p.d_sp_roq_a0, t.h_roq_a0.data(), raw_sp_bytes_d, cudaMemcpyHostToDevice, stream), "cpy roq_a0") ||
            !check_cuda(cudaMemcpyAsync(p.d_sp_rv_a1_f, t.h_rv_a1_f.data(), raw_sp_bytes_f, cudaMemcpyHostToDevice, stream), "cpy rv_a1f") ||
            !check_cuda(cudaMemcpyAsync(p.d_sp_rv_a2_f, t.h_rv_a2_f.data(), raw_sp_bytes_f, cudaMemcpyHostToDevice, stream), "cpy rv_a2f") ||
            !check_cuda(cudaMemcpyAsync(p.d_sp_rv_a3_f, t.h_rv_a3_f.data(), raw_sp_bytes_f, cudaMemcpyHostToDevice, stream), "cpy rv_a3f") ||
            !check_cuda(cudaMemcpyAsync(p.d_sp_roq_a1_f, t.h_roq_a1_f.data(), raw_sp_bytes_f, cudaMemcpyHostToDevice, stream), "cpy roq_a1f") ||
            !check_cuda(cudaMemcpyAsync(p.d_sp_roq_a2_f, t.h_roq_a2_f.data(), raw_sp_bytes_f, cudaMemcpyHostToDevice, stream), "cpy roq_a2f") ||
            !check_cuda(cudaMemcpyAsync(p.d_sp_roq_a3_f, t.h_roq_a3_f.data(), raw_sp_bytes_f, cudaMemcpyHostToDevice, stream), "cpy roq_a3f")) {
            return false;
        }
    } else {
        if (!check_cuda(cudaMemcpyAsync(p.d_sp_rv, sp_rv, raw_sp_bytes_d, cudaMemcpyHostToDevice, stream), "cpy sp_rv") ||
            !check_cuda(cudaMemcpyAsync(p.d_sp_ro, sp_ro, raw_sp_bytes_d, cudaMemcpyHostToDevice, stream), "cpy sp_ro") ||
            !check_cuda(cudaMemcpyAsync(p.d_sp_rad_f, t.h_rad_f.data(), raw_sp_bytes_f, cudaMemcpyHostToDevice, stream), "cpy sp_rad_f") ||
            !check_cuda(cudaMemcpyAsync(p.d_sp_xref_f, t.h_xref_f.data(), raw_sp_bytes_f, cudaMemcpyHostToDevice, stream), "cpy xref_f") ||
            !check_cuda(cudaMemcpyAsync(p.d_sp_rv_a0_f, t.h_rv_a0_f.data(), raw_sp_bytes_f, cudaMemcpyHostToDevice, stream), "cpy rv_a0f") ||
            !check_cuda(cudaMemcpyAsync(p.d_sp_rv_a1_f, t.h_rv_a1_f.data(), raw_sp_bytes_f, cudaMemcpyHostToDevice, stream), "cpy rv_a1f") ||
            !check_cuda(cudaMemcpyAsync(p.d_sp_rv_a2_f, t.h_rv_a2_f.data(), raw_sp_bytes_f, cudaMemcpyHostToDevice, stream), "cpy rv_a2f") ||
            !check_cuda(cudaMemcpyAsync(p.d_sp_rv_a3_f, t.h_rv_a3_f.data(), raw_sp_bytes_f, cudaMemcpyHostToDevice, stream), "cpy rv_a3f") ||
            !check_cuda(cudaMemcpyAsync(p.d_sp_roq_a0_f, t.h_roq_a0_f.data(), raw_sp_bytes_f, cudaMemcpyHostToDevice, stream), "cpy roq_a0f") ||
            !check_cuda(cudaMemcpyAsync(p.d_sp_roq_a1_f, t.h_roq_a1_f.data(), raw_sp_bytes_f, cudaMemcpyHostToDevice, stream), "cpy roq_a1f") ||
            !check_cuda(cudaMemcpyAsync(p.d_sp_roq_a2_f, t.h_roq_a2_f.data(), raw_sp_bytes_f, cudaMemcpyHostToDevice, stream), "cpy roq_a2f") ||
            !check_cuda(cudaMemcpyAsync(p.d_sp_roq_a3_f, t.h_roq_a3_f.data(), raw_sp_bytes_f, cudaMemcpyHostToDevice, stream), "cpy roq_a3f")) {
            return false;
        }
    }
    return true;
}

inline bool launch_molpot_batch(
    const MolpotHostTables& t, const MolpotDevicePtrs& p,
    int n_species, int bc, int bnbr, int block_threads,
    const int* d_center_sp, const int* d_center_imax, const double* d_center_tail,
    const int* d_center_off, const int* d_center_z1_end,
    const int* d_nbr_sp, const double* d_nbr_dist, const int* d_nbr_mult,
    double* d_out_zpalph, double* d_out_rototl, cudaStream_t stream) {
    const int s_tile_cap = (n_species == 1) ? 1 : 2;
    const int use_molpot_cheb = phagen_molpot_cheb_enabled();
    const int use_molpot_z3 = phagen_molpot_z3_enabled();
    if (t.use_fp64) {
        const size_t smem_bytes =
            (static_cast<size_t>(s_tile_cap) * 3 * 441 + 441 + kMolpotNbrTile + 2 * 442 + 4 * kMolpotChebM) * sizeof(double) +
            static_cast<size_t>(4 * kMolpotNbrTile + 2) * sizeof(int);
        if (smem_bytes > 48000 && !check_cuda(cudaFuncSetAttribute(kernel_molpot_fp64, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes)), "molpot_fp64 smem")) {
            return false;
        }
        kernel_molpot_fp64<<<bc, block_threads, smem_bytes, stream>>>(
            n_species, use_molpot_cheb, use_molpot_z3, p.d_meta, p.d_sp_rad, p.d_sp_rv, p.d_sp_ro, p.d_sp_snlo_rv, p.d_sp_snlo_roq,
            bc, d_center_sp, d_center_imax, d_center_tail, d_center_off, d_center_z1_end,
            d_nbr_sp, d_nbr_dist, d_nbr_mult, d_out_zpalph, d_out_rototl);
        return check_cuda(cudaGetLastError(), "kernel_molpot_fp64");
    }
    if (t.use_hybrid) {
        const size_t smem_bytes =
            (static_cast<size_t>(s_tile_cap) * 4 * 441 + 441 + 2 * kMolpotNbrTile + 2 * 442 + 4 * kMolpotChebM) * sizeof(double) +
            static_cast<size_t>(s_tile_cap) * 6 * 441 * sizeof(float) +
            static_cast<size_t>(3 * kMolpotNbrTile + 2) * sizeof(int);
        if (smem_bytes > 48000 && !check_cuda(cudaFuncSetAttribute(kernel_molpot_hybrid, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes)), "molpot_hybrid smem")) {
            return false;
        }
        int splits = 1;
        if (bc < 64 && bnbr >= 256) {
            splits = std::min(8, std::max(1, 64 / bc));
            kernel_molpot_init_out<<<(bc * 441 + 255) / 256, 256, 0, stream>>>(
                bc, d_center_sp, d_center_imax, p.d_sp_rv, p.d_sp_ro, d_out_zpalph, d_out_rototl);
            if (!check_cuda(cudaGetLastError(), "kernel_molpot_init_out")) return false;
        }
        kernel_molpot_hybrid<<<bc * splits, block_threads, smem_bytes, stream>>>(
            n_species, use_molpot_cheb, use_molpot_z3, p.d_meta, p.d_sp_rad, p.d_sp_xref, p.d_sp_rv_a0, p.d_sp_roq_a0,
            p.d_sp_rv_a1_f, p.d_sp_rv_a2_f, p.d_sp_rv_a3_f,
            p.d_sp_roq_a1_f, p.d_sp_roq_a2_f, p.d_sp_roq_a3_f,
            p.d_sp_rv, p.d_sp_ro,
            bc, splits, d_center_sp, d_center_imax, d_center_tail, d_center_off, d_center_z1_end,
            d_nbr_sp, d_nbr_dist, d_nbr_mult, d_out_zpalph, d_out_rototl);
        return check_cuda(cudaGetLastError(), "kernel_molpot_hybrid");
    }
    const size_t smem_bytes =
        static_cast<size_t>(4 * kMolpotChebM) * sizeof(double) +
        (static_cast<size_t>(s_tile_cap) * 10 * 441 + 441 + 2 * kMolpotNbrTile + 2 * 442) * sizeof(float) +
        static_cast<size_t>(3 * kMolpotNbrTile + 2) * sizeof(int);
    if (smem_bytes > 48000 && !check_cuda(cudaFuncSetAttribute(kernel_molpot_fp32, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes)), "molpot_fp32 smem")) {
        return false;
    }
    int splits = 1;
    if (bc < 64 && bnbr >= 256) {
        splits = std::min(8, std::max(1, 64 / bc));
        kernel_molpot_init_out<<<(bc * 441 + 255) / 256, 256, 0, stream>>>(
            bc, d_center_sp, d_center_imax, p.d_sp_rv, p.d_sp_ro, d_out_zpalph, d_out_rototl);
        if (!check_cuda(cudaGetLastError(), "kernel_molpot_init_out")) return false;
    }
    kernel_molpot_fp32<<<bc * splits, block_threads, smem_bytes, stream>>>(
        n_species, use_molpot_cheb, use_molpot_z3, p.d_meta, p.d_sp_rad_f, p.d_sp_xref_f,
        p.d_sp_rv_a0_f, p.d_sp_rv_a1_f, p.d_sp_rv_a2_f, p.d_sp_rv_a3_f,
        p.d_sp_roq_a0_f, p.d_sp_roq_a1_f, p.d_sp_roq_a2_f, p.d_sp_roq_a3_f,
        p.d_sp_rv, p.d_sp_ro,
        bc, splits, d_center_sp, d_center_imax, d_center_tail, d_center_off, d_center_z1_end,
        d_nbr_sp, d_nbr_dist, d_nbr_mult, d_out_zpalph, d_out_rototl);
    return check_cuda(cudaGetLastError(), "kernel_molpot_fp32");
}

} // namespace

extern "C" {

int phagen_gpu_is_built(void) {
    return 1;
}

int phagen_gpu_device_available(size_t* free_bytes, size_t* total_bytes) {
    GpuSession& sess = gpu_session();
    std::lock_guard<std::mutex> lk(sess.mtx);
    if (!free_bytes && !total_bytes && sess.device_ok) {
        return 1;
    }

    int dev_count = 0;
    cudaError_t err = cudaGetDeviceCount(&dev_count);
    if (err != cudaSuccess || dev_count <= 0) {
        clear_cuda_error();
        if (free_bytes) *free_bytes = 0;
        if (total_bytes) *total_bytes = 0;
        return 0;
    }

    size_t fb = 0;
    size_t tb = 0;
    err = cudaMemGetInfo(&fb, &tb);
    if (err != cudaSuccess) {
        clear_cuda_error();
        if (free_bytes) *free_bytes = 0;
        if (total_bytes) *total_bytes = 0;
        return 0;
    }

    sess.device_ok = true;
    if (free_bytes) *free_bytes = fb;
    if (total_bytes) *total_bytes = tb;
    return 1;
}

void phagen_gpu_session_begin(size_t vram_limit_bytes) {
    GpuSession& sess = gpu_session();
    std::lock_guard<std::mutex> lk(sess.mtx);
    sess.ensure_stream();
    sess.peak_run_bytes = 0;
    const size_t eff_limit = (vram_limit_bytes > 0) ? vram_limit_bytes : env_gpu_maxgb_bytes();
    if (eff_limit > 0 && sess.d_arena != nullptr && sess.d_arena_cap > eff_limit) {
        if (sess.stream_ok && sess.stream != nullptr) cudaStreamSynchronize(sess.stream);
        cudaFree(sess.d_arena);
        sess.d_arena = nullptr;
        sess.d_arena_cap = 0;
    }
}

void phagen_gpu_session_end(void) {
    GpuSession& sess = gpu_session();
    std::lock_guard<std::mutex> lk(sess.mtx);
    sess.trim_session();
}

int phagen_gpu_has_fast_fp64(void) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        clear_cuda_error();
        return 0;
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
        clear_cuda_error();
        return 0;
    }
    if ((prop.major == 7 && prop.minor == 0) ||
        (prop.major == 8 && prop.minor == 0) ||
        (prop.major == 9 && prop.minor == 0)) {
        return 1;
    }
    return 0;
}

size_t phagen_gpu_get_last_vram_bytes(void) {
    GpuSession& sess = gpu_session();
    std::lock_guard<std::mutex> lk(sess.mtx);
    return sess.peak_run_bytes;
}

int phagen_gpu_molpot(
    int n_species,
    const double* sp_rad,
    const double* sp_rv,
    const double* sp_ro,
    const double* sp_snlo_rv,
    const double* sp_snlo_roq,
    int n_centers,
    const int* center_sp,
    const int* center_imax,
    const double* center_tail_slope,
    const int* center_nbr_off,
    const int* center_z1_end,
    const int* nbr_sp,
    const double* nbr_dist,
    const int* nbr_mult,
    double* out_zpalph,
    double* out_rototl,
    size_t vram_limit_bytes,
    int precision_mode) {
    if (n_centers == 0) return 0;
    const int eff_prec = resolve_precision_mode(precision_mode);
    if (eff_prec < 0) return -1;
    if (n_species <= 0 || n_centers < 0 ||
        !sp_rad || !sp_rv || !sp_ro || !sp_snlo_rv || !sp_snlo_roq ||
        !center_sp || !center_imax || !center_tail_slope ||
        !center_nbr_off || !center_z1_end || !out_zpalph || !out_rototl) {
        return -1;
    }

    int max_imax = 1;
    for (int c = 0; c < n_centers; ++c) {
        if (center_sp[c] < 0 || center_sp[c] >= n_species) return -1;
        if (center_imax[c] < 1 || center_imax[c] > 441) return -1;
        if (center_imax[c] > max_imax) max_imax = center_imax[c];
        if (center_nbr_off[c] < 0 || center_z1_end[c] < center_nbr_off[c] ||
            center_nbr_off[c + 1] < center_z1_end[c]) {
            return -1;
        }
    }
    const int nnbr_total = center_nbr_off[n_centers];
    if (nnbr_total > 0 && (!nbr_sp || !nbr_dist || !nbr_mult)) return -1;

    GpuSession& sess = gpu_session();
    std::lock_guard<std::mutex> lk(sess.mtx);
    if (!sess.ensure_stream()) return -1;
    size_t budget = 0;
    if (!sess.query_budget(vram_limit_bytes, budget)) return -1;
    sess.device_ok = true;

    MolpotHostTables tables;
    build_molpot_host_tables(eff_prec, n_species, n_centers, nnbr_total,
                             sp_rad, sp_rv, sp_ro, sp_snlo_rv, sp_snlo_roq, tables);
    if (tables.sz_sp_all + 4096 >= budget) return -1;

    auto batch_arena_bytes = [&](int bc, int bnbr) -> size_t {
        size_t cur = tables.sz_sp_all;
        cur += align256(static_cast<size_t>(bc) * sizeof(int));
        cur += align256(static_cast<size_t>(bc) * sizeof(int));
        cur += align256(static_cast<size_t>(bc) * sizeof(double));
        cur += align256(static_cast<size_t>(bc + 1) * sizeof(int));
        cur += align256(static_cast<size_t>(bc) * sizeof(int));
        const size_t n_alloc = static_cast<size_t>(bnbr > 0 ? bnbr : 1);
        cur += align256(n_alloc * sizeof(int));
        cur += align256(n_alloc * sizeof(double));
        cur += align256(n_alloc * sizeof(int));
        cur += 2 * align256(static_cast<size_t>(bc) * 441 * sizeof(double));
        return cur;
    };

    struct BatchRange { int c0, c1; };
    std::vector<BatchRange> batches;
    int max_bc = 0, max_bnbr = 0;
    {
        int c0 = 0;
        while (c0 < n_centers) {
            int c1 = c0;
            while (c1 < n_centers) {
                const int next_bc = (c1 + 1) - c0;
                const int next_bnbr = center_nbr_off[c1 + 1] - center_nbr_off[c0];
                if (batch_arena_bytes(next_bc, next_bnbr) > budget) break;
                ++c1;
            }
            if (c1 == c0) return -1;
            batches.push_back({c0, c1});
            max_bc = std::max(max_bc, c1 - c0);
            max_bnbr = std::max(max_bnbr, center_nbr_off[c1] - center_nbr_off[c0]);
            c0 = c1;
        }
    }

    const size_t total_arena = batch_arena_bytes(max_bc, max_bnbr);
    char* d_arena = sess.ensure_device_arena(total_arena, budget);
    if (!d_arena) return -1;

    cudaStream_t stream = sess.stream;
    size_t cur = 0;
    MolpotDevicePtrs dp;
    if (!place_and_upload_molpot_tables(d_arena, cur, n_species, sp_rad, sp_rv, sp_ro, sp_snlo_rv, sp_snlo_roq, tables, stream, dp)) {
        return -1;
    }

    int *d_center_sp = nullptr, *d_center_imax = nullptr;
    double* d_center_tail = nullptr;
    int *d_center_off = nullptr, *d_center_z1_end = nullptr;
    int *d_nbr_sp = nullptr, *d_nbr_mult = nullptr;
    double* d_nbr_dist = nullptr;
    double *d_out_zpalph = nullptr, *d_out_rototl = nullptr;
    place_ptr(d_arena, cur, d_center_sp, static_cast<size_t>(max_bc) * sizeof(int));
    place_ptr(d_arena, cur, d_center_imax, static_cast<size_t>(max_bc) * sizeof(int));
    place_ptr(d_arena, cur, d_center_tail, static_cast<size_t>(max_bc) * sizeof(double));
    place_ptr(d_arena, cur, d_center_off, static_cast<size_t>(max_bc + 1) * sizeof(int));
    place_ptr(d_arena, cur, d_center_z1_end, static_cast<size_t>(max_bc) * sizeof(int));
    const size_t max_n_alloc = static_cast<size_t>(max_bnbr > 0 ? max_bnbr : 1);
    place_ptr(d_arena, cur, d_nbr_sp, max_n_alloc * sizeof(int));
    place_ptr(d_arena, cur, d_nbr_dist, max_n_alloc * sizeof(double));
    place_ptr(d_arena, cur, d_nbr_mult, max_n_alloc * sizeof(int));
    place_ptr(d_arena, cur, d_out_zpalph, static_cast<size_t>(max_bc) * 441 * sizeof(double));
    place_ptr(d_arena, cur, d_out_rototl, static_cast<size_t>(max_bc) * 441 * sizeof(double));

    int block_threads = ((max_imax + 31) & ~31);
    if (block_threads < 64) block_threads = 64;
    if (block_threads > 448) block_threads = 448;
    if (block_threads < max_imax) block_threads = 256;

    std::vector<int> h_off(max_bc + 1);
    std::vector<int> h_z1(max_bc);

    for (const BatchRange& br : batches) {
        const int bc = br.c1 - br.c0;
        const int base_off = center_nbr_off[br.c0];
        const int bnbr = center_nbr_off[br.c1] - base_off;

        for (int i = 0; i <= bc; ++i) h_off[i] = center_nbr_off[br.c0 + i] - base_off;
        for (int i = 0; i < bc; ++i) h_z1[i] = center_z1_end[br.c0 + i] - base_off;

        if (!check_cuda(cudaMemcpyAsync(d_center_sp, center_sp + br.c0, static_cast<size_t>(bc) * sizeof(int), cudaMemcpyHostToDevice, stream), "cpy c_sp") ||
            !check_cuda(cudaMemcpyAsync(d_center_imax, center_imax + br.c0, static_cast<size_t>(bc) * sizeof(int), cudaMemcpyHostToDevice, stream), "cpy c_imax") ||
            !check_cuda(cudaMemcpyAsync(d_center_tail, center_tail_slope + br.c0, static_cast<size_t>(bc) * sizeof(double), cudaMemcpyHostToDevice, stream), "cpy c_tail") ||
            !check_cuda(cudaMemcpyAsync(d_center_off, h_off.data(), static_cast<size_t>(bc + 1) * sizeof(int), cudaMemcpyHostToDevice, stream), "cpy c_off") ||
            !check_cuda(cudaMemcpyAsync(d_center_z1_end, h_z1.data(), static_cast<size_t>(bc) * sizeof(int), cudaMemcpyHostToDevice, stream), "cpy c_z1")) {
            return -1;
        }
        if (bnbr > 0) {
            if (!check_cuda(cudaMemcpyAsync(d_nbr_sp, nbr_sp + base_off, static_cast<size_t>(bnbr) * sizeof(int), cudaMemcpyHostToDevice, stream), "cpy n_sp") ||
                !check_cuda(cudaMemcpyAsync(d_nbr_dist, nbr_dist + base_off, static_cast<size_t>(bnbr) * sizeof(double), cudaMemcpyHostToDevice, stream), "cpy n_dist") ||
                !check_cuda(cudaMemcpyAsync(d_nbr_mult, nbr_mult + base_off, static_cast<size_t>(bnbr) * sizeof(int), cudaMemcpyHostToDevice, stream), "cpy n_mult")) {
                return -1;
            }
        }

        if (!launch_molpot_batch(
                tables, dp, n_species, bc, bnbr, block_threads,
                d_center_sp, d_center_imax, d_center_tail, d_center_off, d_center_z1_end,
                d_nbr_sp, d_nbr_dist, d_nbr_mult, d_out_zpalph, d_out_rototl, stream)) {
            return -1;
        }

        const size_t out_bytes = static_cast<size_t>(bc) * 441 * sizeof(double);
        if (!check_cuda(cudaMemcpyAsync(out_zpalph + static_cast<size_t>(br.c0) * 441, d_out_zpalph, out_bytes, cudaMemcpyDeviceToHost, stream), "cpy zpalph") ||
            !check_cuda(cudaMemcpyAsync(out_rototl + static_cast<size_t>(br.c0) * 441, d_out_rototl, out_bytes, cudaMemcpyDeviceToHost, stream), "cpy rototl")) {
            return -1;
        }
    }

    if (!check_cuda(cudaStreamSynchronize(stream), "molpot sync")) return -1;
    return 0;
}

int phagen_gpu_molpot_grid(
    int n_species,
    const double* sp_rad,
    const double* sp_rv,
    const double* sp_ro,
    const double* sp_snlo_rv,
    const double* sp_snlo_roq,
    const double* sp_r_z1_cut,
    const double* sp_rad437,
    const double* sp_rad439,
    const double* sp_crv,
    int n_atoms,
    const double* gx,
    const double* gy,
    const double* gz,
    const int* gsp,
    const int* gorig,
    const double* gcrv,
    int n_cells,
    const PhagenGridCell* cells,
    int n_macro,
    const PhagenGridMacroCell* macro_cells,
    int n_macro_children,
    const int* macro_child_ids,
    double cl_minx,
    double cl_maxx,
    double cl_miny,
    double cl_maxy,
    double cl_minz,
    double cl_maxz,
    int n_envs,
    const int* env_rep,
    const int* env_sp,
    const int* env_imax,
    const double* env_pos_x,
    const double* env_pos_y,
    const double* env_pos_z,
    const double* env_rlim,
    const double* env_rmax_a,
    double* out_zpalph,
    double* out_rototl,
    size_t vram_limit_bytes,
    int precision_mode,
    double* out_csr_ms) {
    if (n_envs == 0) {
        if (out_csr_ms) *out_csr_ms = 0.0;
        return 0;
    }
    const int eff_prec = resolve_precision_mode(precision_mode);
    if (eff_prec < 0) return -1;
    if (n_species <= 0 || n_atoms <= 0 || n_envs < 0 ||
        !sp_rad || !sp_rv || !sp_ro || !sp_snlo_rv || !sp_snlo_roq ||
        !sp_r_z1_cut || !sp_rad437 || !sp_rad439 || !sp_crv ||
        !gx || !gy || !gz || !gsp || !gorig || !gcrv ||
        !cells || !macro_cells || !macro_child_ids ||
        !env_rep || !env_sp || !env_imax ||
        !env_pos_x || !env_pos_y || !env_pos_z || !env_rlim || !env_rmax_a ||
        !out_zpalph || !out_rototl) {
        return -1;
    }

    int max_imax = 1;
    for (int e = 0; e < n_envs; ++e) {
        if (env_sp[e] < 0 || env_sp[e] >= n_species) return -1;
        if (env_imax[e] < 1 || env_imax[e] > 441) return -1;
        if (env_imax[e] > max_imax) max_imax = env_imax[e];
    }

    double max_z1_cut = 0.0;
    double min_rad437 = sp_rad437[0];
    for (int s = 0; s < n_species; ++s) {
        if (sp_r_z1_cut[s] > max_z1_cut) max_z1_cut = sp_r_z1_cut[s];
        if (sp_rad437[s] < min_rad437) min_rad437 = sp_rad437[s];
    }

    const double origin_x = 0.5 * (cl_minx + cl_maxx);
    const double origin_y = 0.5 * (cl_miny + cl_maxy);
    const double origin_z = 0.5 * (cl_minz + cl_maxz);
    const double half_span = 0.5 * std::max({cl_maxx - cl_minx, cl_maxy - cl_miny, cl_maxz - cl_minz, 1.0});
    const double eps_axis = 2.0e-6 * half_span + 1.0e-5;
    const float pad_f = static_cast<float>(4.0 * eps_axis);

    std::vector<float> h_fx(n_atoms), h_fy(n_atoms), h_fz(n_atoms);
    for (int i = 0; i < n_atoms; ++i) {
        h_fx[i] = static_cast<float>(gx[i] - origin_x);
        h_fy[i] = static_cast<float>(gy[i] - origin_y);
        h_fz[i] = static_cast<float>(gz[i] - origin_z);
    }

    GpuSession& sess = gpu_session();
    std::lock_guard<std::mutex> lk(sess.mtx);
    if (!sess.ensure_stream()) return -1;
    size_t budget = 0;
    if (!sess.query_budget(vram_limit_bytes, budget)) return -1;
    sess.device_ok = true;
    cudaStream_t stream = sess.stream;

    // Static grid + global env input footprint
    const size_t sz_grid =
        align256(static_cast<size_t>(n_species) * sizeof(double)) * 4 +
        align256(static_cast<size_t>(n_atoms) * sizeof(double)) * 4 +
        align256(static_cast<size_t>(n_atoms) * sizeof(float)) * 3 +
        align256(static_cast<size_t>(n_atoms) * sizeof(int)) * 2 +
        align256(static_cast<size_t>(std::max(1, n_cells)) * sizeof(PhagenGridCell)) +
        align256(static_cast<size_t>(std::max(1, n_macro)) * sizeof(PhagenGridMacroCell)) +
        align256(static_cast<size_t>(std::max(1, n_macro_children)) * sizeof(int)) +
        align256(static_cast<size_t>(n_envs) * sizeof(int)) +
        align256(static_cast<size_t>(n_envs) * sizeof(double)) * 5;

    const size_t sz_p1_out =
        align256(static_cast<size_t>(n_envs) * sizeof(int)) * 2 +
        align256(static_cast<size_t>(n_envs) * sizeof(double));

    const auto t_csr_start = std::chrono::steady_clock::now();

    const size_t p1_need = sz_grid + sz_p1_out;
    if (p1_need > budget) return -1;
    char* d_arena = sess.ensure_device_arena(p1_need, budget);
    if (!d_arena) return -1;

    auto upload_grid_prefix = [&](char* arena, size_t& cur_p,
                                  double*& d_sp_z1, double*& d_sp_r437, double*& d_sp_r439, double*& d_sp_crv,
                                  double*& d_gx, double*& d_gy, double*& d_gz, double*& d_gcrv,
                                  float*& d_fx, float*& d_fy, float*& d_fz,
                                  int*& d_gsp, int*& d_gorig,
                                  PhagenGridCell*& d_cells, PhagenGridMacroCell*& d_macro, int*& d_child_ids,
                                  int*& d_erep, double*& d_epx, double*& d_epy, double*& d_epz,
                                  double*& d_erlim, double*& d_ermax, bool do_upload) -> bool {
        place_ptr(arena, cur_p, d_sp_z1, static_cast<size_t>(n_species) * sizeof(double));
        place_ptr(arena, cur_p, d_sp_r437, static_cast<size_t>(n_species) * sizeof(double));
        place_ptr(arena, cur_p, d_sp_r439, static_cast<size_t>(n_species) * sizeof(double));
        place_ptr(arena, cur_p, d_sp_crv, static_cast<size_t>(n_species) * sizeof(double));
        place_ptr(arena, cur_p, d_gx, static_cast<size_t>(n_atoms) * sizeof(double));
        place_ptr(arena, cur_p, d_gy, static_cast<size_t>(n_atoms) * sizeof(double));
        place_ptr(arena, cur_p, d_gz, static_cast<size_t>(n_atoms) * sizeof(double));
        place_ptr(arena, cur_p, d_gcrv, static_cast<size_t>(n_atoms) * sizeof(double));
        place_ptr(arena, cur_p, d_fx, static_cast<size_t>(n_atoms) * sizeof(float));
        place_ptr(arena, cur_p, d_fy, static_cast<size_t>(n_atoms) * sizeof(float));
        place_ptr(arena, cur_p, d_fz, static_cast<size_t>(n_atoms) * sizeof(float));
        place_ptr(arena, cur_p, d_gsp, static_cast<size_t>(n_atoms) * sizeof(int));
        place_ptr(arena, cur_p, d_gorig, static_cast<size_t>(n_atoms) * sizeof(int));
        place_ptr(arena, cur_p, d_cells, static_cast<size_t>(std::max(1, n_cells)) * sizeof(PhagenGridCell));
        place_ptr(arena, cur_p, d_macro, static_cast<size_t>(std::max(1, n_macro)) * sizeof(PhagenGridMacroCell));
        place_ptr(arena, cur_p, d_child_ids, static_cast<size_t>(std::max(1, n_macro_children)) * sizeof(int));
        place_ptr(arena, cur_p, d_erep, static_cast<size_t>(n_envs) * sizeof(int));
        place_ptr(arena, cur_p, d_epx, static_cast<size_t>(n_envs) * sizeof(double));
        place_ptr(arena, cur_p, d_epy, static_cast<size_t>(n_envs) * sizeof(double));
        place_ptr(arena, cur_p, d_epz, static_cast<size_t>(n_envs) * sizeof(double));
        place_ptr(arena, cur_p, d_erlim, static_cast<size_t>(n_envs) * sizeof(double));
        place_ptr(arena, cur_p, d_ermax, static_cast<size_t>(n_envs) * sizeof(double));
        if (!do_upload) return true;
        if (!check_cuda(cudaMemcpyAsync(d_sp_z1, sp_r_z1_cut, static_cast<size_t>(n_species) * sizeof(double), cudaMemcpyHostToDevice, stream), "g cpy z1") ||
            !check_cuda(cudaMemcpyAsync(d_sp_r437, sp_rad437, static_cast<size_t>(n_species) * sizeof(double), cudaMemcpyHostToDevice, stream), "g cpy 437") ||
            !check_cuda(cudaMemcpyAsync(d_sp_r439, sp_rad439, static_cast<size_t>(n_species) * sizeof(double), cudaMemcpyHostToDevice, stream), "g cpy 439") ||
            !check_cuda(cudaMemcpyAsync(d_sp_crv, sp_crv, static_cast<size_t>(n_species) * sizeof(double), cudaMemcpyHostToDevice, stream), "g cpy crv") ||
            !check_cuda(cudaMemcpyAsync(d_gx, gx, static_cast<size_t>(n_atoms) * sizeof(double), cudaMemcpyHostToDevice, stream), "g cpy gx") ||
            !check_cuda(cudaMemcpyAsync(d_gy, gy, static_cast<size_t>(n_atoms) * sizeof(double), cudaMemcpyHostToDevice, stream), "g cpy gy") ||
            !check_cuda(cudaMemcpyAsync(d_gz, gz, static_cast<size_t>(n_atoms) * sizeof(double), cudaMemcpyHostToDevice, stream), "g cpy gz") ||
            !check_cuda(cudaMemcpyAsync(d_gcrv, gcrv, static_cast<size_t>(n_atoms) * sizeof(double), cudaMemcpyHostToDevice, stream), "g cpy gcrv") ||
            !check_cuda(cudaMemcpyAsync(d_fx, h_fx.data(), static_cast<size_t>(n_atoms) * sizeof(float), cudaMemcpyHostToDevice, stream), "g cpy fx") ||
            !check_cuda(cudaMemcpyAsync(d_fy, h_fy.data(), static_cast<size_t>(n_atoms) * sizeof(float), cudaMemcpyHostToDevice, stream), "g cpy fy") ||
            !check_cuda(cudaMemcpyAsync(d_fz, h_fz.data(), static_cast<size_t>(n_atoms) * sizeof(float), cudaMemcpyHostToDevice, stream), "g cpy fz") ||
            !check_cuda(cudaMemcpyAsync(d_gsp, gsp, static_cast<size_t>(n_atoms) * sizeof(int), cudaMemcpyHostToDevice, stream), "g cpy gsp") ||
            !check_cuda(cudaMemcpyAsync(d_gorig, gorig, static_cast<size_t>(n_atoms) * sizeof(int), cudaMemcpyHostToDevice, stream), "g cpy gorig") ||
            (n_cells > 0 && !check_cuda(cudaMemcpyAsync(d_cells, cells, static_cast<size_t>(n_cells) * sizeof(PhagenGridCell), cudaMemcpyHostToDevice, stream), "g cpy cells")) ||
            (n_macro > 0 && !check_cuda(cudaMemcpyAsync(d_macro, macro_cells, static_cast<size_t>(n_macro) * sizeof(PhagenGridMacroCell), cudaMemcpyHostToDevice, stream), "g cpy macro")) ||
            (n_macro_children > 0 && !check_cuda(cudaMemcpyAsync(d_child_ids, macro_child_ids, static_cast<size_t>(n_macro_children) * sizeof(int), cudaMemcpyHostToDevice, stream), "g cpy cids")) ||
            !check_cuda(cudaMemcpyAsync(d_erep, env_rep, static_cast<size_t>(n_envs) * sizeof(int), cudaMemcpyHostToDevice, stream), "g cpy erep") ||
            !check_cuda(cudaMemcpyAsync(d_epx, env_pos_x, static_cast<size_t>(n_envs) * sizeof(double), cudaMemcpyHostToDevice, stream), "g cpy epx") ||
            !check_cuda(cudaMemcpyAsync(d_epy, env_pos_y, static_cast<size_t>(n_envs) * sizeof(double), cudaMemcpyHostToDevice, stream), "g cpy epy") ||
            !check_cuda(cudaMemcpyAsync(d_epz, env_pos_z, static_cast<size_t>(n_envs) * sizeof(double), cudaMemcpyHostToDevice, stream), "g cpy epz") ||
            !check_cuda(cudaMemcpyAsync(d_erlim, env_rlim, static_cast<size_t>(n_envs) * sizeof(double), cudaMemcpyHostToDevice, stream), "g cpy erlim") ||
            !check_cuda(cudaMemcpyAsync(d_ermax, env_rmax_a, static_cast<size_t>(n_envs) * sizeof(double), cudaMemcpyHostToDevice, stream), "g cpy ermax")) {
            return false;
        }
        return true;
    };

    double *d_sp_z1 = nullptr, *d_sp_r437 = nullptr, *d_sp_r439 = nullptr, *d_sp_crv = nullptr;
    double *d_gx = nullptr, *d_gy = nullptr, *d_gz = nullptr, *d_gcrv = nullptr;
    float *d_fx = nullptr, *d_fy = nullptr, *d_fz = nullptr;
    int *d_gsp = nullptr, *d_gorig = nullptr;
    PhagenGridCell* d_cells = nullptr;
    PhagenGridMacroCell* d_macro = nullptr;
    int* d_child_ids = nullptr;
    int* d_erep = nullptr;
    double *d_epx = nullptr, *d_epy = nullptr, *d_epz = nullptr, *d_erlim = nullptr, *d_ermax = nullptr;

    size_t cur_p1 = 0;
    if (!upload_grid_prefix(d_arena, cur_p1, d_sp_z1, d_sp_r437, d_sp_r439, d_sp_crv,
                            d_gx, d_gy, d_gz, d_gcrv, d_fx, d_fy, d_fz, d_gsp, d_gorig,
                            d_cells, d_macro, d_child_ids, d_erep, d_epx, d_epy, d_epz, d_erlim, d_ermax, true)) {
        return -1;
    }

    int *d_z1_cnt = nullptr, *d_z3_cnt = nullptr;
    double* d_p1_tail = nullptr;
    place_ptr(d_arena, cur_p1, d_z1_cnt, static_cast<size_t>(n_envs) * sizeof(int));
    place_ptr(d_arena, cur_p1, d_z3_cnt, static_cast<size_t>(n_envs) * sizeof(int));
    place_ptr(d_arena, cur_p1, d_p1_tail, static_cast<size_t>(n_envs) * sizeof(double));

    const int p1_blocks = (n_envs + kCsrWarpsPerBlock - 1) / kCsrWarpsPerBlock;
    kernel_csr_count_tail<<<p1_blocks, kCsrThreadsPerBlock, 0, stream>>>(
        n_envs, max_z1_cut, min_rad437,
        cl_minx, cl_maxx, cl_miny, cl_maxy, cl_minz, cl_maxz,
        origin_x, origin_y, origin_z, pad_f,
        d_sp_z1, d_sp_r437, d_sp_r439, d_sp_crv,
        d_gx, d_gy, d_gz, d_fx, d_fy, d_fz, d_gsp, d_gorig, d_gcrv,
        d_cells, n_macro, d_macro, d_child_ids,
        d_erep, d_epx, d_epy, d_epz, d_erlim, d_ermax,
        d_z1_cnt, d_z3_cnt, d_p1_tail);
    if (!check_cuda(cudaGetLastError(), "kernel_csr_count_tail")) return -1;

    std::vector<int> h_z1_cnt(n_envs), h_z3_cnt(n_envs);
    std::vector<double> h_tail(n_envs);
    if (!check_cuda(cudaMemcpyAsync(h_z1_cnt.data(), d_z1_cnt, static_cast<size_t>(n_envs) * sizeof(int), cudaMemcpyDeviceToHost, stream), "d2h z1_cnt") ||
        !check_cuda(cudaMemcpyAsync(h_z3_cnt.data(), d_z3_cnt, static_cast<size_t>(n_envs) * sizeof(int), cudaMemcpyDeviceToHost, stream), "d2h z3_cnt") ||
        !check_cuda(cudaMemcpyAsync(h_tail.data(), d_p1_tail, static_cast<size_t>(n_envs) * sizeof(double), cudaMemcpyDeviceToHost, stream), "d2h tail") ||
        !check_cuda(cudaStreamSynchronize(stream), "p1 csr sync")) {
        return -1;
    }

    int64_t nnbr_total_64 = 0;
    for (int e = 0; e < n_envs; ++e) {
        nnbr_total_64 += h_z1_cnt[e] + h_z3_cnt[e];
    }
    const int nnbr_clamped = (nnbr_total_64 > static_cast<int64_t>(std::numeric_limits<int>::max()))
        ? std::numeric_limits<int>::max()
        : static_cast<int>(nnbr_total_64);

    MolpotHostTables tables;
    build_molpot_host_tables(eff_prec, n_species, n_envs, nnbr_clamped,
                             sp_rad, sp_rv, sp_ro, sp_snlo_rv, sp_snlo_roq, tables);

    auto chunk_arena_bytes = [&](int bc, int bnbr) -> size_t {
        size_t cur = sz_grid + tables.sz_sp_all;
        cur += align256(static_cast<size_t>(bc) * sizeof(int));
        cur += align256(static_cast<size_t>(bc) * sizeof(int));
        cur += align256(static_cast<size_t>(bc) * sizeof(double));
        cur += align256(static_cast<size_t>(bc + 1) * sizeof(int));
        cur += align256(static_cast<size_t>(bc) * sizeof(int));
        const size_t n_alloc = static_cast<size_t>(bnbr > 0 ? bnbr : 1);
        cur += align256(n_alloc * sizeof(int));
        cur += align256(n_alloc * sizeof(double));
        cur += align256(n_alloc * sizeof(int));
        cur += 2 * align256(static_cast<size_t>(bc) * 441 * sizeof(double));
        return cur;
    };

    struct ChunkRange { int c0, c1, bnbr; };
    std::vector<ChunkRange> chunks;
    int max_bc = 0, max_bnbr = 0;
    {
        int c0 = 0;
        while (c0 < n_envs) {
            int c1 = c0;
            int64_t bn = 0;
            while (c1 < n_envs) {
                const int64_t add_n = static_cast<int64_t>(h_z1_cnt[c1]) + h_z3_cnt[c1];
                if (bn + add_n > 16000000LL && c1 > c0) break;
                const int next_bc = (c1 + 1) - c0;
                const int next_bn = static_cast<int>(bn + add_n);
                if (chunk_arena_bytes(next_bc, next_bn) > budget) break;
                bn += add_n;
                ++c1;
            }
            if (c1 == c0) return -1;
            const int bni = static_cast<int>(bn);
            chunks.push_back({c0, c1, bni});
            max_bc = std::max(max_bc, c1 - c0);
            max_bnbr = std::max(max_bnbr, bni);
            c0 = c1;
        }
    }

    const auto t_csr_p1_done = std::chrono::steady_clock::now();
    double csr_ms_acc = std::chrono::duration<double, std::milli>(t_csr_p1_done - t_csr_start).count();

    const size_t total_arena = chunk_arena_bytes(max_bc, max_bnbr);
    char* const prev_arena = d_arena;
    d_arena = sess.ensure_device_arena(total_arena, budget);
    if (!d_arena) return -1;
    const bool need_reupload_grid = (d_arena != prev_arena);

    size_t cur = 0;
    if (!upload_grid_prefix(d_arena, cur, d_sp_z1, d_sp_r437, d_sp_r439, d_sp_crv,
                            d_gx, d_gy, d_gz, d_gcrv, d_fx, d_fy, d_fz, d_gsp, d_gorig,
                            d_cells, d_macro, d_child_ids, d_erep, d_epx, d_epy, d_epz, d_erlim, d_ermax,
                            need_reupload_grid)) {
        return -1;
    }

    MolpotDevicePtrs dp;
    if (!place_and_upload_molpot_tables(d_arena, cur, n_species, sp_rad, sp_rv, sp_ro, sp_snlo_rv, sp_snlo_roq, tables, stream, dp)) {
        return -1;
    }

    int *d_center_sp = nullptr, *d_center_imax = nullptr;
    double* d_center_tail = nullptr;
    int *d_center_off = nullptr, *d_center_z1_end = nullptr;
    int *d_nbr_sp = nullptr, *d_nbr_mult = nullptr;
    double* d_nbr_dist = nullptr;
    double *d_out_zpalph = nullptr, *d_out_rototl = nullptr;
    place_ptr(d_arena, cur, d_center_sp, static_cast<size_t>(max_bc) * sizeof(int));
    place_ptr(d_arena, cur, d_center_imax, static_cast<size_t>(max_bc) * sizeof(int));
    place_ptr(d_arena, cur, d_center_tail, static_cast<size_t>(max_bc) * sizeof(double));
    place_ptr(d_arena, cur, d_center_off, static_cast<size_t>(max_bc + 1) * sizeof(int));
    place_ptr(d_arena, cur, d_center_z1_end, static_cast<size_t>(max_bc) * sizeof(int));
    const size_t max_n_alloc = static_cast<size_t>(max_bnbr > 0 ? max_bnbr : 1);
    place_ptr(d_arena, cur, d_nbr_sp, max_n_alloc * sizeof(int));
    place_ptr(d_arena, cur, d_nbr_dist, max_n_alloc * sizeof(double));
    place_ptr(d_arena, cur, d_nbr_mult, max_n_alloc * sizeof(int));
    place_ptr(d_arena, cur, d_out_zpalph, static_cast<size_t>(max_bc) * 441 * sizeof(double));
    place_ptr(d_arena, cur, d_out_rototl, static_cast<size_t>(max_bc) * 441 * sizeof(double));

    int block_threads = ((max_imax + 31) & ~31);
    if (block_threads < 64) block_threads = 64;
    if (block_threads > 448) block_threads = 448;
    if (block_threads < max_imax) block_threads = 256;

    std::vector<int> h_off(max_bc + 1);
    std::vector<int> h_z1(max_bc);

    cudaEvent_t ev_p2_beg = nullptr, ev_p2_end = nullptr;
    const bool time_p2 = (out_csr_ms != nullptr);
    if (time_p2) {
        cudaEventCreate(&ev_p2_beg);
        cudaEventCreate(&ev_p2_end);
    }

    for (const ChunkRange& ch : chunks) {
        const int bc = ch.c1 - ch.c0;
        int acc_n = 0;
        for (int i = 0; i < bc; ++i) {
            const int e = ch.c0 + i;
            h_off[i] = acc_n;
            acc_n += h_z1_cnt[e];
            h_z1[i] = acc_n;
            acc_n += h_z3_cnt[e];
        }
        h_off[bc] = acc_n;

        if (!check_cuda(cudaMemcpyAsync(d_center_sp, env_sp + ch.c0, static_cast<size_t>(bc) * sizeof(int), cudaMemcpyHostToDevice, stream), "g cpy c_sp") ||
            !check_cuda(cudaMemcpyAsync(d_center_imax, env_imax + ch.c0, static_cast<size_t>(bc) * sizeof(int), cudaMemcpyHostToDevice, stream), "g cpy c_imax") ||
            !check_cuda(cudaMemcpyAsync(d_center_tail, h_tail.data() + ch.c0, static_cast<size_t>(bc) * sizeof(double), cudaMemcpyHostToDevice, stream), "g cpy c_tail") ||
            !check_cuda(cudaMemcpyAsync(d_center_off, h_off.data(), static_cast<size_t>(bc + 1) * sizeof(int), cudaMemcpyHostToDevice, stream), "g cpy c_off") ||
            !check_cuda(cudaMemcpyAsync(d_center_z1_end, h_z1.data(), static_cast<size_t>(bc) * sizeof(int), cudaMemcpyHostToDevice, stream), "g cpy c_z1")) {
            if (time_p2) { cudaEventDestroy(ev_p2_beg); cudaEventDestroy(ev_p2_end); }
            return -1;
        }

        if (ch.bnbr > 0) {
            const int p2_blocks = (bc + kCsrWarpsPerBlock - 1) / kCsrWarpsPerBlock;
            if (time_p2) cudaEventRecord(ev_p2_beg, stream);
            kernel_csr_fill<<<p2_blocks, kCsrThreadsPerBlock, 0, stream>>>(
                ch.c0, bc, max_z1_cut, min_rad437,
                cl_minx, cl_maxx, cl_miny, cl_maxy, cl_minz, cl_maxz,
                origin_x, origin_y, origin_z, pad_f,
                d_sp_z1, d_sp_r437, d_sp_r439, d_sp_crv,
                d_gx, d_gy, d_gz, d_fx, d_fy, d_fz, d_gsp, d_gorig, d_gcrv,
                d_cells, n_macro, d_macro, d_child_ids,
                d_erep, d_epx, d_epy, d_epz, d_erlim, d_ermax,
                d_center_off, d_center_z1_end,
                d_nbr_sp, d_nbr_dist, d_nbr_mult);
            if (time_p2) cudaEventRecord(ev_p2_end, stream);
            if (!check_cuda(cudaGetLastError(), "kernel_csr_fill")) {
                if (time_p2) { cudaEventDestroy(ev_p2_beg); cudaEventDestroy(ev_p2_end); }
                return -1;
            }
        }

        if (!launch_molpot_batch(
                tables, dp, n_species, bc, ch.bnbr, block_threads,
                d_center_sp, d_center_imax, d_center_tail, d_center_off, d_center_z1_end,
                d_nbr_sp, d_nbr_dist, d_nbr_mult, d_out_zpalph, d_out_rototl, stream)) {
            if (time_p2) { cudaEventDestroy(ev_p2_beg); cudaEventDestroy(ev_p2_end); }
            return -1;
        }

        if (time_p2 && ch.bnbr > 0) {
            cudaEventSynchronize(ev_p2_end);
            float p2_ms = 0.0f;
            cudaEventElapsedTime(&p2_ms, ev_p2_beg, ev_p2_end);
            csr_ms_acc += static_cast<double>(p2_ms);
        }

        const size_t out_bytes = static_cast<size_t>(bc) * 441 * sizeof(double);
        if (!check_cuda(cudaMemcpyAsync(out_zpalph + static_cast<size_t>(ch.c0) * 441, d_out_zpalph, out_bytes, cudaMemcpyDeviceToHost, stream), "g cpy zpalph") ||
            !check_cuda(cudaMemcpyAsync(out_rototl + static_cast<size_t>(ch.c0) * 441, d_out_rototl, out_bytes, cudaMemcpyDeviceToHost, stream), "g cpy rototl")) {
            if (time_p2) { cudaEventDestroy(ev_p2_beg); cudaEventDestroy(ev_p2_end); }
            return -1;
        }
    }

    if (time_p2) {
        cudaEventDestroy(ev_p2_beg);
        cudaEventDestroy(ev_p2_end);
        *out_csr_ms = csr_ms_acc;
    }
    if (!check_cuda(cudaStreamSynchronize(stream), "molpot_grid sync")) return -1;
    return 0;
}

int phagen_gpu_continuum(
    int rel_mode,
    int n_energies,
    const double* e_ryd,
    const double* ek_complex,
    int n_centers,
    int rx_stride,
    double alpha,
    double beta,
    const int* center_z,
    const double* center_rs,
    const double* center_hx,
    const int* center_kmx,
    const int* center_kplx,
    const double* center_rx,
    const int* lmax_ie_ia,
    int max_lmax,
    const double* vx,
    const double* vxr,
    const double* bx,
    const double* vxso,
    double* out_tmat_p,
    double* out_tmat_a,
    size_t vram_limit_bytes,
    int precision_mode) {
    if (n_energies == 0 || n_centers == 0 || max_lmax < 0) return 0;
    const int eff_prec = resolve_precision_mode(precision_mode);
    if (eff_prec < 0) return -1;
    if (n_energies < 0 || n_centers < 0 || rx_stride <= 0 ||
        rel_mode < 0 || rel_mode > 2 ||
        !e_ryd || !ek_complex || !center_z || !center_rs || !center_hx ||
        !center_kmx || !center_kplx || !center_rx || !lmax_ie_ia || !out_tmat_p) {
        return -1;
    }
    if (rel_mode == 0 && !vx) return -1;
    if ((rel_mode == 1 || rel_mode == 2) && (!vxr || !bx)) return -1;
    if (rel_mode == 2 && (!vxso || !out_tmat_a)) return -1;

    for (int ia = 0; ia < n_centers; ++ia) {
        if (center_kmx[ia] > rx_stride || center_kplx[ia] < 3 ||
            center_kplx[ia] + 3 >= center_kmx[ia]) {
            return -1;
        }
    }

    GpuSession& sess = gpu_session();
    std::lock_guard<std::mutex> lk(sess.mtx);
    if (!sess.ensure_stream()) return -1;
    size_t budget = 0;
    if (!sess.query_budget(vram_limit_bytes, budget)) return -1;
    sess.device_ok = true;

    const bool use_fp32_cont = (eff_prec == PHAGEN_PRECISION_SINGLE);
    const bool fast_div = (eff_prec != PHAGEN_PRECISION_DOUBLE);
    const int l_stride = max_lmax + 1;
    const int n_pot_arrays = (rel_mode == 0) ? 1 : ((rel_mode == 1) ? 2 : 3);
    const int n_out_arrays = (rel_mode == 2) ? 2 : 1;

    auto calc_arena_bytes = [&](int bne, int bnc) -> size_t {
        size_t cur = 0;
        cur += align256(static_cast<size_t>(bne) * sizeof(double));
        cur += align256(static_cast<size_t>(bne) * sizeof(double2));
        cur += align256(static_cast<size_t>(bnc) * sizeof(int));
        cur += align256(static_cast<size_t>(bnc) * sizeof(double));
        cur += align256(static_cast<size_t>(bnc) * sizeof(double));
        cur += align256(static_cast<size_t>(bnc) * sizeof(int));
        cur += align256(static_cast<size_t>(bnc) * sizeof(int));
        cur += align256(static_cast<size_t>(bnc) * rx_stride * sizeof(double));
        cur += align256(static_cast<size_t>(bne) * bnc * sizeof(int));
        cur += static_cast<size_t>(n_pot_arrays) * align256(static_cast<size_t>(bne) * bnc * rx_stride * sizeof(double2));
        if (use_fp32_cont) {
            cur += static_cast<size_t>(n_pot_arrays) * align256(static_cast<size_t>(bne) * bnc * rx_stride * sizeof(float2));
        }
        cur += 4 * align256(static_cast<size_t>(bne) * bnc * l_stride * sizeof(double2));
        cur += static_cast<size_t>(n_out_arrays) * align256(static_cast<size_t>(bne) * bnc * l_stride * sizeof(double2));
        return cur;
    };

    int batch_ne = 0, batch_nc = 0;
    if (calc_arena_bytes(1, n_centers) <= budget) {
        batch_nc = n_centers;
        int lo = 1, hi = n_energies;
        while (lo < hi) {
            const int mid = (lo + hi + 1) >> 1;
            if (calc_arena_bytes(mid, batch_nc) <= budget) lo = mid;
            else hi = mid - 1;
        }
        batch_ne = lo;
    } else {
        batch_ne = 1;
        int lo = 1, hi = n_centers;
        if (calc_arena_bytes(1, 1) > budget) return -1;
        while (lo < hi) {
            const int mid = (lo + hi + 1) >> 1;
            if (calc_arena_bytes(1, mid) <= budget) lo = mid;
            else hi = mid - 1;
        }
        batch_nc = lo;
    }

    const size_t arena_bytes = calc_arena_bytes(batch_ne, batch_nc);
    char* d_arena = sess.ensure_device_arena(arena_bytes, budget);
    if (!d_arena) return -1;

    size_t cur = 0;
    double* d_e_ryd = nullptr;
    double2* d_ek_complex = nullptr;
    int *d_center_z = nullptr, *d_center_kmx = nullptr, *d_center_kplx = nullptr;
    double *d_center_rs = nullptr, *d_center_hx = nullptr, *d_center_rx = nullptr;
    int* d_lmax = nullptr;
    double2 *d_v_main = nullptr, *d_bx = nullptr, *d_vxso = nullptr;
    float2 *d_v_main_f = nullptr, *d_bx_f = nullptr, *d_vxso_f = nullptr;
    double2 *d_sbf = nullptr, *d_dsbf = nullptr, *d_shf = nullptr, *d_dshf = nullptr;
    double2 *d_out_p = nullptr, *d_out_a = nullptr;

    place_ptr(d_arena, cur, d_e_ryd, static_cast<size_t>(batch_ne) * sizeof(double));
    place_ptr(d_arena, cur, d_ek_complex, static_cast<size_t>(batch_ne) * sizeof(double2));
    place_ptr(d_arena, cur, d_center_z, static_cast<size_t>(batch_nc) * sizeof(int));
    place_ptr(d_arena, cur, d_center_rs, static_cast<size_t>(batch_nc) * sizeof(double));
    place_ptr(d_arena, cur, d_center_hx, static_cast<size_t>(batch_nc) * sizeof(double));
    place_ptr(d_arena, cur, d_center_kmx, static_cast<size_t>(batch_nc) * sizeof(int));
    place_ptr(d_arena, cur, d_center_kplx, static_cast<size_t>(batch_nc) * sizeof(int));
    place_ptr(d_arena, cur, d_center_rx, static_cast<size_t>(batch_nc) * rx_stride * sizeof(double));
    place_ptr(d_arena, cur, d_lmax, static_cast<size_t>(batch_ne) * batch_nc * sizeof(int));
    const size_t pot_bytes = static_cast<size_t>(batch_ne) * batch_nc * rx_stride * sizeof(double2);
    place_ptr(d_arena, cur, d_v_main, pot_bytes);
    if (rel_mode >= 1) place_ptr(d_arena, cur, d_bx, pot_bytes);
    if (rel_mode == 2) place_ptr(d_arena, cur, d_vxso, pot_bytes);
    if (use_fp32_cont) {
        const size_t pot_bytes_f = static_cast<size_t>(batch_ne) * batch_nc * rx_stride * sizeof(float2);
        place_ptr(d_arena, cur, d_v_main_f, pot_bytes_f);
        if (rel_mode >= 1) place_ptr(d_arena, cur, d_bx_f, pot_bytes_f);
        if (rel_mode == 2) place_ptr(d_arena, cur, d_vxso_f, pot_bytes_f);
    }
    const size_t out_bytes = static_cast<size_t>(batch_ne) * batch_nc * l_stride * sizeof(double2);
    place_ptr(d_arena, cur, d_sbf, out_bytes);
    place_ptr(d_arena, cur, d_dsbf, out_bytes);
    place_ptr(d_arena, cur, d_shf, out_bytes);
    place_ptr(d_arena, cur, d_dshf, out_bytes);
    place_ptr(d_arena, cur, d_out_p, out_bytes);
    if (rel_mode == 2) place_ptr(d_arena, cur, d_out_a, out_bytes);

    cudaStream_t stream = sess.stream;
    const double* h_v_main_src = (rel_mode == 0) ? vx : vxr;
    std::vector<double> h_e_buf(batch_ne);

    for (int c0 = 0; c0 < n_centers; c0 += batch_nc) {
        const int bc = std::min(batch_nc, n_centers - c0);
        if (!check_cuda(cudaMemcpyAsync(d_center_z, center_z + c0, static_cast<size_t>(bc) * sizeof(int), cudaMemcpyHostToDevice, stream), "cpy c_z") ||
            !check_cuda(cudaMemcpyAsync(d_center_rs, center_rs + c0, static_cast<size_t>(bc) * sizeof(double), cudaMemcpyHostToDevice, stream), "cpy c_rs") ||
            !check_cuda(cudaMemcpyAsync(d_center_hx, center_hx + c0, static_cast<size_t>(bc) * sizeof(double), cudaMemcpyHostToDevice, stream), "cpy c_hx") ||
            !check_cuda(cudaMemcpyAsync(d_center_kmx, center_kmx + c0, static_cast<size_t>(bc) * sizeof(int), cudaMemcpyHostToDevice, stream), "cpy c_kmx") ||
            !check_cuda(cudaMemcpyAsync(d_center_kplx, center_kplx + c0, static_cast<size_t>(bc) * sizeof(int), cudaMemcpyHostToDevice, stream), "cpy c_kplx") ||
            !check_cuda(cudaMemcpyAsync(d_center_rx, center_rx + static_cast<size_t>(c0) * rx_stride, static_cast<size_t>(bc) * rx_stride * sizeof(double), cudaMemcpyHostToDevice, stream), "cpy c_rx")) {
            return -1;
        }

        for (int ie0 = 0; ie0 < n_energies; ie0 += batch_ne) {
            const int bne = std::min(batch_ne, n_energies - ie0);
            for (int k = 0; k < bne; ++k) {
                const double ev = e_ryd[ie0 + k];
                h_e_buf[k] = (ev == 0.0) ? 1.0e-8 : ev;
            }
            if (!check_cuda(cudaMemcpyAsync(d_e_ryd, h_e_buf.data(), static_cast<size_t>(bne) * sizeof(double), cudaMemcpyHostToDevice, stream), "cpy e_ryd") ||
                !check_cuda(cudaMemcpyAsync(d_ek_complex, ek_complex + static_cast<size_t>(ie0) * 2, static_cast<size_t>(bne) * sizeof(double2), cudaMemcpyHostToDevice, stream), "cpy ek")) {
                return -1;
            }

            const size_t base_ia_off = static_cast<size_t>(ie0) * n_centers + c0;
            const size_t count_ia = static_cast<size_t>(bne) * bc;
            const size_t n_pot_elems = count_ia * rx_stride;
            const size_t b_pot_bytes = n_pot_elems * sizeof(double2);
            const size_t b_out_bytes = count_ia * l_stride * sizeof(double2);

            if (!check_cuda(cudaMemcpyAsync(d_lmax, lmax_ie_ia + base_ia_off, count_ia * sizeof(int), cudaMemcpyHostToDevice, stream), "cpy lmax") ||
                !check_cuda(cudaMemcpyAsync(d_v_main, h_v_main_src + base_ia_off * rx_stride * 2, b_pot_bytes, cudaMemcpyHostToDevice, stream), "cpy v_main")) {
                return -1;
            }
            if (rel_mode >= 1) {
                if (!check_cuda(cudaMemcpyAsync(d_bx, bx + base_ia_off * rx_stride * 2, b_pot_bytes, cudaMemcpyHostToDevice, stream), "cpy bx")) return -1;
            }
            if (rel_mode == 2) {
                if (!check_cuda(cudaMemcpyAsync(d_vxso, vxso + base_ia_off * rx_stride * 2, b_pot_bytes, cudaMemcpyHostToDevice, stream), "cpy vxso")) return -1;
            }

            int rc = -1;
            if (use_fp32_cont) {
                const int cast_blk = static_cast<int>((n_pot_elems + 255) / 256);
                kernel_cast_d2_to_f2<<<cast_blk, 256, 0, stream>>>(n_pot_elems, d_v_main, d_v_main_f);
                if (rel_mode >= 1) kernel_cast_d2_to_f2<<<cast_blk, 256, 0, stream>>>(n_pot_elems, d_bx, d_bx_f);
                if (rel_mode == 2) kernel_cast_d2_to_f2<<<cast_blk, 256, 0, stream>>>(n_pot_elems, d_vxso, d_vxso_f);
                if (!check_cuda(cudaGetLastError(), "kernel_cast_d2_to_f2")) return -1;

                if (rel_mode == 0) {
                    rc = launch_continuum_batch_fp32<0>(stream, bne, d_e_ryd, d_ek_complex, bc, rx_stride, alpha, beta,
                        d_center_z, d_center_rs, d_center_hx, d_center_kmx, d_center_kplx, d_center_rx,
                        d_lmax, max_lmax, d_v_main_f, d_bx_f, d_vxso_f, d_sbf, d_dsbf, d_shf, d_dshf, d_out_p, d_out_a);
                } else if (rel_mode == 1) {
                    rc = launch_continuum_batch_fp32<1>(stream, bne, d_e_ryd, d_ek_complex, bc, rx_stride, alpha, beta,
                        d_center_z, d_center_rs, d_center_hx, d_center_kmx, d_center_kplx, d_center_rx,
                        d_lmax, max_lmax, d_v_main_f, d_bx_f, d_vxso_f, d_sbf, d_dsbf, d_shf, d_dshf, d_out_p, d_out_a);
                } else {
                    rc = launch_continuum_batch_fp32<2>(stream, bne, d_e_ryd, d_ek_complex, bc, rx_stride, alpha, beta,
                        d_center_z, d_center_rs, d_center_hx, d_center_kmx, d_center_kplx, d_center_rx,
                        d_lmax, max_lmax, d_v_main_f, d_bx_f, d_vxso_f, d_sbf, d_dsbf, d_shf, d_dshf, d_out_p, d_out_a);
                }
            } else {
                if (rel_mode == 0) {
                    rc = launch_continuum_batch<0>(stream, bne, d_e_ryd, d_ek_complex, bc, rx_stride, alpha, beta,
                        d_center_z, d_center_rs, d_center_hx, d_center_kmx, d_center_kplx, d_center_rx,
                        d_lmax, max_lmax, fast_div, d_v_main, d_bx, d_vxso, d_sbf, d_dsbf, d_shf, d_dshf, d_out_p, d_out_a);
                } else if (rel_mode == 1) {
                    rc = launch_continuum_batch<1>(stream, bne, d_e_ryd, d_ek_complex, bc, rx_stride, alpha, beta,
                        d_center_z, d_center_rs, d_center_hx, d_center_kmx, d_center_kplx, d_center_rx,
                        d_lmax, max_lmax, fast_div, d_v_main, d_bx, d_vxso, d_sbf, d_dsbf, d_shf, d_dshf, d_out_p, d_out_a);
                } else {
                    rc = launch_continuum_batch<2>(stream, bne, d_e_ryd, d_ek_complex, bc, rx_stride, alpha, beta,
                        d_center_z, d_center_rs, d_center_hx, d_center_kmx, d_center_kplx, d_center_rx,
                        d_lmax, max_lmax, fast_div, d_v_main, d_bx, d_vxso, d_sbf, d_dsbf, d_shf, d_dshf, d_out_p, d_out_a);
                }
            }
            if (rc != 0) return -1;

            if (!check_cuda(cudaMemcpyAsync(out_tmat_p + base_ia_off * l_stride * 2, d_out_p, b_out_bytes, cudaMemcpyDeviceToHost, stream), "cpy out_p")) return -1;
            if (rel_mode == 2) {
                if (!check_cuda(cudaMemcpyAsync(out_tmat_a + base_ia_off * l_stride * 2, d_out_a, b_out_bytes, cudaMemcpyDeviceToHost, stream), "cpy out_a")) return -1;
            }
        }
    }

    if (!check_cuda(cudaStreamSynchronize(stream), "continuum sync")) return -1;
    return 0;
}

} // extern "C"

/* Host-side scalar HL helpers for interstitial vcon_e (1 point per energy) */
namespace {
double host_f1(double x, double wp2, double xk, double e, double eta2) {
    double yi = 1.0 / x, yi2 = yi * yi;
    double wq = std::sqrt(wp2 + kOtVxc * yi2 + 0.25 * yi2 * yi2);
    double t1 = 0.5 * (xk + yi) * (xk + yi) - e + wq;
    double t2 = 0.5 * (xk - yi) * (xk - yi) - e + wq;
    return 0.5 * std::log((t1 * t1 + eta2) / (t2 * t2 + eta2)) * yi / wq;
}
double host_f2(double x, double wp2, double xk, double e, double eta2) {
    double x2 = x * x;
    double wq = std::sqrt(wp2 + kOtVxc * x2 + 0.25 * x2 * x2);
    double t1 = 0.5 - e - wq, t2 = 0.5 * (xk - x) * (xk - x) - e - wq;
    double t3 = t2 + 2.0 * wq, t4 = 0.5 - e + wq;
    double r = ((t1 * t1 + eta2) * (t3 * t3 + eta2)) / ((t2 * t2 + eta2) * (t4 * t4 + eta2));
    return 0.5 * std::log(r) / (wq * x);
}
double host_f3(double x, double wp2, double xk, double e, double eta2) {
    double x2 = x * x;
    double wq = std::sqrt(wp2 + kOtVxc * x2 + 0.25 * x2 * x2);
    double t1 = 0.5 * (xk + x) * (xk + x) - e + wq;
    double t2 = 0.5 * (xk - x) * (xk - x) - e + wq;
    return 0.5 * std::log((t1 * t1 + eta2) / (t2 * t2 + eta2)) / (wq * x);
}
template <typename F>
double host_gauss_adapt(F&& fn, double a, double b, double eps, double wp2, double xk, double e, double eta2) {
    static constexpr double W[12] = {
        0.10122853629037626, 0.22238103445337447, 0.31370664587788729, 0.36268378337836198,
        0.02715245941175409, 0.06225352393864789, 0.09515851168249278, 0.12462897125553387,
        0.14959598881657673, 0.16915651939500254, 0.18260341504492359, 0.18945061045506850
    };
    static constexpr double X[12] = {
        0.96028985649753623, 0.79666647741362674, 0.52553240991632899, 0.18343464249564980,
        0.98940093499164993, 0.94457502307323258, 0.86563120238783174, 0.75540440835500303,
        0.61787624440264375, 0.45801677765722739, 0.28160355077925891, 0.09501250983763744
    };
    if (b == a) return 0.0;
    double gauss = 0.0, cst = 0.005 / (b - a), bb = a;
    while (true) {
        double aa = bb; bb = b;
        while (true) {
            double c1 = 0.5 * (bb + aa), c2 = 0.5 * (bb - aa), s8 = 0.0, s16 = 0.0;
            for (int i = 0; i < 4; ++i) { double u = c2 * X[i]; s8 += W[i] * (fn(c1 + u, wp2, xk, e, eta2) + fn(c1 - u, wp2, xk, e, eta2)); }
            s8 *= c2;
            for (int i = 4; i < 12; ++i) { double u = c2 * X[i]; s16 += W[i] * (fn(c1 + u, wp2, xk, e, eta2) + fn(c1 - u, wp2, xk, e, eta2)); }
            s16 *= c2;
            if (std::abs(s16 - s8) <= eps * (1.0 + std::abs(s16))) { gauss += s16; if (bb == b) return gauss; break; }
            bb = c1;
            if (1.0 + std::abs(cst * c2) == 1.0) return gauss + s16;
        }
    }
}
double host_eval_hl_real(double rsp, double eken, int nedhlp, double a_hl) {
    constexpr double eta2 = kEtaVxc * kEtaVxc;
    double ef = 1.0 / ((a_hl * rsp) * (a_hl * rsp));
    double xk = (eken < 0.0) ? 1.0 : std::sqrt(1.0 + eken / ef);
    double wp2 = 4.0 * a_hl * rsp / (3.0 * kPi);
    double xk2 = xk * xk, xkp = xk + 1.0, xkm = xk - 1.0, xkpi = 1.0 / xkp;
    double vedx = 1.5 * wp2 * (1.0 + (1.0 - xk2) / xk * 0.5 * std::log((xkp + eta2) / (xkm + eta2)));
    double vsex = 0.0, vch = 0.0;
    if (nedhlp == 0) {
        double e_hl = 0.5 * xk2;
        vsex = 0.75 * wp2 * wp2 / xk * host_gauss_adapt(host_f2, xkm, xkp, kEpsVxc, wp2, xk, e_hl, eta2);
        vch = 0.75 * wp2 * wp2 / xk * (
            host_gauss_adapt(host_f3, 0.0, xkp, kEpsVxc, wp2, xk, e_hl, eta2) +
            host_gauss_adapt(host_f1, 0.0, xkpi, kEpsVxc, wp2, xk, e_hl, eta2));
    }
    return -ef * (vedx + vsex + vch);
}
double host_eval_hl_imag(double rsp, double eken, double a_hl, double sqr3) {
    constexpr double ts2 = 729.0, t2 = 32.0;
    double ef = 1.0 / ((a_hl * rsp) * (a_hl * rsp));
    double xk = (eken < 0.0) ? 1.0 : std::sqrt(1.0 + eken / ef);
    double wp2 = 4.0 * a_hl * rsp / (3.0 * kPi);
    double wp = std::sqrt(wp2), xk2 = xk * xk, xkl = 0.0;
    if (wp2 < t2 / ts2) {
        double c1 = ts2 * wp2 / 16.0;
        double phit = std::acos(std::clamp(1.0 - c1, -1.0, 1.0)) * kOtVxc;
        xkl = 1.0 + (2.0 / 9.0) * (-1.0 + std::cos(phit) + sqr3 * std::sin(phit));
    } else {
        double q = (16.0 - ts2 * wp2) / 54.0;
        double del = (ts2 * wp2 - t2) * wp2 / 4.0;
        double srdel = std::sqrt(std::max(0.0, del));
        double v2 = -q - srdel, v1 = -q + srdel;
        xkl = 7.0 / 9.0 + kOtVxc * (std::cbrt(std::max(0.0, v1)) + std::cbrt(v2));
    }
    if (xk <= xkl) return 0.0;
    double rad_m2 = 4.0 / 9.0 - 4.0 * wp2 + (xk2 - 1.0) * (xk2 - 1.0);
    double xm2 = -2.0 * kOtVxc + std::sqrt(std::max(0.0, rad_m2));
    double denom = 2.0 * (xk2 - kOtVxc) * (xk2 - kOtVxc) * (xk2 - kOtVxc);
    double c1 = (27.0 * xk2 * wp2) / denom;
    double phit = kOtVxc * std::acos(std::clamp(1.0 - c1, -1.0, 1.0));
    double xk1 = (1.0 - std::cos(phit) + sqr3 * std::sin(phit)) * (xk2 - kOtVxc) / (3.0 * xk);
    double xk12 = xk1 * xk1;
    double an = xm2 * (xk12 * (1.0 - 3.0 * wp) + 6.0 * wp * (wp + xk * xk1));
    double ad = xk12 * (xm2 + 3.0 * wp * (xk2 - 1.0 + 2.0 * wp));
    return ef * (3.0 * kPi / 8.0 * (wp * wp * wp) / xk * std::log(an / ad));
}
} // namespace

extern "C" {

int phagen_gpu_vxc_llmesh_vrel_continuum(
    int rel_mode,
    int n_species,
    const double* sp_rad,
    int n_envs,
    const int* env_sp,
    const int* env_z,
    const int* env_kmax_max,
    const double* vcoul_env,
    const double* rs_vxc_env,
    int irho,
    int imvhl,
    int nedhlp,
    double gamma_val,
    double vcons,
    double eftr,
    double rsint,
    int n_centers,
    const int* center_sp,
    const int* center_env,
    const int* center_z,
    const int* kmax_hs,
    const double* rs_mt,
    const int* kmx_ll,
    const int* kplx_ll,
    const double* hx_ll,
    int rx_stride,
    double alpha,
    double beta,
    int n_energies,
    const double* e_ryd,
    const int* lmax_ie_ia,
    int max_lmax,
    int need_abs_pot,
    double* out_ev_re,
    double* out_ek_complex,
    double* out_tmat_p,
    double* out_tmat_a,
    double* out_abs_rx,
    double* out_abs_v_main,
    double* out_abs_bx,
    double* out_abs_vxso,
    size_t vram_limit_bytes,
    int precision_mode) {
    if (n_energies == 0 || n_centers == 0 || max_lmax < 0) return 0;
    const int eff_prec = resolve_precision_mode(precision_mode);
    if (eff_prec < 0) return -1;
    if (n_species <= 0 || n_envs <= 0 || n_energies < 0 || n_centers < 0 || rx_stride <= 0 ||
        rel_mode < 0 || rel_mode > 2 ||
        !sp_rad || !env_sp || !env_z || !env_kmax_max || !vcoul_env ||
        (irho != 0 && !rs_vxc_env) ||
        !center_sp || !center_env || !center_z || !kmax_hs || !rs_mt ||
        !kmx_ll || !kplx_ll || !hx_ll || !e_ryd || !lmax_ie_ia ||
        !out_ev_re || !out_ek_complex || !out_tmat_p) {
        return -1;
    }
    if (rel_mode == 2 && !out_tmat_a) return -1;
    for (int ia = 0; ia < n_centers; ++ia) {
        if (kmx_ll[ia] > rx_stride || kplx_ll[ia] < 3 || kplx_ll[ia] + 3 >= kmx_ll[ia]) {
            return -1;
        }
    }

    GpuSession& sess = gpu_session();
    std::lock_guard<std::mutex> lk(sess.mtx);
    if (!sess.ensure_stream()) return -1;
    size_t budget = 0;
    if (!sess.query_budget(vram_limit_bytes, budget)) return -1;
    sess.device_ok = true;

    const double a_hl = std::pow(4.0 / (9.0 * kPi), kOtVxc);
    const double sqr3 = static_cast<double>(std::sqrt(3.0f));
    const bool has_fast_fp64 = (phagen_gpu_has_fast_fp64() == 1);
    const bool use_vxc_compact = (phagen_vxc_compact_enabled() != 0);
    const bool use_fp64_vxc = (eff_prec == PHAGEN_PRECISION_DOUBLE) ||
                              (eff_prec == PHAGEN_PRECISION_MIXED && static_cast<size_t>(n_energies) * n_envs <= 16);
    const bool use_fp32_pipe = (eff_prec == PHAGEN_PRECISION_SINGLE);
    const bool fast_div = (eff_prec != PHAGEN_PRECISION_DOUBLE);
    const bool use_vxc_cheb = (irho != 0) && (nedhlp == 0) &&
                              (phagen_vxc_cheb_should_use(n_envs) != 0) &&
                              ((eff_prec != PHAGEN_PRECISION_SINGLE) ||
                               (use_vxc_compact && static_cast<size_t>(n_energies) * n_envs >= 1500));
    const double cheb_umin = std::log(kVxcChebRsMin);
    const double cheb_umax = std::log(kVxcChebRsMax);
    const double cheb_h = (cheb_umax - cheb_umin) / static_cast<double>(kVxcChebPanels);
    const double cheb_inv_h = 1.0 / cheb_h;

    // Compute interstitial ev_re and ek_complex on host
    std::vector<double> h_eken(n_energies), h_e_safe(n_energies);
    for (int ie = 0; ie < n_energies; ++ie) {
        const double e_val = e_ryd[ie];
        h_e_safe[ie] = (e_val == 0.0) ? 1.0e-8 : e_val;
        const double eken = e_val - eftr;
        h_eken[ie] = eken;
        double re_int = 0.0, im_int = 0.0;
        if (irho != 0) {
            re_int = host_eval_hl_real(rsint, eken, nedhlp, a_hl);
            if (imvhl != 0) im_int = host_eval_hl_imag(rsint, eken, a_hl, sqr3);
        }
        // std::complex sqrt(ev_e)
        const double vr = e_val - (vcons + re_int);
        const double vi = -(im_int + gamma_val);
        out_ev_re[ie] = vr;
        const double r = std::hypot(vr, vi);
        double xr = 0.0, xi = 0.0;
        if (r > 0.0) {
            if (vr >= 0.0) {
                xr = std::sqrt(0.5 * (r + vr));
                xi = 0.5 * vi / xr;
            } else {
                xi = std::sqrt(0.5 * (r - vr));
                if (vi < 0.0) xi = -xi;
                xr = 0.5 * vi / xi;
            }
        }
        out_ek_complex[2 * ie + 0] = xr;
        out_ek_complex[2 * ie + 1] = xi;
    }

    std::vector<int> h_sp_ref_env(n_species, -1);
    for (int e = 0; e < n_envs; ++e) {
        if (h_sp_ref_env[env_sp[e]] < 0) h_sp_ref_env[env_sp[e]] = e;
    }

    const int l_stride = max_lmax + 1;
    const int n_pot_arrays = (rel_mode == 0) ? 1 : ((rel_mode == 1) ? 2 : 3);
    const int n_out_arrays = (rel_mode == 2) ? 2 : 1;
    const int kmx0 = kmx_ll[0];

    // Static device allocations (resident across energy batches)
    const size_t sz_static =
        align256(static_cast<size_t>(n_species) * 441 * sizeof(double)) +               // sp_rad
        align256(static_cast<size_t>(n_species) * sizeof(int)) +                         // sp_ref_env
        align256(static_cast<size_t>(n_envs) * sizeof(int)) * 3 +                        // env_sp, env_z, env_kmax_max
        align256(static_cast<size_t>(n_envs) * 441 * sizeof(double)) * (irho != 0 ? 2 : 1) + // vcoul_env (+ rs_vxc_env)
        align256(static_cast<size_t>(n_centers) * sizeof(int)) * 6 +                     // center_sp, center_env, center_z, kmax_hs, kmx_ll, kplx_ll
        align256(static_cast<size_t>(n_centers) * sizeof(double)) * 2 +                  // rs_mt, hx_ll
        align256(static_cast<size_t>(n_centers) * rx_stride * sizeof(double)) +          // rx_all
        align256(static_cast<size_t>(n_energies) * n_centers * sizeof(int));             // lmax_ie_ia

    auto calc_dyn_bytes = [&](int bne) -> size_t {
        size_t cur = sz_static;
        cur += align256(static_cast<size_t>(bne) * sizeof(double)) * 2;                  // e_ryd, eken
        cur += align256(static_cast<size_t>(bne) * sizeof(double2));                     // ek_complex
        if (irho != 0) {
            cur += align256(static_cast<size_t>(bne) * n_species * 441 * sizeof(double)) * 2; // ref_re, ref_im
        }
        if (use_vxc_cheb) {
            cur += align256(static_cast<size_t>(bne) * kVxcChebPanels * kVxcChebNodes * sizeof(double));
            cur += align256(static_cast<size_t>(bne) * kVxcChebPanels * sizeof(unsigned char));
            cur += align256(static_cast<size_t>(bne) * kVxcChebMaxRefine * kVxcChebSub * kVxcChebNodes * sizeof(double));
            cur += align256(static_cast<size_t>(bne) * kVxcChebMaxRefine * kVxcChebSub * sizeof(unsigned char));
        }
        constexpr size_t kVxcHostOffloadCap = 65536;
        const bool alloc_compact = (irho != 0) && (!use_fp64_vxc || (use_vxc_cheb && use_vxc_compact));
        if (alloc_compact) {
            const size_t max_pts = static_cast<size_t>(bne) * n_envs * 441;
            const size_t n_bins = static_cast<size_t>(bne) * 256;
            cur += align256(n_bins * sizeof(int)) * 2;
            cur += align256((n_bins + 1) * sizeof(int));
            cur += align256(sizeof(int));
            cur += align256(max_pts * sizeof(int)) * (use_fp32_pipe ? 1 : 2);
            if (!has_fast_fp64 && !use_fp32_pipe && use_vxc_compact) {
                cur += align256(std::min(max_pts, kVxcHostOffloadCap) * sizeof(double2));
            }
        }
        cur += align256(static_cast<size_t>(bne) * n_envs * 442 * sizeof(double2));      // ztmp_batch
        const size_t elem_sz = use_fp32_pipe ? sizeof(float2) : sizeof(double2);
        cur += static_cast<size_t>(n_pot_arrays) * align256(static_cast<size_t>(bne) * n_centers * rx_stride * elem_sz);
        if (use_fp32_pipe && need_abs_pot) {
            cur += static_cast<size_t>(n_pot_arrays) * align256(static_cast<size_t>(bne) * kmx0 * sizeof(double2));
        }
        cur += 4 * align256(static_cast<size_t>(bne) * n_centers * l_stride * sizeof(double2));
        cur += static_cast<size_t>(n_out_arrays) * align256(static_cast<size_t>(bne) * n_centers * l_stride * sizeof(double2));
        return cur;
    };

    if (calc_dyn_bytes(1) > budget) return -1;
    int lo = 1, hi = n_energies;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (calc_dyn_bytes(mid) <= budget) lo = mid;
        else hi = mid - 1;
    }
    const int batch_ne = lo;
    const size_t arena_bytes = calc_dyn_bytes(batch_ne);
    char* d_arena = sess.ensure_device_arena(arena_bytes, budget);
    if (!d_arena) return -1;

    size_t cur = 0;
    double *d_sp_rad = nullptr, *d_vcoul = nullptr, *d_rsv = nullptr;
    double *d_rs_mt = nullptr, *d_hx_ll = nullptr, *d_rx_all = nullptr;
    double *d_e_ryd = nullptr, *d_eken = nullptr, *d_ref_re = nullptr, *d_ref_im = nullptr;
    int *d_sp_ref_env = nullptr, *d_env_sp = nullptr, *d_env_z = nullptr, *d_env_km = nullptr;
    int *d_c_sp = nullptr, *d_c_env = nullptr, *d_c_z = nullptr, *d_kmax_hs = nullptr;
    int *d_kmx_ll = nullptr, *d_kplx_ll = nullptr, *d_lmax_all = nullptr;
    double2 *d_ek = nullptr, *d_ztmp = nullptr;
    double2 *d_v_main = nullptr, *d_bx = nullptr, *d_vxso = nullptr;
    float2 *d_v_main_f = nullptr, *d_bx_f = nullptr, *d_vxso_f = nullptr;
    double2 *d_abs_v = nullptr, *d_abs_bx = nullptr, *d_abs_vxso = nullptr;
    double2 *d_sbf = nullptr, *d_dsbf = nullptr, *d_shf = nullptr, *d_dshf = nullptr;
    double2 *d_out_p = nullptr, *d_out_a = nullptr;
    int *d_bin_counts = nullptr, *d_bin_offsets = nullptr, *d_bin_cursor = nullptr;
    int *d_fp64_count = nullptr, *d_miss_tasks = nullptr, *d_fp64_tasks = nullptr;
    double2 *d_miss_vals = nullptr;
    double *d_cheb_c = nullptr, *d_cheb_fc = nullptr;
    unsigned char *d_cheb_ok = nullptr, *d_cheb_fok = nullptr;

    place_ptr(d_arena, cur, d_sp_rad, static_cast<size_t>(n_species) * 441 * sizeof(double));
    place_ptr(d_arena, cur, d_sp_ref_env, static_cast<size_t>(n_species) * sizeof(int));
    place_ptr(d_arena, cur, d_env_sp, static_cast<size_t>(n_envs) * sizeof(int));
    place_ptr(d_arena, cur, d_env_z, static_cast<size_t>(n_envs) * sizeof(int));
    place_ptr(d_arena, cur, d_env_km, static_cast<size_t>(n_envs) * sizeof(int));
    place_ptr(d_arena, cur, d_vcoul, static_cast<size_t>(n_envs) * 441 * sizeof(double));
    if (irho != 0) place_ptr(d_arena, cur, d_rsv, static_cast<size_t>(n_envs) * 441 * sizeof(double));
    place_ptr(d_arena, cur, d_c_sp, static_cast<size_t>(n_centers) * sizeof(int));
    place_ptr(d_arena, cur, d_c_env, static_cast<size_t>(n_centers) * sizeof(int));
    place_ptr(d_arena, cur, d_c_z, static_cast<size_t>(n_centers) * sizeof(int));
    place_ptr(d_arena, cur, d_kmax_hs, static_cast<size_t>(n_centers) * sizeof(int));
    place_ptr(d_arena, cur, d_kmx_ll, static_cast<size_t>(n_centers) * sizeof(int));
    place_ptr(d_arena, cur, d_kplx_ll, static_cast<size_t>(n_centers) * sizeof(int));
    place_ptr(d_arena, cur, d_rs_mt, static_cast<size_t>(n_centers) * sizeof(double));
    place_ptr(d_arena, cur, d_hx_ll, static_cast<size_t>(n_centers) * sizeof(double));
    place_ptr(d_arena, cur, d_rx_all, static_cast<size_t>(n_centers) * rx_stride * sizeof(double));
    place_ptr(d_arena, cur, d_lmax_all, static_cast<size_t>(n_energies) * n_centers * sizeof(int));

    place_ptr(d_arena, cur, d_e_ryd, static_cast<size_t>(batch_ne) * sizeof(double));
    place_ptr(d_arena, cur, d_eken, static_cast<size_t>(batch_ne) * sizeof(double));
    place_ptr(d_arena, cur, d_ek, static_cast<size_t>(batch_ne) * sizeof(double2));
    if (irho != 0) {
        place_ptr(d_arena, cur, d_ref_re, static_cast<size_t>(batch_ne) * n_species * 441 * sizeof(double));
        place_ptr(d_arena, cur, d_ref_im, static_cast<size_t>(batch_ne) * n_species * 441 * sizeof(double));
    }
    if (use_vxc_cheb) {
        place_ptr(d_arena, cur, d_cheb_c, static_cast<size_t>(batch_ne) * kVxcChebPanels * kVxcChebNodes * sizeof(double));
        place_ptr(d_arena, cur, d_cheb_ok, static_cast<size_t>(batch_ne) * kVxcChebPanels * sizeof(unsigned char));
        place_ptr(d_arena, cur, d_cheb_fc, static_cast<size_t>(batch_ne) * kVxcChebMaxRefine * kVxcChebSub * kVxcChebNodes * sizeof(double));
        place_ptr(d_arena, cur, d_cheb_fok, static_cast<size_t>(batch_ne) * kVxcChebMaxRefine * kVxcChebSub * sizeof(unsigned char));
    }
    constexpr size_t kVxcHostOffloadCap = 65536;
    const bool alloc_compact = (irho != 0) && (!use_fp64_vxc || (use_vxc_cheb && use_vxc_compact));
    if (alloc_compact) {
        const size_t max_pts = static_cast<size_t>(batch_ne) * n_envs * 441;
        const size_t n_bins = static_cast<size_t>(batch_ne) * 256;
        place_ptr(d_arena, cur, d_bin_counts, n_bins * sizeof(int));
        place_ptr(d_arena, cur, d_bin_cursor, n_bins * sizeof(int));
        place_ptr(d_arena, cur, d_bin_offsets, (n_bins + 1) * sizeof(int));
        place_ptr(d_arena, cur, d_fp64_count, sizeof(int));
        place_ptr(d_arena, cur, d_miss_tasks, max_pts * sizeof(int));
        if (!use_fp32_pipe) {
            place_ptr(d_arena, cur, d_fp64_tasks, max_pts * sizeof(int));
        }
        if (!has_fast_fp64 && !use_fp32_pipe && use_vxc_compact) {
            place_ptr(d_arena, cur, d_miss_vals, std::min(max_pts, kVxcHostOffloadCap) * sizeof(double2));
        }
    }
    place_ptr(d_arena, cur, d_ztmp, static_cast<size_t>(batch_ne) * n_envs * 442 * sizeof(double2));
    if (use_fp32_pipe) {
        const size_t pot_bytes_f = static_cast<size_t>(batch_ne) * n_centers * rx_stride * sizeof(float2);
        place_ptr(d_arena, cur, d_v_main_f, pot_bytes_f);
        if (rel_mode >= 1) place_ptr(d_arena, cur, d_bx_f, pot_bytes_f);
        if (rel_mode == 2) place_ptr(d_arena, cur, d_vxso_f, pot_bytes_f);
        if (need_abs_pot) {
            const size_t abs_bytes = static_cast<size_t>(batch_ne) * kmx0 * sizeof(double2);
            place_ptr(d_arena, cur, d_abs_v, abs_bytes);
            if (rel_mode >= 1) place_ptr(d_arena, cur, d_abs_bx, abs_bytes);
            if (rel_mode == 2) place_ptr(d_arena, cur, d_abs_vxso, abs_bytes);
        }
    } else {
        const size_t pot_bytes = static_cast<size_t>(batch_ne) * n_centers * rx_stride * sizeof(double2);
        place_ptr(d_arena, cur, d_v_main, pot_bytes);
        if (rel_mode >= 1) place_ptr(d_arena, cur, d_bx, pot_bytes);
        if (rel_mode == 2) place_ptr(d_arena, cur, d_vxso, pot_bytes);
    }
    const size_t out_bytes = static_cast<size_t>(batch_ne) * n_centers * l_stride * sizeof(double2);
    place_ptr(d_arena, cur, d_sbf, out_bytes);
    place_ptr(d_arena, cur, d_dsbf, out_bytes);
    place_ptr(d_arena, cur, d_shf, out_bytes);
    place_ptr(d_arena, cur, d_dshf, out_bytes);
    place_ptr(d_arena, cur, d_out_p, out_bytes);
    if (rel_mode == 2) place_ptr(d_arena, cur, d_out_a, out_bytes);

    cudaStream_t stream = sess.stream;
    if (!check_cuda(cudaMemcpyAsync(d_sp_rad, sp_rad, static_cast<size_t>(n_species) * 441 * sizeof(double), cudaMemcpyHostToDevice, stream), "cpy sp_rad") ||
        !check_cuda(cudaMemcpyAsync(d_sp_ref_env, h_sp_ref_env.data(), static_cast<size_t>(n_species) * sizeof(int), cudaMemcpyHostToDevice, stream), "cpy sp_ref") ||
        !check_cuda(cudaMemcpyAsync(d_env_sp, env_sp, static_cast<size_t>(n_envs) * sizeof(int), cudaMemcpyHostToDevice, stream), "cpy env_sp") ||
        !check_cuda(cudaMemcpyAsync(d_env_z, env_z, static_cast<size_t>(n_envs) * sizeof(int), cudaMemcpyHostToDevice, stream), "cpy env_z") ||
        !check_cuda(cudaMemcpyAsync(d_env_km, env_kmax_max, static_cast<size_t>(n_envs) * sizeof(int), cudaMemcpyHostToDevice, stream), "cpy env_km") ||
        !check_cuda(cudaMemcpyAsync(d_vcoul, vcoul_env, static_cast<size_t>(n_envs) * 441 * sizeof(double), cudaMemcpyHostToDevice, stream), "cpy vcoul") ||
        !check_cuda(cudaMemcpyAsync(d_c_sp, center_sp, static_cast<size_t>(n_centers) * sizeof(int), cudaMemcpyHostToDevice, stream), "cpy c_sp") ||
        !check_cuda(cudaMemcpyAsync(d_c_env, center_env, static_cast<size_t>(n_centers) * sizeof(int), cudaMemcpyHostToDevice, stream), "cpy c_env") ||
        !check_cuda(cudaMemcpyAsync(d_c_z, center_z, static_cast<size_t>(n_centers) * sizeof(int), cudaMemcpyHostToDevice, stream), "cpy c_z") ||
        !check_cuda(cudaMemcpyAsync(d_kmax_hs, kmax_hs, static_cast<size_t>(n_centers) * sizeof(int), cudaMemcpyHostToDevice, stream), "cpy km_hs") ||
        !check_cuda(cudaMemcpyAsync(d_kmx_ll, kmx_ll, static_cast<size_t>(n_centers) * sizeof(int), cudaMemcpyHostToDevice, stream), "cpy kmx_ll") ||
        !check_cuda(cudaMemcpyAsync(d_kplx_ll, kplx_ll, static_cast<size_t>(n_centers) * sizeof(int), cudaMemcpyHostToDevice, stream), "cpy kplx_ll") ||
        !check_cuda(cudaMemcpyAsync(d_rs_mt, rs_mt, static_cast<size_t>(n_centers) * sizeof(double), cudaMemcpyHostToDevice, stream), "cpy rs_mt") ||
        !check_cuda(cudaMemcpyAsync(d_hx_ll, hx_ll, static_cast<size_t>(n_centers) * sizeof(double), cudaMemcpyHostToDevice, stream), "cpy hx_ll") ||
        !check_cuda(cudaMemcpyAsync(d_lmax_all, lmax_ie_ia, static_cast<size_t>(n_energies) * n_centers * sizeof(int), cudaMemcpyHostToDevice, stream), "cpy lmax")) {
        return -1;
    }
    if (irho != 0) {
        if (!check_cuda(cudaMemcpyAsync(d_rsv, rs_vxc_env, static_cast<size_t>(n_envs) * 441 * sizeof(double), cudaMemcpyHostToDevice, stream), "cpy rsv")) {
            return -1;
        }
    }

    // 1. Log-linear radial mesh on GPU
    const bool prof_gpu = env_is_true_gpu("MSSPEC_PHAGEN_PROFILE");
    auto pnow = []() { return std::chrono::steady_clock::now(); };
    auto pms = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    double ms_ll = 0.0, ms_vxc = 0.0, ms_vrel = 0.0, ms_cont = 0.0, ms_d2h = 0.0;
    auto tp0 = pnow();
    const size_t total_rx = static_cast<size_t>(n_centers) * rx_stride;
    const int ll_blocks = static_cast<int>((total_rx + 255) / 256);
    kernel_llmesh<<<ll_blocks, 256, 0, stream>>>(
        n_centers, rx_stride, alpha, beta, d_c_z, d_rs_mt, d_kmx_ll, d_kplx_ll, d_hx_ll, d_rx_all);
    if (!check_cuda(cudaGetLastError(), "kernel_llmesh")) return -1;
    if (prof_gpu) { cudaStreamSynchronize(stream); ms_ll += pms(tp0, pnow()); }

    if (need_abs_pot && out_abs_rx) {
        if (!check_cuda(cudaMemcpyAsync(out_abs_rx, d_rx_all, static_cast<size_t>(kmx0) * sizeof(double), cudaMemcpyDeviceToHost, stream), "cpy abs_rx")) {
            return -1;
        }
    }

    std::vector<double> h_ref_re, h_ref_im;
    std::vector<double> h_cheb_c, h_cheb_fc;
    std::vector<unsigned char> h_cheb_ok, h_cheb_fok;

    // 2. Energy-batched vxc -> vrel -> continuum
    for (int ie0 = 0; ie0 < n_energies; ie0 += batch_ne) {
        const int bne = std::min(batch_ne, n_energies - ie0);
        if (!check_cuda(cudaMemcpyAsync(d_e_ryd, h_e_safe.data() + ie0, static_cast<size_t>(bne) * sizeof(double), cudaMemcpyHostToDevice, stream), "cpy e_safe") ||
            !check_cuda(cudaMemcpyAsync(d_eken, h_eken.data() + ie0, static_cast<size_t>(bne) * sizeof(double), cudaMemcpyHostToDevice, stream), "cpy eken") ||
            !check_cuda(cudaMemcpyAsync(d_ek, out_ek_complex + static_cast<size_t>(ie0) * 2, static_cast<size_t>(bne) * sizeof(double2), cudaMemcpyHostToDevice, stream), "cpy ek")) {
            return -1;
        }

        if (prof_gpu) { cudaStreamSynchronize(stream); tp0 = pnow(); }
        if (use_vxc_cheb) {
            const size_t c_elems = static_cast<size_t>(bne) * kVxcChebPanels * kVxcChebNodes;
            const size_t ok_elems = static_cast<size_t>(bne) * kVxcChebPanels;
            const size_t fc_elems = static_cast<size_t>(bne) * kVxcChebMaxRefine * kVxcChebSub * kVxcChebNodes;
            const size_t fok_elems = static_cast<size_t>(bne) * kVxcChebMaxRefine * kVxcChebSub;
            h_cheb_c.resize(c_elems);
            h_cheb_ok.resize(ok_elems);
            h_cheb_fc.resize(fc_elems);
            h_cheb_fok.assign(fok_elems, 0);
            for (int sb = 0; sb < bne; ++sb) {
                phagen_build_hl_cheb_table(
                    kVxcChebRsMin, kVxcChebRsMax, h_eken[ie0 + sb], a_hl,
                    h_cheb_c.data() + static_cast<size_t>(sb) * kVxcChebPanels * kVxcChebNodes,
                    h_cheb_ok.data() + static_cast<size_t>(sb) * kVxcChebPanels,
                    h_cheb_fc.data() + static_cast<size_t>(sb) * kVxcChebMaxRefine * kVxcChebSub * kVxcChebNodes,
                    h_cheb_fok.data() + static_cast<size_t>(sb) * kVxcChebMaxRefine * kVxcChebSub);
            }
            if (!check_cuda(cudaMemcpyAsync(d_cheb_c, h_cheb_c.data(), c_elems * sizeof(double), cudaMemcpyHostToDevice, stream), "cpy cheb_c") ||
                !check_cuda(cudaMemcpyAsync(d_cheb_ok, h_cheb_ok.data(), ok_elems * sizeof(unsigned char), cudaMemcpyHostToDevice, stream), "cpy cheb_ok") ||
                !check_cuda(cudaMemcpyAsync(d_cheb_fc, h_cheb_fc.data(), fc_elems * sizeof(double), cudaMemcpyHostToDevice, stream), "cpy cheb_fc") ||
                !check_cuda(cudaMemcpyAsync(d_cheb_fok, h_cheb_fok.data(), fok_elems * sizeof(unsigned char), cudaMemcpyHostToDevice, stream), "cpy cheb_fok")) {
                return -1;
            }
        }
        if (irho != 0) {
            if (!use_fp32_pipe && bne * n_species <= 4) {
                // Avoid GPU 1:64 FP64 stall on ref_vxc (<= 1,764 points, < 1 ms in single-thread host C++)
                const size_t ref_elems = static_cast<size_t>(bne) * n_species * 441;
                h_ref_re.assign(ref_elems, 0.0);
                if (imvhl != 0) h_ref_im.assign(ref_elems, 0.0);
                for (int sb = 0; sb < bne; ++sb) {
                    const double eken = h_eken[ie0 + sb];
                    for (int s = 0; s < n_species; ++s) {
                        const int ref_e = h_sp_ref_env[s];
                        if (ref_e < 0) continue;
                        const int km = env_kmax_max[ref_e];
                        const double* rsv = rs_vxc_env + static_cast<size_t>(ref_e) * 441;
                        const size_t out_off = (static_cast<size_t>(sb) * n_species + s) * 441;
                        for (int k = 1; k <= km; ++k) {
                            const double rsp = rsv[k];
                            h_ref_re[out_off + k] = host_eval_hl_real(rsp, eken, nedhlp, a_hl);
                            if (imvhl != 0) h_ref_im[out_off + k] = host_eval_hl_imag(rsp, eken, a_hl, sqr3);
                        }
                    }
                }
                if (!check_cuda(cudaMemcpyAsync(d_ref_re, h_ref_re.data(), ref_elems * sizeof(double), cudaMemcpyHostToDevice, stream), "cpy h_ref_re")) {
                    return -1;
                }
                if (imvhl != 0) {
                    if (!check_cuda(cudaMemcpyAsync(d_ref_im, h_ref_im.data(), ref_elems * sizeof(double), cudaMemcpyHostToDevice, stream), "cpy h_ref_im")) {
                        return -1;
                    }
                }
            } else {
                kernel_vxc_ref<<<bne * n_species, 256, 0, stream>>>(
                    bne, n_species, d_sp_ref_env, d_env_km, d_rsv, d_eken,
                    imvhl, nedhlp, eff_prec, a_hl, sqr3, d_ref_re, d_ref_im);
                if (!check_cuda(cudaGetLastError(), "kernel_vxc_ref")) return -1;
            }
        }

        const bool use_direct_vxc = (irho == 0) ||
                                    (use_fp64_vxc && (!use_vxc_cheb || !use_vxc_compact)) ||
                                    (use_fp32_pipe && !use_vxc_cheb && static_cast<size_t>(bne) * n_envs <= 64);
        if (use_direct_vxc) {
            const int direct_prec = use_fp64_vxc ? PHAGEN_PRECISION_DOUBLE : eff_prec;
            kernel_vxc<<<bne * n_envs, 256, 0, stream>>>(
                bne, n_envs, n_species, d_env_sp, d_env_z, d_env_km, d_sp_ref_env,
                d_sp_rad, d_vcoul, d_rsv, d_ref_re, d_ref_im, d_eken,
                d_cheb_c, d_cheb_ok, d_cheb_fc, d_cheb_fok, cheb_umin, cheb_umax, cheb_inv_h,
                irho, imvhl, nedhlp, gamma_val, direct_prec, a_hl, sqr3, d_ztmp);
            if (!check_cuda(cudaGetLastError(), "kernel_vxc")) return -1;
        } else {
            const int collect_prec = use_fp64_vxc ? PHAGEN_PRECISION_DOUBLE : eff_prec;
            const int n_bins = bne * 256;
            if (!check_cuda(cudaMemsetAsync(d_bin_counts, 0, static_cast<size_t>(n_bins) * sizeof(int), stream), "zero bin_counts")) {
                return -1;
            }
            kernel_vxc_collect_count<<<bne * n_envs, 256, 0, stream>>>(
                bne, n_envs, n_species, d_env_sp, d_env_z, d_env_km, d_sp_ref_env,
                d_sp_rad, d_vcoul, d_rsv, d_ref_re, d_ref_im, d_eken,
                d_cheb_c, d_cheb_ok, d_cheb_fc, d_cheb_fok, cheb_umin, cheb_umax, cheb_inv_h,
                imvhl, gamma_val, collect_prec, a_hl, sqr3,
                d_ztmp, d_bin_counts);
            if (!check_cuda(cudaGetLastError(), "kernel_vxc_collect_count")) return -1;

            kernel_vxc_prefix_sum<<<1, 1, 0, stream>>>(
                n_bins, d_bin_counts, d_bin_offsets, d_bin_cursor, d_fp64_count);
            if (!check_cuda(cudaGetLastError(), "kernel_vxc_prefix_sum")) return -1;

            int h_total_misses = 0;
            if (!check_cuda(cudaMemcpyAsync(&h_total_misses, d_bin_offsets + n_bins, sizeof(int), cudaMemcpyDeviceToHost, stream), "cpy miss_cnt") ||
                !check_cuda(cudaStreamSynchronize(stream), "sync miss_cnt")) {
                return -1;
            }
            if (h_total_misses > 0) {
                kernel_vxc_scatter<<<bne * n_envs, 256, 0, stream>>>(
                    bne, n_envs, n_species, d_env_sp, d_env_km, d_sp_ref_env,
                    d_rsv, d_cheb_ok, d_cheb_fok, cheb_umin, cheb_umax, cheb_inv_h, d_bin_cursor, d_miss_tasks);
                if (!check_cuda(cudaGetLastError(), "kernel_vxc_scatter")) return -1;

                auto run_host_fp64_offload = [&](int cnt, const int* d_tasks_ptr) -> bool {
                    const int chunk_cap = static_cast<int>(kVxcHostOffloadCap);
                    const int buf_len = std::min(cnt, chunk_cap);
                    std::vector<int> h_tasks(buf_len);
                    std::vector<double> h_vals(static_cast<size_t>(buf_len) * 2);
                    for (int off = 0; off < cnt; off += chunk_cap) {
                        const int cur = std::min(chunk_cap, cnt - off);
                        if (!check_cuda(cudaMemcpyAsync(h_tasks.data(), d_tasks_ptr + off, static_cast<size_t>(cur) * sizeof(int), cudaMemcpyDeviceToHost, stream), "cpy miss_tasks") ||
                            !check_cuda(cudaStreamSynchronize(stream), "sync miss_tasks")) {
                            return false;
                        }
                        phagen_host_eval_vxc_misses(
                            cur, n_envs, h_tasks.data(), env_sp, sp_rad, vcoul_env, rs_vxc_env,
                            h_eken.data() + ie0, imvhl, nedhlp, gamma_val, a_hl, sqr3, h_vals.data());
                        if (!check_cuda(cudaMemcpyAsync(d_miss_vals, h_vals.data(), static_cast<size_t>(cur) * sizeof(double2), cudaMemcpyHostToDevice, stream), "cpy miss_vals")) {
                            return false;
                        }
                        const int sblk = (cur + 255) / 256;
                        kernel_vxc_scatter_vals<<<sblk, 256, 0, stream>>>(cur, d_tasks_ptr + off, d_miss_vals, d_ztmp);
                        if (!check_cuda(cudaGetLastError(), "kernel_vxc_scatter_vals")) return false;
                    }
                    return true;
                };

                if (use_fp64_vxc) {
                    if (!has_fast_fp64 && use_vxc_compact && d_miss_vals &&
                        h_total_misses >= 256) {
                        if (!run_host_fp64_offload(h_total_misses, d_miss_tasks)) return -1;
                    } else {
                        const int f64_blk = (h_total_misses + 63) / 64;
                        kernel_vxc_eval_fp64<<<f64_blk, 64, 0, stream>>>(
                            h_total_misses, n_envs, d_miss_tasks, d_env_sp, d_sp_rad, d_vcoul, d_rsv, d_eken,
                            imvhl, nedhlp, gamma_val, a_hl, sqr3, d_ztmp);
                        if (!check_cuda(cudaGetLastError(), "kernel_vxc_eval_fp64_direct")) return -1;
                    }
                } else {
                    const int eval_blk = (h_total_misses + 63) / 64;
                    if (use_fp32_pipe) {
                        kernel_vxc_eval_fp32<false><<<eval_blk, 64, 0, stream>>>(
                            h_total_misses, n_envs, d_miss_tasks, d_env_sp, d_sp_rad, d_vcoul, d_rsv, d_eken,
                            imvhl, nedhlp, gamma_val, a_hl, d_ztmp, d_fp64_count, d_fp64_tasks);
                        if (!check_cuda(cudaGetLastError(), "kernel_vxc_eval_fp32_unguarded")) return -1;
                    } else {
                        kernel_vxc_eval_fp32<true><<<eval_blk, 64, 0, stream>>>(
                            h_total_misses, n_envs, d_miss_tasks, d_env_sp, d_sp_rad, d_vcoul, d_rsv, d_eken,
                            imvhl, nedhlp, gamma_val, a_hl, d_ztmp, d_fp64_count, d_fp64_tasks);
                        if (!check_cuda(cudaGetLastError(), "kernel_vxc_eval_fp32")) return -1;

                        int h_fp64_cnt = 0;
                        if (!check_cuda(cudaMemcpyAsync(&h_fp64_cnt, d_fp64_count, sizeof(int), cudaMemcpyDeviceToHost, stream), "cpy fp64_cnt") ||
                            !check_cuda(cudaStreamSynchronize(stream), "sync fp64_cnt")) {
                            return -1;
                        }
                        if (h_fp64_cnt > 0) {
                            if (!has_fast_fp64 && use_vxc_compact && d_miss_vals &&
                                h_fp64_cnt >= 2048) {
                                if (!run_host_fp64_offload(h_fp64_cnt, d_fp64_tasks)) return -1;
                            } else {
                                const int f64_blk = (h_fp64_cnt + 63) / 64;
                                kernel_vxc_eval_fp64<<<f64_blk, 64, 0, stream>>>(
                                    h_fp64_cnt, n_envs, d_fp64_tasks, d_env_sp, d_sp_rad, d_vcoul, d_rsv, d_eken,
                                    imvhl, nedhlp, gamma_val, a_hl, sqr3, d_ztmp);
                                if (!check_cuda(cudaGetLastError(), "kernel_vxc_eval_fp64")) return -1;
                            }
                        }
                    }
                }
            }
        }
        if (prof_gpu) { cudaStreamSynchronize(stream); ms_vxc += pms(tp0, pnow()); tp0 = pnow(); }

        const int vrel_blocks = bne * n_centers;
        if (use_fp32_pipe) {
            if (rel_mode == 0) {
                kernel_vrel_fp32<0><<<vrel_blocks, 256, 0, stream>>>(
                    bne, n_envs, n_centers, rx_stride, d_e_ryd, d_c_sp, d_c_env, d_kmax_hs, d_kmx_ll,
                    d_sp_rad, d_rx_all, d_ztmp, d_v_main_f, d_bx_f, d_vxso_f);
            } else if (rel_mode == 1) {
                kernel_vrel_fp32<1><<<vrel_blocks, 256, 0, stream>>>(
                    bne, n_envs, n_centers, rx_stride, d_e_ryd, d_c_sp, d_c_env, d_kmax_hs, d_kmx_ll,
                    d_sp_rad, d_rx_all, d_ztmp, d_v_main_f, d_bx_f, d_vxso_f);
            } else {
                kernel_vrel_fp32<2><<<vrel_blocks, 256, 0, stream>>>(
                    bne, n_envs, n_centers, rx_stride, d_e_ryd, d_c_sp, d_c_env, d_kmax_hs, d_kmx_ll,
                    d_sp_rad, d_rx_all, d_ztmp, d_v_main_f, d_bx_f, d_vxso_f);
            }
        } else {
            if (rel_mode == 0) {
                kernel_vrel<0><<<vrel_blocks, 256, 0, stream>>>(
                    bne, n_envs, n_centers, rx_stride, d_e_ryd, d_c_sp, d_c_env, d_kmax_hs, d_kmx_ll,
                    d_sp_rad, d_rx_all, d_ztmp, d_v_main, d_bx, d_vxso);
            } else if (rel_mode == 1) {
                kernel_vrel<1><<<vrel_blocks, 256, 0, stream>>>(
                    bne, n_envs, n_centers, rx_stride, d_e_ryd, d_c_sp, d_c_env, d_kmax_hs, d_kmx_ll,
                    d_sp_rad, d_rx_all, d_ztmp, d_v_main, d_bx, d_vxso);
            } else {
                kernel_vrel<2><<<vrel_blocks, 256, 0, stream>>>(
                    bne, n_envs, n_centers, rx_stride, d_e_ryd, d_c_sp, d_c_env, d_kmax_hs, d_kmx_ll,
                    d_sp_rad, d_rx_all, d_ztmp, d_v_main, d_bx, d_vxso);
            }
        }
        if (!check_cuda(cudaGetLastError(), "kernel_vrel")) return -1;
        if (prof_gpu) { cudaStreamSynchronize(stream); ms_vrel += pms(tp0, pnow()); tp0 = pnow(); }

        if (need_abs_pot && out_abs_v_main) {
            const size_t abs_stride_bytes = static_cast<size_t>(kmx0) * sizeof(double2);
            if (use_fp32_pipe) {
                const int cast_blk = static_cast<int>((static_cast<size_t>(bne) * kmx0 + 255) / 256);
                kernel_cast_abs_f2_to_d2<<<cast_blk, 256, 0, stream>>>(
                    bne, n_centers, rx_stride, kmx0, rel_mode,
                    d_v_main_f, d_bx_f, d_vxso_f, d_abs_v, d_abs_bx, d_abs_vxso);
                if (!check_cuda(cudaGetLastError(), "kernel_cast_abs_f2_to_d2")) return -1;
                if (!check_cuda(cudaMemcpyAsync(
                        out_abs_v_main + static_cast<size_t>(ie0) * kmx0 * 2,
                        d_abs_v, static_cast<size_t>(bne) * abs_stride_bytes, cudaMemcpyDeviceToHost, stream), "cpy abs_v")) {
                    return -1;
                }
                if (rel_mode >= 1 && out_abs_bx) {
                    if (!check_cuda(cudaMemcpyAsync(
                            out_abs_bx + static_cast<size_t>(ie0) * kmx0 * 2,
                            d_abs_bx, static_cast<size_t>(bne) * abs_stride_bytes, cudaMemcpyDeviceToHost, stream), "cpy abs_bx")) {
                        return -1;
                    }
                }
                if (rel_mode == 2 && out_abs_vxso) {
                    if (!check_cuda(cudaMemcpyAsync(
                            out_abs_vxso + static_cast<size_t>(ie0) * kmx0 * 2,
                            d_abs_vxso, static_cast<size_t>(bne) * abs_stride_bytes, cudaMemcpyDeviceToHost, stream), "cpy abs_vxso")) {
                        return -1;
                    }
                }
            } else {
                const size_t dev_pitch = static_cast<size_t>(n_centers) * rx_stride * sizeof(double2);
                if (!check_cuda(cudaMemcpy2DAsync(
                        out_abs_v_main + static_cast<size_t>(ie0) * kmx0 * 2, abs_stride_bytes,
                        d_v_main, dev_pitch, abs_stride_bytes, static_cast<size_t>(bne),
                        cudaMemcpyDeviceToHost, stream), "cpy abs_v")) {
                    return -1;
                }
                if (rel_mode >= 1 && out_abs_bx) {
                    if (!check_cuda(cudaMemcpy2DAsync(
                            out_abs_bx + static_cast<size_t>(ie0) * kmx0 * 2, abs_stride_bytes,
                            d_bx, dev_pitch, abs_stride_bytes, static_cast<size_t>(bne),
                            cudaMemcpyDeviceToHost, stream), "cpy abs_bx")) {
                        return -1;
                    }
                }
                if (rel_mode == 2 && out_abs_vxso) {
                    if (!check_cuda(cudaMemcpy2DAsync(
                            out_abs_vxso + static_cast<size_t>(ie0) * kmx0 * 2, abs_stride_bytes,
                            d_vxso, dev_pitch, abs_stride_bytes, static_cast<size_t>(bne),
                            cudaMemcpyDeviceToHost, stream), "cpy abs_vxso")) {
                        return -1;
                    }
                }
            }
        }

        const int* d_lmax_b = d_lmax_all + static_cast<size_t>(ie0) * n_centers;
        int rc = -1;
        if (use_fp32_pipe) {
            if (rel_mode == 0) {
                rc = launch_continuum_batch_fp32<0>(stream, bne, d_e_ryd, d_ek, n_centers, rx_stride, alpha, beta,
                    d_c_z, d_rs_mt, d_hx_ll, d_kmx_ll, d_kplx_ll, d_rx_all, d_lmax_b, max_lmax,
                    d_v_main_f, d_bx_f, d_vxso_f, d_sbf, d_dsbf, d_shf, d_dshf, d_out_p, d_out_a);
            } else if (rel_mode == 1) {
                rc = launch_continuum_batch_fp32<1>(stream, bne, d_e_ryd, d_ek, n_centers, rx_stride, alpha, beta,
                    d_c_z, d_rs_mt, d_hx_ll, d_kmx_ll, d_kplx_ll, d_rx_all, d_lmax_b, max_lmax,
                    d_v_main_f, d_bx_f, d_vxso_f, d_sbf, d_dsbf, d_shf, d_dshf, d_out_p, d_out_a);
            } else {
                rc = launch_continuum_batch_fp32<2>(stream, bne, d_e_ryd, d_ek, n_centers, rx_stride, alpha, beta,
                    d_c_z, d_rs_mt, d_hx_ll, d_kmx_ll, d_kplx_ll, d_rx_all, d_lmax_b, max_lmax,
                    d_v_main_f, d_bx_f, d_vxso_f, d_sbf, d_dsbf, d_shf, d_dshf, d_out_p, d_out_a);
            }
        } else {
            if (rel_mode == 0) {
                rc = launch_continuum_batch<0>(stream, bne, d_e_ryd, d_ek, n_centers, rx_stride, alpha, beta,
                    d_c_z, d_rs_mt, d_hx_ll, d_kmx_ll, d_kplx_ll, d_rx_all, d_lmax_b, max_lmax,
                    fast_div, d_v_main, d_bx, d_vxso, d_sbf, d_dsbf, d_shf, d_dshf, d_out_p, d_out_a);
            } else if (rel_mode == 1) {
                rc = launch_continuum_batch<1>(stream, bne, d_e_ryd, d_ek, n_centers, rx_stride, alpha, beta,
                    d_c_z, d_rs_mt, d_hx_ll, d_kmx_ll, d_kplx_ll, d_rx_all, d_lmax_b, max_lmax,
                    fast_div, d_v_main, d_bx, d_vxso, d_sbf, d_dsbf, d_shf, d_dshf, d_out_p, d_out_a);
            } else {
                rc = launch_continuum_batch<2>(stream, bne, d_e_ryd, d_ek, n_centers, rx_stride, alpha, beta,
                    d_c_z, d_rs_mt, d_hx_ll, d_kmx_ll, d_kplx_ll, d_rx_all, d_lmax_b, max_lmax,
                    fast_div, d_v_main, d_bx, d_vxso, d_sbf, d_dsbf, d_shf, d_dshf, d_out_p, d_out_a);
            }
        }
        if (rc != 0) return -1;
        if (prof_gpu) { cudaStreamSynchronize(stream); ms_cont += pms(tp0, pnow()); tp0 = pnow(); }

        const size_t b_out_bytes = static_cast<size_t>(bne) * n_centers * l_stride * sizeof(double2);
        const size_t host_off = static_cast<size_t>(ie0) * n_centers * l_stride * 2;
        if (!check_cuda(cudaMemcpyAsync(out_tmat_p + host_off, d_out_p, b_out_bytes, cudaMemcpyDeviceToHost, stream), "cpy out_p")) return -1;
        if (rel_mode == 2) {
            if (!check_cuda(cudaMemcpyAsync(out_tmat_a + host_off, d_out_a, b_out_bytes, cudaMemcpyDeviceToHost, stream), "cpy out_a")) return -1;
        }
        if (prof_gpu) { cudaStreamSynchronize(stream); ms_d2h += pms(tp0, pnow()); }
    }

    if (!check_cuda(cudaStreamSynchronize(stream), "fused pipeline sync")) return -1;
    if (prof_gpu) {
        std::fprintf(stderr, "[gpu_fused_profile] prec=%d llmesh=%.1f vxc=%.1f vrel=%.1f cont=%.1f d2h=%.1f ms\n",
                     eff_prec, ms_ll, ms_vxc, ms_vrel, ms_cont, ms_d2h);
    }
    return 0;
}

} // extern "C"
