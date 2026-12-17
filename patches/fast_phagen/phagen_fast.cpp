#include "phagen_gpu_api.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <errno.h>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <omp.h>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <sys/types.h>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

extern "C" {
void phagen_fast_try_(int *ifast_handled);
void phagen_f_calc_edge_(const int *iz_abs, const int *ihole_idx, double *cip_out);
void phagen_f_atom_rho_(const int *iz, const int *ihole, const double *xion,
                        const double *r_hs, double *rho0_hs);
void phagen_f_corewf_(const int *iz, const int *irad, const int *kmxn,
                      const double *rxd, double *cwfx, double *es);
void phagen_f_scale_center_(const int *n, const int *is_angs, const int *noproto_i,
                            const int *abs_idx, const int *nz, double *zw,
                            double *x, double *y, double *z,
                            double *xosp, double *yosp, double *zosp);
void phagen_f_cand_dists_(const double *x0, const double *y0, const double *z0,
                          const int *nc, const double *cx, const double *cy,
                          const double *cz, double *dout);
}

namespace {

constexpr double ANTOAU = 0.52917721067;
constexpr double CLUS_BOHR_TO_ANGS = 0.529177;
constexpr double XE_BOHR_TO_ANGS = 0.52917715;
constexpr double EV_RYD = 13.605693009;
constexpr double PI = 3.14159265358979323846264338;
constexpr double THIRD = 1.0 / 3.0;
constexpr double FSC = 7.29735e-3;
constexpr double FSCS4 = 1.331283e-5;
constexpr double CHPERC = 0.005;
constexpr int NPSS = 7;

// Schwarz Slater alpha parameters (1..100) matching MOLDAT in phagen_scf.f
constexpr double ALPHAP_TABLE[101] = {
    0.000,  // Z=0
    0.978, 0.773, 0.781, 0.768, 0.765, 0.759, 0.752, 0.744, 0.737, 0.731,
    0.731, 0.729, 0.728, 0.727, 0.726, 0.725, 0.723, 0.722, 0.721, 0.720,
    0.718, 0.717, 0.716, 0.714, 0.713, 0.712, 0.710, 0.709, 0.707, 0.707,
    0.707, 0.707, 0.707, 0.706, 0.706, 0.706, 0.706, 0.705, 0.705, 0.704,
    0.704, 0.704, 0.704, 0.704, 0.704, 0.704, 0.704, 0.704, 0.704, 0.704,
    0.703, 0.703, 0.703, 0.703, 0.703, 0.703, 0.703, 0.703, 0.703, 0.703,
    0.702, 0.702, 0.702, 0.702, 0.702, 0.702, 0.702, 0.702, 0.702, 0.702,
    0.702, 0.702, 0.702, 0.702, 0.702, 0.702, 0.702, 0.702, 0.702, 0.702,
    0.702, 0.702, 0.702, 0.702, 0.702, 0.702, 0.702, 0.702, 0.702, 0.702,
    0.702, 0.702, 0.702, 0.702, 0.702, 0.702, 0.702, 0.702, 0.702, 0.702
};

const char *ELEMENT_SYMBOLS[] = {
    "ES",
    "H ", "He", "Li", "Be", "B ", "C ", "N ", "O ", "F ", "Ne",
    "Na", "Mg", "Al", "Si", "P ", "S ", "Cl", "Ar", "K ", "Ca",
    "Sc", "Ti", "V ", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y ", "Zr",
    "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
    "Sb", "Te", "I ", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
    "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
    "Lu", "Hf", "Ta", "W ", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
    "Pa", "U ", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm",
    "Md", "No", "Lr"
};

inline std::string trim_lower(const std::string &s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    std::string out;
    out.reserve(e - b);
    for (size_t i = b; i < e; ++i) {
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(s[i]))));
    }
    return out;
}

inline std::string trim_raw(const std::string &s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return s.substr(b, e - b);
}

inline bool parse_double_f(const std::string &s, double &val) {
    std::string tmp = trim_raw(s);
    if (tmp.empty()) return false;
    for (char &c : tmp) {
        if (c == 'd' || c == 'D') c = 'e';
    }
    char *endp = nullptr;
    errno = 0;
    double v = std::strtod(tmp.c_str(), &endp);
    if (errno == ERANGE || endp == tmp.c_str()) return false;
    while (*endp && std::isspace(static_cast<unsigned char>(*endp))) ++endp;
    if (*endp != '\0') return false;
    val = v;
    return true;
}

inline bool parse_int_strict(const std::string &s, int &val) {
    std::string tmp = trim_raw(s);
    if (tmp.empty()) return false;
    char *endp = nullptr;
    errno = 0;
    long v = std::strtol(tmp.c_str(), &endp, 10);
    if (errno == ERANGE || endp == tmp.c_str()) return false;
    while (*endp && std::isspace(static_cast<unsigned char>(*endp))) ++endp;
    if (*endp != '\0') return false;
    val = static_cast<int>(v);
    return true;
}

inline bool env_is_false(const char *name) {
    const char *v = std::getenv(name);
    if (!v) return false;
    std::string s = trim_lower(v);
    return (s == "0" || s == "false" || s == "no" || s == "off");
}

inline bool env_is_true(const char *name) {
    const char *v = std::getenv(name);
    if (!v) return false;
    std::string s = trim_lower(v);
    return (s == "1" || s == "true" || s == "yes" || s == "on");
}

inline size_t parse_gpu_vram_limit_bytes() {
    const char *v = std::getenv("MSSPEC_PHAGEN_GPU_MAXGB");
    if (!v) return 0;
    double gb = 0.0;
    if (!parse_double_f(v, gb) || !std::isfinite(gb) || gb <= 0.0) return 0;
    const double bytes_d = gb * 1.0e9;
    if (bytes_d >= static_cast<double>(std::numeric_limits<size_t>::max())) {
        return std::numeric_limits<size_t>::max();
    }
    const size_t bytes = static_cast<size_t>(bytes_d);
    return (bytes == 0) ? 1 : bytes;
}

struct LastPhagenStats {
    std::atomic<int> backend_used{0};      // 0=legacy_fortran, 1=cpu, 2=gpu, 3=hybrid
    std::atomic<int> precision_used{PHAGEN_PRECISION_MIXED};
    std::atomic<int> molpot_gpu_envs{0};
    std::atomic<int> molpot_cpu_envs{0};
    std::atomic<int> cont_gpu_units{0};
    std::atomic<int> cont_cpu_units{0};
    std::atomic<size_t> gpu_vram_bytes{0};
};
inline LastPhagenStats g_last_phagen_stats;

extern "C" void phagen_get_last_stats(
    int *out_backend_used,
    int *out_precision_used,
    int *out_molpot_gpu_envs,
    int *out_molpot_cpu_envs,
    int *out_cont_gpu_units,
    int *out_cont_cpu_units) {
    if (out_backend_used) *out_backend_used = g_last_phagen_stats.backend_used.load(std::memory_order_relaxed);
    if (out_precision_used) *out_precision_used = g_last_phagen_stats.precision_used.load(std::memory_order_relaxed);
    if (out_molpot_gpu_envs) *out_molpot_gpu_envs = g_last_phagen_stats.molpot_gpu_envs.load(std::memory_order_relaxed);
    if (out_molpot_cpu_envs) *out_molpot_cpu_envs = g_last_phagen_stats.molpot_cpu_envs.load(std::memory_order_relaxed);
    if (out_cont_gpu_units) *out_cont_gpu_units = g_last_phagen_stats.cont_gpu_units.load(std::memory_order_relaxed);
    if (out_cont_cpu_units) *out_cont_cpu_units = g_last_phagen_stats.cont_cpu_units.load(std::memory_order_relaxed);
}

extern "C" size_t phagen_get_last_vram_bytes(void) {
    return g_last_phagen_stats.gpu_vram_bytes.load(std::memory_order_relaxed);
}

inline int parse_phagen_precision_mode() {
    if (const char *v = std::getenv("MSSPEC_PHAGEN_PRECISION")) {
        std::string s = trim_lower(v);
        if (s == "double" || s == "fp64" || s == "f64" || s == "double_precision") {
            return PHAGEN_PRECISION_DOUBLE;
        }
        if (s == "single" || s == "fp32" || s == "f32" || s == "single_precision" || s == "fast") {
            return PHAGEN_PRECISION_SINGLE;
        }
        if (s == "mixed" || s == "mixed_precision" || s == "refined") {
            return PHAGEN_PRECISION_MIXED;
        }
    }
    if (env_is_true("MSSPEC_PHAGEN_FP64")) return PHAGEN_PRECISION_DOUBLE;
    return PHAGEN_PRECISION_MIXED;
}

// Returns 0=smart_auto, 1=cpu, 2=gpu, 3=hybrid(cpu+gpu)
inline int parse_phagen_backend_request() {
    if (env_is_true("MSSPEC_PHAGEN_HYBRID")) return 3;
    if (const char *v = std::getenv("MSSPEC_PHAGEN_GPU")) {
        std::string s = trim_lower(v);
        if (s.empty() || s == "auto") return 0;
        if (s == "0" || s == "false" || s == "no" || s == "off" || s == "cpu") return 1;
        if (s == "2" || s == "hybrid" || s == "cpu+gpu" || s == "coexec") return 3;
        return 2;
    }
    return 0;
}

inline void mkdir_p(const std::string &path) {
    std::string cur;
    for (size_t i = 0; i < path.size(); ++i) {
        cur.push_back(path[i]);
        if (path[i] == '/' || i + 1 == path.size()) {
            if (!cur.empty() && cur != "/") {
                ::mkdir(cur.c_str(), 0777);
            }
        }
    }
}

struct InputAtom {
    std::string tag;
    int z = 0;
    double x = 0.0;
    double y = 0.0;
    double zc = 0.0;
    double extra = 0.0;
    double xion = 0.0;
};

struct InputConfig {
    std::string version = "2.0";
    std::string calctype = "xpd";
    std::string expmode = "cis";
    std::string coor = "au";
    std::string enunit = "ryd";
    std::string potgen = "in";
    std::string extpot = "no";
    std::string potype = "hedin";
    std::string relc = "nr";
    std::string norman = "stdcrm";
    std::string charelx = "ex";
    std::string ionzst = "neutral";
    std::string eikappr = "no";
    std::string optrsh = "n";
    std::string edge = "k";
    std::string edge1 = "k";
    std::string edge2 = "k";

    double emin = 0.0;
    double emax = 0.0;
    double delta = 0.0;
    double gamma = 0.0;
    double eftri = 0.0;
    double cip = 0.0;
    double vc0 = 0.0;
    double rs0 = 0.0;
    double vinput = 0.0;  // &job uses logical or numeric in Fortran? Handle both
    bool vinput_flag = false;
    double rsh = 0.0;
    double db = 0.01;
    double ovlpfac = 0.0;
    double einc = 0.0;
    double esct = 0.0;
    double scangl = 7.0 / 180.0 * 3.1415926;
    double lambda = 0.0;

    int absorber = 1;
    int lmax_mode = 2;
    int lmaxt = 60;
    int l2h = 0;
    int nspins = 1;
    bool nosym = false;
    bool noproto = true;
    bool tdl = false;

    std::vector<InputAtom> atoms;
};

inline bool parse_bool_token(const std::string &tok, bool &out) {
    std::string s = trim_lower(tok);
    if (s == ".true." || s == "t" || s == "true") {
        out = true;
        return true;
    }
    if (s == ".false." || s == "f" || s == "false") {
        out = false;
        return true;
    }
    return false;
}

bool parse_input_ms(const std::string &path, InputConfig &cfg) {
    std::ifstream in(path);
    if (!in.is_open()) return false;

    std::vector<std::string> lines;
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        lines.push_back(line);
    }

    // Locate &job ... &end (or /)
    size_t idx = 0;
    while (idx < lines.size()) {
        std::string low = trim_lower(lines[idx]);
        if (low.rfind("&job", 0) == 0 || low.rfind("$job", 0) == 0) {
            ++idx;
            break;
        }
        ++idx;
    }
    if (idx >= lines.size()) return false;

    std::string nml_blob;
    bool found_end = false;
    while (idx < lines.size()) {
        std::string raw = lines[idx++];
        // Strip ! comment outside quotes
        std::string cleaned;
        bool in_sq = false, in_dq = false;
        for (size_t i = 0; i < raw.size(); ++i) {
            char c = raw[i];
            if (c == '\'' && !in_dq) in_sq = !in_sq;
            else if (c == '"' && !in_sq) in_dq = !in_dq;
            else if (c == '!' && !in_sq && !in_dq) break;
            cleaned.push_back(c);
        }
        std::string low = trim_lower(cleaned);
        size_t pos_end = std::string::npos;
        // Look for &end, $end, or standalone / outside quotes
        bool q1 = false, q2 = false;
        for (size_t i = 0; i < low.size(); ++i) {
            char c = low[i];
            if (c == '\'' && !q2) q1 = !q1;
            else if (c == '"' && !q1) q2 = !q2;
            else if (!q1 && !q2) {
                if ((low.compare(i, 4, "&end") == 0 || low.compare(i, 4, "$end") == 0)) {
                    pos_end = i;
                    break;
                }
                if (c == '/') {
                    pos_end = i;
                    break;
                }
            }
        }
        if (pos_end != std::string::npos) {
            nml_blob += " " + cleaned.substr(0, pos_end);
            found_end = true;
            break;
        }
        nml_blob += " " + cleaned;
    }
    if (!found_end) return false;

    // Tokenize key=value pairs in namelist
    size_t p = 0;
    while (p < nml_blob.size()) {
        while (p < nml_blob.size() &&
               (std::isspace(static_cast<unsigned char>(nml_blob[p])) || nml_blob[p] == ',')) {
            ++p;
        }
        if (p >= nml_blob.size()) break;
        size_t eq = nml_blob.find('=', p);
        if (eq == std::string::npos) return false;
        std::string key = trim_lower(nml_blob.substr(p, eq - p));
        p = eq + 1;
        while (p < nml_blob.size() && std::isspace(static_cast<unsigned char>(nml_blob[p]))) ++p;
        if (p >= nml_blob.size()) return false;

        std::string val;
        if (nml_blob[p] == '\'' || nml_blob[p] == '"') {
            char q = nml_blob[p++];
            while (p < nml_blob.size() && nml_blob[p] != q) {
                val.push_back(nml_blob[p++]);
            }
            if (p < nml_blob.size()) ++p;
        } else {
            while (p < nml_blob.size() && nml_blob[p] != ',' &&
                   !std::isspace(static_cast<unsigned char>(nml_blob[p]))) {
                val.push_back(nml_blob[p++]);
            }
        }
        std::string vlow = trim_lower(val);

        if (key == "version") cfg.version = vlow;
        else if (key == "calctype") cfg.calctype = vlow;
        else if (key == "expmode") cfg.expmode = vlow;
        else if (key == "coor") cfg.coor = vlow;
        else if (key == "enunit") cfg.enunit = vlow;
        else if (key == "potgen") cfg.potgen = vlow;
        else if (key == "extpot") cfg.extpot = vlow;
        else if (key == "potype") cfg.potype = vlow;
        else if (key == "relc") cfg.relc = vlow;
        else if (key == "norman") cfg.norman = vlow;
        else if (key == "charelx") cfg.charelx = vlow;
        else if (key == "ionzst") cfg.ionzst = vlow;
        else if (key == "eikappr") cfg.eikappr = vlow;
        else if (key == "optrsh") cfg.optrsh = vlow;
        else if (key == "edge") cfg.edge = vlow;
        else if (key == "edge1") cfg.edge1 = vlow;
        else if (key == "edge2") cfg.edge2 = vlow;
        else if (key == "emin") { if (!parse_double_f(val, cfg.emin)) return false; }
        else if (key == "emax") { if (!parse_double_f(val, cfg.emax)) return false; }
        else if (key == "delta") { if (!parse_double_f(val, cfg.delta)) return false; }
        else if (key == "gamma") { if (!parse_double_f(val, cfg.gamma)) return false; }
        else if (key == "eftri") { if (!parse_double_f(val, cfg.eftri)) return false; }
        else if (key == "cip") { if (!parse_double_f(val, cfg.cip)) return false; }
        else if (key == "vc0") { if (!parse_double_f(val, cfg.vc0)) return false; }
        else if (key == "rs0") { if (!parse_double_f(val, cfg.rs0)) return false; }
        else if (key == "vinput") {
            bool b = false;
            if (parse_bool_token(val, b)) cfg.vinput_flag = b;
            else if (!parse_double_f(val, cfg.vinput)) return false;
            else cfg.vinput_flag = (cfg.vinput != 0.0);
        } else if (key == "rsh") { if (!parse_double_f(val, cfg.rsh)) return false; }
        else if (key == "db") { if (!parse_double_f(val, cfg.db)) return false; }
        else if (key == "ovlpfac") { if (!parse_double_f(val, cfg.ovlpfac)) return false; }
        else if (key == "einc") { if (!parse_double_f(val, cfg.einc)) return false; }
        else if (key == "esct") { if (!parse_double_f(val, cfg.esct)) return false; }
        else if (key == "scangl") { if (!parse_double_f(val, cfg.scangl)) return false; }
        else if (key == "lambda") { if (!parse_double_f(val, cfg.lambda)) return false; }
        else if (key == "absorber") { if (!parse_int_strict(val, cfg.absorber)) return false; }
        else if (key == "lmax_mode") { if (!parse_int_strict(val, cfg.lmax_mode)) return false; }
        else if (key == "lmaxt") { if (!parse_int_strict(val, cfg.lmaxt)) return false; }
        else if (key == "l2h") { if (!parse_int_strict(val, cfg.l2h)) return false; }
        else if (key == "nspins") { if (!parse_int_strict(val, cfg.nspins)) return false; }
        else if (key == "nosym") { if (!parse_bool_token(val, cfg.nosym)) return false; }
        else if (key == "noproto") { if (!parse_bool_token(val, cfg.noproto)) return false; }
        else if (key == "tdl") { if (!parse_bool_token(val, cfg.tdl)) return false; }
        else {
            // Unrecognized namelist variable: fall back safely to legacy Fortran
            return false;
        }
    }

    // Immediate capability gating before parsing large coordinate arrays
    if (cfg.calctype != "xpd" && cfg.calctype != "xas" && cfg.calctype != "led") return false;
    if (cfg.potgen != "in" || cfg.extpot != "no" || cfg.eikappr != "no") return false;
    if (cfg.nspins != 1 || cfg.tdl || cfg.absorber != 1) return false;
    if (cfg.ionzst != "neutral") return false;
    if (cfg.version != "1.1" && cfg.version != "2.0") return false;
    if (cfg.potype != "xalph" && cfg.potype != "dhrel" && cfg.potype != "hdrel" &&
        cfg.potype != "dhcmp" && cfg.potype != "hedin") return false;
    if (cfg.relc != "nr" && cfg.relc != "sr" && cfg.relc != "so") return false;
    if (cfg.norman != "stdcrm" && cfg.norman != "stdfac" &&
        cfg.norman != "scaled" && cfg.norman != "extrad") return false;
    if (cfg.lmax_mode < 0 || cfg.lmax_mode > 2) return false;

    // Skip INTIT title block up to blank line
    while (idx < lines.size()) {
        std::string tr = trim_raw(lines[idx++]);
        if (tr.empty()) break;
    }

    // Parse atom coordinates until -1 terminator (fast zero-alloc tokenizer)
    auto parse_fast_double = [](const char *b, const char *e, double &out) -> bool {
        bool has_d = false;
        for (const char *p = b; p < e; ++p) {
            if (*p == 'd' || *p == 'D') { has_d = true; break; }
        }
        if (!has_d) {
            auto res = std::from_chars(b, e, out);
            if (res.ec == std::errc{} && res.ptr == e) return true;
        }
        if (e - b >= 63) return parse_double_f(std::string(b, e), out);
        char buf[64];
        for (ptrdiff_t i = 0; i < e - b; ++i) {
            char ch = b[i];
            buf[i] = (ch == 'd' || ch == 'D') ? 'e' : ch;
        }
        buf[e - b] = '\0';
        char *endp = nullptr;
        errno = 0;
        double v = std::strtod(buf, &endp);
        if (errno == ERANGE || endp != buf + (e - b)) return false;
        out = v;
        return true;
    };
    auto parse_fast_int = [](const char *b, const char *e, int &out) -> bool {
        auto res = std::from_chars(b, e, out);
        return res.ec == std::errc{} && res.ptr == e;
    };

    cfg.atoms.reserve(lines.size() > idx ? (lines.size() - idx) : 16);
    bool rdsymbl_checked = false;
    bool rdsymbl = true;
    while (idx < lines.size()) {
        const std::string &raw_ln = lines[idx++];
        const char *p = raw_ln.data();
        const char *end = p + raw_ln.size();
        const char *tok_b[8];
        const char *tok_e[8];
        int ntok = 0;
        while (p < end && ntok < 8) {
            while (p < end && std::isspace(static_cast<unsigned char>(*p))) ++p;
            if (p >= end) break;
            tok_b[ntok] = p;
            while (p < end && !std::isspace(static_cast<unsigned char>(*p))) ++p;
            tok_e[ntok] = p;
            ++ntok;
        }
        if (ntok == 0) continue;

        if (!rdsymbl_checked) {
            int test_z = 0;
            rdsymbl = !parse_fast_int(tok_b[0], tok_e[0], test_z);
            rdsymbl_checked = true;
        }

        InputAtom atom;
        if (rdsymbl) {
            if (tok_e[0] - tok_b[0] == 2 && tok_b[0][0] == '-' && tok_b[0][1] == '1') break;
            int zval = 0;
            if (ntok < 5 || !parse_fast_int(tok_b[1], tok_e[1], zval)) return false;
            if (zval == -1) break;
            atom.tag.assign(tok_b[0], tok_e[0]);
            atom.z = zval;
            if (!parse_fast_double(tok_b[2], tok_e[2], atom.x) ||
                !parse_fast_double(tok_b[3], tok_e[3], atom.y) ||
                !parse_fast_double(tok_b[4], tok_e[4], atom.zc)) return false;
            if (ntok >= 6) {
                if (!parse_fast_double(tok_b[5], tok_e[5], atom.extra)) return false;
            }
        } else {
            int zval = 0;
            if (!parse_fast_int(tok_b[0], tok_e[0], zval)) return false;
            if (zval == -1) break;
            if (ntok < 4) return false;
            atom.z = zval;
            if (zval >= 0 && zval <= 103) atom.tag = trim_raw(ELEMENT_SYMBOLS[zval]);
            else atom.tag = "X";
            if (!parse_fast_double(tok_b[1], tok_e[1], atom.x) ||
                !parse_fast_double(tok_b[2], tok_e[2], atom.y) ||
                !parse_fast_double(tok_b[3], tok_e[3], atom.zc)) return false;
            if (ntok >= 5) {
                if (!parse_fast_double(tok_b[4], tok_e[4], atom.extra)) return false;
            }
        }
        if (atom.z < 0 || atom.z > 100) return false;
        cfg.atoms.push_back(std::move(atom));
    }

    if (cfg.atoms.size() < 2) return false;

    // Coordinate & energy unit conversion matching inctrl_v2 / incoor
    // (a.x, a.y, a.zc remain in input units so Step 3 performs Fortran-matched SoA scaling + centering)
    if (cfg.coor == "angs" && cfg.norman == "extrad") {
        constexpr double INV_ANTOAU = 1.0 / ANTOAU;
        for (auto &a : cfg.atoms) a.extra *= INV_ANTOAU;
    }
    // Matches phagen_scf_2.2_dp.f:457-461 verbatim: Fortran sets rsh = 1.0d0 whenever coor != 'angs' or rsh == 0.
    if (cfg.coor == "angs" && cfg.rsh != 0.0) {
        cfg.rsh /= ANTOAU;
    } else {
        cfg.rsh = 1.0;
    }
    if (cfg.enunit == "ev") {
        constexpr double INV_EV = 1.0 / EV_RYD;
        cfg.cip *= INV_EV;
        cfg.emin *= INV_EV;
        cfg.emax *= INV_EV;
        cfg.delta *= INV_EV;
        cfg.gamma *= INV_EV;
        cfg.eftri *= INV_EV;
        cfg.db *= INV_EV;
    }
    if (cfg.calctype == "led") {
        cfg.charelx = "gs";
    }
    return true;
}

inline bool map_edge(const std::string &edge, int &ihole, int &l0i) {
    if (edge == "k")  { ihole = 1;  l0i = 0; return true; }
    if (edge == "l1") { ihole = 2;  l0i = 0; return true; }
    if (edge == "l2") { ihole = 3;  l0i = 1; return true; }
    if (edge == "l3") { ihole = 4;  l0i = 1; return true; }
    if (edge == "m1") { ihole = 5;  l0i = 0; return true; }
    if (edge == "m2") { ihole = 6;  l0i = 1; return true; }
    if (edge == "m3") { ihole = 7;  l0i = 1; return true; }
    if (edge == "m4") { ihole = 8;  l0i = 2; return true; }
    if (edge == "m5") { ihole = 9;  l0i = 2; return true; }
    if (edge == "n1") { ihole = 10; l0i = 0; return true; }
    if (edge == "n2") { ihole = 11; l0i = 1; return true; }
    if (edge == "n3") { ihole = 12; l0i = 1; return true; }
    if (edge == "n4") { ihole = 13; l0i = 2; return true; }
    if (edge == "n5") { ihole = 14; l0i = 2; return true; }
    if (edge == "n6") { ihole = 15; l0i = 3; return true; }
    if (edge == "n7") { ihole = 16; l0i = 3; return true; }
    return false;
}

// Exact Mattheiss MINTEGR over the 441-pt 11-block dyadic radial grid
void mintegr(const double *x, double *y, const double *r, int m2) {
    double h = r[1];
    y[0] = 0.0;
    if (m2 <= 1) return;
    y[1] = h * (5.0 * x[0] + 8.0 * x[1] - x[2]) / 12.0;
    for (int j = 0; j < 11; ++j) {
        int last_i0 = 40 * j;
        for (int k = 0; k < 40; ++k) {
            int i0 = 40 * j + k;      // 0-based -> Fortran I-1 where I = 40*(J-1)+(K+1)
            int i_f = i0 + 1;         // 1-based I
            if (i_f > m2) return;
            if (i_f < 440 && i0 + 2 < m2) {
                y[i0 + 2] = y[i0] + h * (x[i0] + 4.0 * x[i0 + 1] + x[i0 + 2]) / 3.0;
            }
            last_i0 = i0;
        }
        int i_f_end = last_i0 + 1;  // 40*(j+1)
        h += h;
        if (i_f_end != 440 && last_i0 + 2 < m2) {
            y[last_i0 + 2] = y[last_i0 + 1] +
                h * (5.0 * x[last_i0 + 1] + 8.0 * x[last_i0 + 2] - x[last_i0 + 3]) / 12.0;
        }
    }
}

void build_hs_mesh(int z, double *rad) {
    double zeff = (z == 0) ? 1.0 : static_cast<double>(z);
    double chs = 0.88534138 / std::pow(zeff, THIRD);
    rad[0] = 0.0;
    double x = 0.0;
    double dx = 0.0025;
    int idx = 1;
    for (int b = 0; b < 11; ++b) {
        for (int s = 0; s < 40; ++s) {
            x += dx;
            rad[idx++] = chs * x;
        }
        dx += dx;
    }
}

// O(1) dyadic lookup + 4-pt Lagrangian MINTERP matching phagen_scf.f bit-for-bit
inline int minterp_find_idx(double x, const double *rad) {
    double h0 = rad[1];
    double scaled = x / (40.0 * h0) + 1.0;
    int b = 0;
    std::frexp(scaled, &b);
    b -= 1;  // floor(log2(scaled))
    if (b < 0) b = 0;
    if (b > 10) b = 10;
    while (b > 0 && x < rad[40 * b]) --b;
    while (b < 10 && x >= rad[40 * (b + 1)]) ++b;

    int base = 40 * b;
    double hb = h0 * static_cast<double>(1 << b);
    int off = static_cast<int>((x - rad[base]) / hb);
    if (off < 0) off = 0;
    if (off > 39) off = 39;
    int idx = base + off;
    if (idx < 1) idx = 1;
    while (idx > 1 && rad[idx] > x) --idx;
    while (idx < 438 && rad[idx + 1] <= x) ++idx;
    return idx;
}

inline void minterp_weights(double x, int idx, const double *rad,
                            int &s0, int &s1, int &s2, int &s3,
                            double &c0, double &c1, double &c2, double &c3) {
    double h, p;
    if (idx >= 40 && (idx % 40) == 0) {
        // ISCALE == 0 (Fortran LPLACE = 41, 81, ...)
        s0 = idx - 2; s1 = idx; s2 = idx + 1; s3 = idx + 2;
        h = rad[idx + 1] - rad[idx];
        p = (x - rad[idx]) / h;
    } else if ((idx % 40) == 39 && idx < 439) {
        // ISCALE == 1 (Fortran LPLACE = 40, 80, ...)
        s0 = idx - 3; s1 = idx - 1; s2 = idx + 1; s3 = idx + 2;
        h = rad[idx + 2] - rad[idx + 1];
        p = (x - rad[idx - 1]) / h;
    } else {
        s0 = idx - 1; s1 = idx; s2 = idx + 1; s3 = idx + 2;
        h = rad[idx + 1] - rad[idx];
        p = (x - rad[idx]) / h;
    }
    c0 = -p * (p - 1.0) * (p - 2.0) / 6.0;
    c1 = (p * p - 1.0) * (p - 2.0) / 2.0;
    c2 = -p * (p + 1.0) * (p - 2.0) / 2.0;
    c3 = p * (p * p - 1.0) / 6.0;
}

inline double minterp_o1(double x, const double *zint, const double *rad) {
    if (x < rad[1]) return 0.0;
    if (x == rad[1]) return zint[1];
    if (x > rad[439]) return zint[440];
    if (x == rad[439]) return zint[439];
    int idx = minterp_find_idx(x, rad);
    if (x == rad[idx]) return zint[idx];
    int s0, s1, s2, s3;
    double c0, c1, c2, c3;
    minterp_weights(x, idx, rad, s0, s1, s2, s3, c0, c1, c2, c3);
    return c0 * zint[s0] + c1 * zint[s1] + c2 * zint[s2] + c3 * zint[s3];
}

inline double minterp_walk(double x, int &idx, const double *zint, const double *rad) {
    if (x < rad[1]) return 0.0;
    if (x == rad[1]) return zint[1];
    if (x > rad[439]) return zint[440];
    if (x == rad[439]) return zint[439];
    while (idx > 1 && rad[idx] > x) --idx;
    while (idx < 438 && rad[idx + 1] <= x) ++idx;
    if (x == rad[idx]) return zint[idx];
    int s0, s1, s2, s3;
    double c0, c1, c2, c3;
    minterp_weights(x, idx, rad, s0, s1, s2, s3, c0, c1, c2, c3);
    return c0 * zint[s0] + c1 * zint[s1] + c2 * zint[s2] + c3 * zint[s3];
}

inline void minterp_walk_pair(double x, int &idx, const double *z0, const double *z1,
                              const double *rad, double &out0, double &out1) {
    if (x < rad[1]) { out0 = 0.0; out1 = 0.0; return; }
    if (x == rad[1]) { out0 = z0[1]; out1 = z1[1]; return; }
    if (x > rad[439]) { out0 = z0[440]; out1 = z1[440]; return; }
    if (x == rad[439]) { out0 = z0[439]; out1 = z1[439]; return; }
    while (idx > 1 && rad[idx] > x) --idx;
    while (idx < 438 && rad[idx + 1] <= x) ++idx;
    if (x == rad[idx]) { out0 = z0[idx]; out1 = z1[idx]; return; }
    int s0, s1, s2, s3;
    double c0, c1, c2, c3;
    minterp_weights(x, idx, rad, s0, s1, s2, s3, c0, c1, c2, c3);
    out0 = c0 * z0[s0] + c1 * z0[s1] + c2 * z0[s2] + c3 * z0[s3];
    out1 = c0 * z1[s0] + c1 * z1[s1] + c2 * z1[s2] + c3 * z1[s3];
}

// Fast cubic polynomial Horner MINTERP using precomputed per-interval coefficients
struct SpeciesData;
inline void minterp_cubic_pair(double x, int &idx, const double *rad,
                               const double *z0, const double *z1,
                               const double *xref,
                               const double *a0_0, const double *a1_0, const double *a2_0, const double *a3_0,
                               const double *a0_1, const double *a1_1, const double *a2_1, const double *a3_1,
                               double &out0, double &out1) {
    if (x < rad[1]) { out0 = 0.0; out1 = 0.0; return; }
    if (x == rad[1]) { out0 = z0[1]; out1 = z1[1]; return; }
    if (x > rad[439]) { out0 = z0[440]; out1 = z1[440]; return; }
    if (x == rad[439]) { out0 = z0[439]; out1 = z1[439]; return; }
    while (idx > 1 && rad[idx] > x) --idx;
    while (idx < 438 && rad[idx + 1] <= x) ++idx;
    if (x == rad[idx]) { out0 = z0[idx]; out1 = z1[idx]; return; }
    const double t = x - xref[idx];
    out0 = a0_0[idx] + t * (a1_0[idx] + t * (a2_0[idx] + t * a3_0[idx]));
    out1 = a0_1[idx] + t * (a1_1[idx] + t * (a2_1[idx] + t * a3_1[idx]));
}

inline double minterp_cubic_single(double x, int &idx, const double *rad,
                                   const double *z0, const double *xref,
                                   const double *a0, const double *a1, const double *a2, const double *a3) {
    if (x < rad[1]) return 0.0;
    if (x == rad[1]) return z0[1];
    if (x > rad[439]) return z0[440];
    if (x == rad[439]) return z0[439];
    while (idx > 1 && rad[idx] > x) --idx;
    while (idx < 438 && rad[idx + 1] <= x) ++idx;
    if (x == rad[idx]) return z0[idx];
    const double t = x - xref[idx];
    return a0[idx] + t * (a1[idx] + t * (a2[idx] + t * a3[idx]));
}

struct SpeciesData {
    int z = 0;
    int ihole = 0;
    double xion = 0.0;
    double alphap = 0.0;
    std::array<double, 441> rad{};
    std::array<double, 441> ro{};
    std::array<double, 441> rv{};
    std::array<double, 441> snlo_rv{};
    std::array<double, 441> snlo_roq{};
    // Precomputed cubic polynomial coefficients per interval idx in [1..438]:
    // f(x) = a0 + t * (a1 + t * (a2 + t * a3)), t = x - xref[idx]
    std::array<double, 441> cubic_xref{};
    std::array<double, 441> rv_a0{}, rv_a1{}, rv_a2{}, rv_a3{};
    std::array<double, 441> roq_a0{}, roq_a1{}, roq_a2{}, roq_a3{};
    std::array<float, 441> rad_f{};
    std::array<float, 441> cubic_xref_f{};
    std::array<float, 441> rv_a0_f{}, rv_a1_f{}, rv_a2_f{}, rv_a3_f{};
    std::array<float, 441> roq_a0_f{}, roq_a1_f{}, roq_a2_f{}, roq_a3_f{};
    float snlo_rv_439_f = 0.0f;
    float snlo_rv_440_f = 0.0f;
    float snlo_roq_439_f = 0.0f;
    float snlo_roq_440_f = 0.0f;
    float c_rv_f = 0.0f;
    float r_z1_cut_f = 0.0f;
    // Outer sphere pre-integrated moments
    std::array<double, 441> m0_ro{};
    std::array<double, 441> m1_ro{};
    std::array<double, 441> m2_ro{};
    std::array<double, 441> m0_rv{};
    std::array<double, 441> m1_rv{};
    std::array<double, 441> m2_rv{};
    std::array<double, 441> xi_rv_r{};  // MINTEGR(r * RV(r))
    double q_tot = 0.0;
    double p_tot = 0.0;
    double c_rv = 0.0;
    double r_z1_cut = 0.0;
    double r_rsc_free = 6.5;
};

inline void build_species_cubic_tables(SpeciesData &sp) {
    const double *rad = sp.rad.data();
    const double crv = sp.c_rv;
    std::array<double, 441> rv_adj{}, roq_adj{};
    for (int j = 0; j < 441; ++j) {
        // Subtract linear asymptotic c_rv * rad[j] so FP32 cubic coeffs stay exact at large r
        rv_adj[j] = sp.snlo_rv[j] - crv * rad[j];
        roq_adj[j] = sp.snlo_roq[j];
        sp.rad_f[j] = static_cast<float>(rad[j]);
    }
    sp.snlo_rv_439_f = static_cast<float>(sp.snlo_rv[439]);
    sp.snlo_rv_440_f = static_cast<float>(sp.snlo_rv[440]);
    sp.snlo_roq_439_f = static_cast<float>(sp.snlo_roq[439]);
    sp.snlo_roq_440_f = static_cast<float>(sp.snlo_roq[440]);
    sp.c_rv_f = static_cast<float>(sp.c_rv);
    sp.r_z1_cut_f = static_cast<float>(sp.r_z1_cut);

    auto fill_poly = [&](const double *z_full, const double *z_adj,
                         double *a0, double *a1, double *a2, double *a3,
                         float *a0f, float *a1f, float *a2f, float *a3f,
                         bool subtract_linear) {
        for (int idx = 1; idx <= 438; ++idx) {
            int s0, s1, s2, s3;
            double h, xref;
            if (idx >= 40 && (idx % 40) == 0) {
                s0 = idx - 2; s1 = idx; s2 = idx + 1; s3 = idx + 2;
                h = rad[idx + 1] - rad[idx];
                xref = rad[idx];
            } else if ((idx % 40) == 39 && idx < 439) {
                s0 = idx - 3; s1 = idx - 1; s2 = idx + 1; s3 = idx + 2;
                h = rad[idx + 2] - rad[idx + 1];
                xref = rad[idx - 1];
            } else {
                s0 = idx - 1; s1 = idx; s2 = idx + 1; s3 = idx + 2;
                h = rad[idx + 1] - rad[idx];
                xref = rad[idx];
            }
            sp.cubic_xref[idx] = xref;
            sp.cubic_xref_f[idx] = static_cast<float>(xref);
            const double ih = 1.0 / h;
            const double ih2 = ih * ih;
            const double ih3 = ih2 * ih;

            auto compute_c = [&](const double *z, double &o0, double &o1, double &o2, double &o3) {
                const double y0 = z[s0], y1 = z[s1], y2 = z[s2], y3 = z[s3];
                const double k0 = -y0 / 6.0 + 0.5 * y1 - 0.5 * y2 + y3 / 6.0;
                const double k2 =  0.5 * y0 - y1 + 0.5 * y2;
                const double k1 = -y0 / 3.0 - 0.5 * y1 + y2 - y3 / 6.0;
                const double k3 =  y1;
                o0 = k3;
                o1 = k1 * ih;
                o2 = k2 * ih2;
                o3 = k0 * ih3;
            };
            compute_c(z_full, a0[idx], a1[idx], a2[idx], a3[idx]);
            if (subtract_linear) {
                double f0, f1, f2, f3;
                compute_c(z_adj, f0, f1, f2, f3);
                a0f[idx] = static_cast<float>(f0);
                a1f[idx] = static_cast<float>(f1);
                a2f[idx] = static_cast<float>(f2);
                a3f[idx] = static_cast<float>(f3);
            } else {
                a0f[idx] = static_cast<float>(a0[idx]);
                a1f[idx] = static_cast<float>(a1[idx]);
                a2f[idx] = static_cast<float>(a2[idx]);
                a3f[idx] = static_cast<float>(a3[idx]);
            }
        }
    };
    fill_poly(sp.snlo_rv.data(), rv_adj.data(),
              sp.rv_a0.data(), sp.rv_a1.data(), sp.rv_a2.data(), sp.rv_a3.data(),
              sp.rv_a0_f.data(), sp.rv_a1_f.data(), sp.rv_a2_f.data(), sp.rv_a3_f.data(),
              true);
    fill_poly(sp.snlo_roq.data(), roq_adj.data(),
              sp.roq_a0.data(), sp.roq_a1.data(), sp.roq_a2.data(), sp.roq_a3.data(),
              sp.roq_a0_f.data(), sp.roq_a1_f.data(), sp.roq_a2_f.data(), sp.roq_a3_f.data(),
              false);
}

inline int minterp_find_idx_f32(float x, const float *rad_f) {
    float h0 = rad_f[1];
    float scaled = x / (40.0f * h0) + 1.0f;
    uint32_t bits = 0;
    std::memcpy(&bits, &scaled, sizeof(uint32_t));
    int b = static_cast<int>(bits >> 23) - 127;
    if (b < 0) b = 0;
    if (b > 10) b = 10;
    while (b > 0 && x < rad_f[40 * b]) --b;
    while (b < 10 && x >= rad_f[40 * (b + 1)]) ++b;
    int base = 40 * b;
    float hb = h0 * static_cast<float>(1 << b);
    int off = static_cast<int>((x - rad_f[base]) / hb);
    if (off < 0) off = 0;
    if (off > 39) off = 39;
    int idx = base + off;
    if (idx < 1) idx = 1;
    if (idx > 438) idx = 438;
    while (idx > 1 && rad_f[idx] > x) --idx;
    while (idx < 438 && rad_f[idx + 1] <= x) ++idx;
    return idx;
}

inline void eval_minterp_single_f32(float x, int &idx, const SpeciesData &spb, bool do_roq,
                                    float &out_rv, float &out_roq) {
    const float *rad_f = spb.rad_f.data();
    if (x < rad_f[1]) { out_rv = 0.0f; out_roq = 0.0f; return; }
    if (x > rad_f[439]) { out_rv = spb.snlo_rv_440_f; out_roq = do_roq ? spb.snlo_roq_440_f : 0.0f; return; }
    if (x == rad_f[439]) { out_rv = spb.snlo_rv_439_f; out_roq = do_roq ? spb.snlo_roq_439_f : 0.0f; return; }
    while (idx > 1 && rad_f[idx] > x) --idx;
    while (idx < 438 && rad_f[idx + 1] <= x) ++idx;
    float t = x - spb.cubic_xref_f[idx];
    out_rv = spb.c_rv_f * x +
             (spb.rv_a0_f[idx] + t * (spb.rv_a1_f[idx] + t * (spb.rv_a2_f[idx] + t * spb.rv_a3_f[idx])));
    if (do_roq) {
        out_roq = spb.roq_a0_f[idx] + t * (spb.roq_a1_f[idx] + t * (spb.roq_a2_f[idx] + t * spb.roq_a3_f[idx]));
    } else {
        out_roq = 0.0f;
    }
}

inline void minterp_diff_scalar_f32(float d, float rj, const SpeciesData &spb, bool do_roq,
                                    int &idx_p, int &idx_m, float &diff_rv, float &diff_roq) {
    const float xp = d + rj;
    const float xm = std::abs(d - rj);
    const float *rad_f = spb.rad_f.data();
    if (xp < rad_f[439] && xm >= rad_f[1]) {
        while (idx_p > 1 && rad_f[idx_p] > xp) --idx_p;
        while (idx_p < 438 && rad_f[idx_p + 1] <= xp) ++idx_p;
        while (idx_m > 1 && rad_f[idx_m] > xm) --idx_m;
        while (idx_m < 438 && rad_f[idx_m + 1] <= xm) ++idx_m;
        if (idx_p == idx_m) {
            float dx = 2.0f * std::min(d, rj);
            float xr = spb.cubic_xref_f[idx_m];
            float tm = (d >= rj) ? ((d - xr) - rj) : ((rj - xr) - d);
            float tp = tm + dx;
            float s = tp + tm;
            float q = tp * tp + tp * tm + tm * tm;
            diff_rv = dx * (spb.rv_a1_f[idx_m] + s * spb.rv_a2_f[idx_m] + q * spb.rv_a3_f[idx_m]) +
                      spb.c_rv_f * dx;
            diff_roq = do_roq ? (dx * (spb.roq_a1_f[idx_m] + s * spb.roq_a2_f[idx_m] + q * spb.roq_a3_f[idx_m])) : 0.0f;
            return;
        }
        float tp = xp - spb.cubic_xref_f[idx_p];
        float tm = xm - spb.cubic_xref_f[idx_m];
        float v1_rv = spb.c_rv_f * xp +
            (spb.rv_a0_f[idx_p] + tp * (spb.rv_a1_f[idx_p] + tp * (spb.rv_a2_f[idx_p] + tp * spb.rv_a3_f[idx_p])));
        float v2_rv = spb.c_rv_f * xm +
            (spb.rv_a0_f[idx_m] + tm * (spb.rv_a1_f[idx_m] + tm * (spb.rv_a2_f[idx_m] + tm * spb.rv_a3_f[idx_m])));
        diff_rv = v1_rv - v2_rv;
        if (do_roq) {
            float v1_ro = spb.roq_a0_f[idx_p] + tp * (spb.roq_a1_f[idx_p] + tp * (spb.roq_a2_f[idx_p] + tp * spb.roq_a3_f[idx_p]));
            float v2_ro = spb.roq_a0_f[idx_m] + tm * (spb.roq_a1_f[idx_m] + tm * (spb.roq_a2_f[idx_m] + tm * spb.roq_a3_f[idx_m]));
            diff_roq = v1_ro - v2_ro;
        } else {
            diff_roq = 0.0f;
        }
        return;
    }
    float v1_rv, v1_ro, v2_rv, v2_ro;
    eval_minterp_single_f32(xp, idx_p, spb, do_roq, v1_rv, v1_ro);
    eval_minterp_single_f32(xm, idx_m, spb, do_roq, v2_rv, v2_ro);
    diff_rv = v1_rv - v2_rv;
    diff_roq = do_roq ? (v1_ro - v2_ro) : 0.0f;
}

struct SpeciesCacheKey {
    int z;
    int ihole;
    uint64_t xion_bits;
    bool zero_alphap;
    uint64_t z1_tol_bits;
    bool operator==(const SpeciesCacheKey &o) const {
        return z == o.z && ihole == o.ihole && xion_bits == o.xion_bits &&
               zero_alphap == o.zero_alphap && z1_tol_bits == o.z1_tol_bits;
    }
};
inline std::mutex g_species_cache_mutex;
inline std::vector<std::pair<SpeciesCacheKey, std::shared_ptr<const SpeciesData>>> g_species_cache;

struct CoreWfCacheEntry {
    int zabs;
    int ihole;
    int kmx0;
    std::vector<double> rx;
    std::vector<double> cwfx;
};
inline std::mutex g_corewf_cache_mutex;
inline std::vector<CoreWfCacheEntry> g_corewf_cache;

struct Vec3 {
    double x, y, z;
};

// Flat 3D dense cell grid + contiguous cell-sorted SoA positions (fallback map for huge bounding boxes)
struct SpatialGrid {
    double cell_size = 6.0;
    double inv_cell = 1.0 / 6.0;
    struct MultipoleNode {
        double minx = 0, maxx = 0, miny = 0, maxy = 0, minz = 0, maxz = 0;
        double q_sum = 0.0, q_abs = 0.0;
        double cx = 0.0, cy = 0.0, cz = 0.0;
        double rho = 0.0;
        double px = 0.0, py = 0.0, pz = 0.0;
        double mxx = 0.0, mxy = 0.0, mxz = 0.0, myy = 0.0, myz = 0.0, mzz = 0.0;
        double tr_m = 0.0;
        bool has_nonzero_crv = false;
    };
    struct Cell : MultipoleNode {
        int ix = 0, iy = 0, iz = 0;
        int start = 0, end = 0;
    };
    struct MacroCell : MultipoleNode {
        std::vector<int> child_cells;
    };
    std::vector<Cell> cells;
    std::vector<MacroCell> macro_cells;
    std::vector<double> gx, gy, gz, gcrv;
    std::vector<int> gsp, gorig;
    double cl_minx = 0.0, cl_maxx = 0.0;
    double cl_miny = 0.0, cl_maxy = 0.0;
    double cl_minz = 0.0, cl_maxz = 0.0;
    bool use_dense = false;
    int min_ix = 0, min_iy = 0, min_iz = 0;
    int dim_x = 0, dim_y = 0, dim_z = 0;
    std::vector<int> dense_cid;
    std::unordered_map<uint64_t, int> cell_lookup;

    static inline uint64_t pack_key(int ix, int iy, int iz) {
        uint64_t ux = static_cast<uint64_t>(static_cast<uint32_t>(ix + (1 << 20))) & 0x1fffffULL;
        uint64_t uy = static_cast<uint64_t>(static_cast<uint32_t>(iy + (1 << 20))) & 0x1fffffULL;
        uint64_t uz = static_cast<uint64_t>(static_cast<uint32_t>(iz + (1 << 20))) & 0x1fffffULL;
        return (ux << 42) | (uy << 21) | uz;
    }

    void build(const std::vector<Vec3> &pos, const std::vector<int> &atom_sp, double h) {
        cell_size = std::max(1.0, h);
        inv_cell = 1.0 / cell_size;
        int n = static_cast<int>(pos.size());
        struct Item {
            uint64_t key;
            int ix, iy, iz;
            int idx;
        };
        std::vector<Item> items(n);
        int lo_ix = std::numeric_limits<int>::max(), hi_ix = std::numeric_limits<int>::min();
        int lo_iy = std::numeric_limits<int>::max(), hi_iy = std::numeric_limits<int>::min();
        int lo_iz = std::numeric_limits<int>::max(), hi_iz = std::numeric_limits<int>::min();
        for (int i = 0; i < n; ++i) {
            int ix = static_cast<int>(std::floor(pos[i].x * inv_cell));
            int iy = static_cast<int>(std::floor(pos[i].y * inv_cell));
            int iz = static_cast<int>(std::floor(pos[i].z * inv_cell));
            lo_ix = std::min(lo_ix, ix); hi_ix = std::max(hi_ix, ix);
            lo_iy = std::min(lo_iy, iy); hi_iy = std::max(hi_iy, iy);
            lo_iz = std::min(lo_iz, iz); hi_iz = std::max(hi_iz, iz);
            items[i] = {pack_key(ix, iy, iz), ix, iy, iz, i};
        }
        std::sort(items.begin(), items.end(), [](const Item &a, const Item &b) {
            return a.key < b.key;
        });

        cells.clear();
        gx.resize(n);
        gy.resize(n);
        gz.resize(n);
        gsp.resize(n);
        gorig.resize(n);
        cell_lookup.clear();
        dense_cid.clear();

        min_ix = lo_ix; min_iy = lo_iy; min_iz = lo_iz;
        dim_x = hi_ix - lo_ix + 1;
        dim_y = hi_iy - lo_iy + 1;
        dim_z = hi_iz - lo_iz + 1;
        uint64_t grid_vol = static_cast<uint64_t>(dim_x) * static_cast<uint64_t>(dim_y) * static_cast<uint64_t>(dim_z);
        use_dense = (n > 0 && grid_vol <= 262144ULL);
        if (use_dense) {
            dense_cid.assign(static_cast<size_t>(grid_vol), -1);
        } else {
            cell_lookup.reserve(n);
        }

        int i = 0;
        while (i < n) {
            uint64_t k = items[i].key;
            int j = i;
            Cell c;
            c.ix = items[i].ix;
            c.iy = items[i].iy;
            c.iz = items[i].iz;
            c.start = i;
            c.minx = c.maxx = pos[items[i].idx].x;
            c.miny = c.maxy = pos[items[i].idx].y;
            c.minz = c.maxz = pos[items[i].idx].z;
            while (j < n && items[j].key == k) {
                int aidx = items[j].idx;
                const auto &p = pos[aidx];
                gx[j] = p.x;
                gy[j] = p.y;
                gz[j] = p.z;
                gsp[j] = atom_sp[aidx];
                gorig[j] = aidx;
                if (p.x < c.minx) c.minx = p.x;
                if (p.x > c.maxx) c.maxx = p.x;
                if (p.y < c.miny) c.miny = p.y;
                if (p.y > c.maxy) c.maxy = p.y;
                if (p.z < c.minz) c.minz = p.z;
                if (p.z > c.maxz) c.maxz = p.z;
                ++j;
            }
            c.end = j;
            int cid = static_cast<int>(cells.size());
            cells.push_back(c);
            if (use_dense) {
                size_t d_idx = (static_cast<size_t>(c.ix - min_ix) * dim_y +
                                static_cast<size_t>(c.iy - min_iy)) * dim_z +
                               static_cast<size_t>(c.iz - min_iz);
                dense_cid[d_idx] = cid;
            } else {
                cell_lookup[k] = cid;
            }
            i = j;
        }
    }

    template <typename Fn>
    void query_sphere_d2(Vec3 center, double radius, Fn &&cb) const {
        const double r2 = radius * radius;
        const double cx0 = center.x, cy0 = center.y, cz0 = center.z;
        int kstep = static_cast<int>(std::ceil(radius * inv_cell)) + 1;
        uint64_t stencil_vol = static_cast<uint64_t>(2 * kstep + 1);
        stencil_vol = stencil_vol * stencil_vol * stencil_vol;
        auto scan_cell = [&](const Cell &c) {
            double qx = (cx0 < c.minx) ? c.minx - cx0 : (cx0 > c.maxx ? cx0 - c.maxx : 0.0);
            double qy = (cy0 < c.miny) ? c.miny - cy0 : (cy0 > c.maxy ? cy0 - c.maxy : 0.0);
            double qz = (cz0 < c.minz) ? c.minz - cz0 : (cz0 > c.maxz ? cz0 - c.maxz : 0.0);
            if (qx * qx + qy * qy + qz * qz > r2) return;
            int idx = c.start;
#if defined(__AVX2__) && defined(__FMA__)
            const __m256d vcx = _mm256_set1_pd(cx0), vcy = _mm256_set1_pd(cy0), vcz = _mm256_set1_pd(cz0);
            const __m256d vr2 = _mm256_set1_pd(r2);
            for (; idx + 4 <= c.end; idx += 4) {
                __m256d rx = _mm256_sub_pd(_mm256_loadu_pd(gx.data() + idx), vcx);
                __m256d ry = _mm256_sub_pd(_mm256_loadu_pd(gy.data() + idx), vcy);
                __m256d rz = _mm256_sub_pd(_mm256_loadu_pd(gz.data() + idx), vcz);
                __m256d vd2 = _mm256_fmadd_pd(rz, rz, _mm256_fmadd_pd(ry, ry, _mm256_mul_pd(rx, rx)));
                int mask = _mm256_movemask_pd(_mm256_cmp_pd(vd2, vr2, _CMP_LE_OQ));
                if (mask == 0) continue;
                alignas(32) double d2v[4];
                _mm256_store_pd(d2v, vd2);
                while (mask) {
                    int b = __builtin_ctz(mask);
                    mask &= (mask - 1);
                    cb(gorig[idx + b], gsp[idx + b], d2v[b]);
                }
            }
#endif
            for (; idx < c.end; ++idx) {
                double rx = gx[idx] - cx0;
                double ry = gy[idx] - cy0;
                double rz = gz[idx] - cz0;
                double d2 = rx * rx + ry * ry + rz * rz;
                if (d2 <= r2) cb(gorig[idx], gsp[idx], d2);
            }
        };
        if (stencil_vol < cells.size()) {
            int cx = static_cast<int>(std::floor(cx0 * inv_cell));
            int cy = static_cast<int>(std::floor(cy0 * inv_cell));
            int cz = static_cast<int>(std::floor(cz0 * inv_cell));
            if (use_dense) {
                int x_lo = std::max(min_ix, cx - kstep);
                int x_hi = std::min(min_ix + dim_x - 1, cx + kstep);
                int y_lo = std::max(min_iy, cy - kstep);
                int y_hi = std::min(min_iy + dim_y - 1, cy + kstep);
                int z_lo = std::max(min_iz, cz - kstep);
                int z_hi = std::min(min_iz + dim_z - 1, cz + kstep);
                for (int ix = x_lo; ix <= x_hi; ++ix) {
                    const size_t xoff = static_cast<size_t>(ix - min_ix) * dim_y;
                    for (int iy = y_lo; iy <= y_hi; ++iy) {
                        const size_t yoff = (xoff + static_cast<size_t>(iy - min_iy)) * dim_z;
                        for (int iz = z_lo; iz <= z_hi; ++iz) {
                            int cid = dense_cid[yoff + static_cast<size_t>(iz - min_iz)];
                            if (cid >= 0) scan_cell(cells[cid]);
                        }
                    }
                }
            } else {
                for (int dx = -kstep; dx <= kstep; ++dx) {
                    for (int dy = -kstep; dy <= kstep; ++dy) {
                        for (int dz = -kstep; dz <= kstep; ++dz) {
                            auto it = cell_lookup.find(pack_key(cx + dx, cy + dy, cz + dz));
                            if (it != cell_lookup.end()) scan_cell(cells[it->second]);
                        }
                    }
                }
            }
        } else {
            for (const Cell &c : cells) scan_cell(c);
        }
    }

    static inline double aabb_min_dist_sq(double cx0, double cy0, double cz0,
                                          double minx, double maxx,
                                          double miny, double maxy,
                                          double minz, double maxz) {
        double qx = (cx0 < minx) ? (minx - cx0) : (cx0 > maxx ? (cx0 - maxx) : 0.0);
        double qy = (cy0 < miny) ? (miny - cy0) : (cy0 > maxy ? (cy0 - maxy) : 0.0);
        double qz = (cz0 < minz) ? (minz - cz0) : (cz0 > maxz ? (cz0 - maxz) : 0.0);
        return qx * qx + qy * qy + qz * qz;
    }

    static inline double aabb_max_dist_sq(double cx0, double cy0, double cz0,
                                          double minx, double maxx,
                                          double miny, double maxy,
                                          double minz, double maxz) {
        double mx = std::max(cx0 - minx, maxx - cx0);
        double my = std::max(cy0 - miny, maxy - cy0);
        double mz = std::max(cz0 - minz, maxz - cz0);
        return mx * mx + my * my + mz * mz;
    }

    static inline bool eval_multipole_zone2(const MultipoleNode &n,
                                            double px0, double py0, double pz0,
                                            double &tail_acc) {
        if (!n.has_nonzero_crv) return true;
        const double Rx = px0 - n.cx;
        const double Ry = py0 - n.cy;
        const double Rz = pz0 - n.cz;
        const double R2 = Rx * Rx + Ry * Ry + Rz * Rz;
        const double R = std::sqrt(R2);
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

    inline double accum_cell_z2_exact(const Cell &c, double cx0, double cy0, double cz0) const {
        double loc_acc = 0.0;
        int idx = c.start;
        const int end = c.end;
#if defined(__AVX2__) && defined(__FMA__)
        const __m256d vcx = _mm256_set1_pd(cx0);
        const __m256d vcy = _mm256_set1_pd(cy0);
        const __m256d vcz = _mm256_set1_pd(cz0);
        __m256d vacc = _mm256_setzero_pd();
        for (; idx + 4 <= end; idx += 4) {
            __m256d rx = _mm256_sub_pd(_mm256_loadu_pd(gx.data() + idx), vcx);
            __m256d ry = _mm256_sub_pd(_mm256_loadu_pd(gy.data() + idx), vcy);
            __m256d rz = _mm256_sub_pd(_mm256_loadu_pd(gz.data() + idx), vcz);
            __m256d d2 = _mm256_fmadd_pd(rz, rz, _mm256_fmadd_pd(ry, ry, _mm256_mul_pd(rx, rx)));
            __m256d d = _mm256_sqrt_pd(d2);
            __m256d q = _mm256_loadu_pd(gcrv.data() + idx);
            vacc = _mm256_add_pd(vacc, _mm256_div_pd(q, d));
        }
        alignas(32) double tmp[4];
        _mm256_store_pd(tmp, vacc);
        loc_acc = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
#endif
        for (; idx < end; ++idx) {
            const double rx = gx[idx] - cx0;
            const double ry = gy[idx] - cy0;
            const double rz = gz[idx] - cz0;
            loc_acc += gcrv[idx] / std::sqrt(rx * rx + ry * ry + rz * rz);
        }
        return loc_acc;
    }

    template <typename AtomIdxRange>
    void compute_multipole_moments(MultipoleNode &n, const AtomIdxRange &cell_ids,
                                   const std::vector<double> &sp_crv) const {
        n.q_sum = 0.0;
        n.q_abs = 0.0;
        n.cx = n.cy = n.cz = 0.0;
        n.rho = 0.0;
        n.px = n.py = n.pz = 0.0;
        n.mxx = n.mxy = n.mxz = n.myy = n.myz = n.mzz = 0.0;
        n.tr_m = 0.0;
        n.has_nonzero_crv = false;
        double qx_sum = 0.0, qy_sum = 0.0, qz_sum = 0.0;
        double gx_sum = 0.0, gy_sum = 0.0, gz_sum = 0.0;
        int count = 0;
        for (int cid : cell_ids) {
            const Cell &fc = cells[cid];
            for (int idx = fc.start; idx < fc.end; ++idx) {
                const double q = sp_crv[gsp[idx]];
                if (std::abs(q) > 1.0e-12) n.has_nonzero_crv = true;
                n.q_sum += q;
                n.q_abs += std::abs(q);
                qx_sum += q * gx[idx];
                qy_sum += q * gy[idx];
                qz_sum += q * gz[idx];
                gx_sum += gx[idx];
                gy_sum += gy[idx];
                gz_sum += gz[idx];
                ++count;
            }
        }
        if (count == 0 || !n.has_nonzero_crv) return;
        if (std::abs(n.q_sum) > 1.0e-12) {
            const double inv_q = 1.0 / n.q_sum;
            n.cx = qx_sum * inv_q;
            n.cy = qy_sum * inv_q;
            n.cz = qz_sum * inv_q;
        } else {
            const double inv_cnt = 1.0 / static_cast<double>(count);
            n.cx = gx_sum * inv_cnt;
            n.cy = gy_sum * inv_cnt;
            n.cz = gz_sum * inv_cnt;
        }
        double max_d2 = 0.0;
        for (int cid : cell_ids) {
            const Cell &fc = cells[cid];
            for (int idx = fc.start; idx < fc.end; ++idx) {
                const double q = sp_crv[gsp[idx]];
                const double dx = gx[idx] - n.cx;
                const double dy = gy[idx] - n.cy;
                const double dz = gz[idx] - n.cz;
                const double d2 = dx * dx + dy * dy + dz * dz;
                if (d2 > max_d2) max_d2 = d2;
                n.px += q * dx;
                n.py += q * dy;
                n.pz += q * dz;
                n.mxx += q * dx * dx;
                n.mxy += q * dx * dy;
                n.mxz += q * dx * dz;
                n.myy += q * dy * dy;
                n.myz += q * dy * dz;
                n.mzz += q * dz * dz;
            }
        }
        n.rho = std::sqrt(max_d2);
        n.tr_m = n.mxx + n.myy + n.mzz;
    }

    void tag_cell_crv(const std::vector<double> &sp_crv) {
        macro_cells.clear();
        gcrv.resize(gx.size());
        for (size_t idx = 0; idx < gsp.size(); ++idx) {
            gcrv[idx] = sp_crv[gsp[idx]];
        }
        if (cells.empty()) {
            cl_minx = cl_maxx = cl_miny = cl_maxy = cl_minz = cl_maxz = 0.0;
            return;
        }
        cl_minx = cl_miny = cl_minz = std::numeric_limits<double>::max();
        cl_maxx = cl_maxy = cl_maxz = -std::numeric_limits<double>::max();
        std::unordered_map<uint64_t, int> mc_map;
        mc_map.reserve(cells.size() / 4 + 16);
        int single_id[1];
        for (int cid = 0; cid < static_cast<int>(cells.size()); ++cid) {
            Cell &c = cells[cid];
            cl_minx = std::min(cl_minx, c.minx);
            cl_maxx = std::max(cl_maxx, c.maxx);
            cl_miny = std::min(cl_miny, c.miny);
            cl_maxy = std::max(cl_maxy, c.maxy);
            cl_minz = std::min(cl_minz, c.minz);
            cl_maxz = std::max(cl_maxz, c.maxz);
            single_id[0] = cid;
            compute_multipole_moments(c, single_id, sp_crv);
            const uint64_t mkey = pack_key(c.ix >> 1, c.iy >> 1, c.iz >> 1);
            auto [it, inserted] = mc_map.emplace(mkey, static_cast<int>(macro_cells.size()));
            if (inserted) {
                MacroCell mc;
                mc.minx = c.minx; mc.maxx = c.maxx;
                mc.miny = c.miny; mc.maxy = c.maxy;
                mc.minz = c.minz; mc.maxz = c.maxz;
                mc.child_cells.push_back(cid);
                macro_cells.push_back(std::move(mc));
            } else {
                MacroCell &mc = macro_cells[it->second];
                mc.minx = std::min(mc.minx, c.minx);
                mc.maxx = std::max(mc.maxx, c.maxx);
                mc.miny = std::min(mc.miny, c.miny);
                mc.maxy = std::max(mc.maxy, c.maxy);
                mc.minz = std::min(mc.minz, c.minz);
                mc.maxz = std::max(mc.maxz, c.maxz);
                mc.child_cells.push_back(cid);
            }
        }
        for (MacroCell &mc : macro_cells) {
            compute_multipole_moments(mc, mc.child_cells, sp_crv);
        }
    }

    void accum_zone2_multipole(Vec3 center, double radius,
                               double max_z1_lim, double &tail_acc) const {
        const double r2 = radius * radius;
        const double cx0 = center.x, cy0 = center.y, cz0 = center.z;
        const double z1_lim_pad = max_z1_lim + 1.0e-9;
        const double z1_lim2 = z1_lim_pad * z1_lim_pad;

        auto eval_cell_direct_z2 = [&](const Cell &c) {
            for (int idx = c.start; idx < c.end; ++idx) {
                const double q = gcrv[idx];
                if (q == 0.0) continue;
                const double rx = gx[idx] - cx0;
                const double ry = gy[idx] - cy0;
                const double rz = gz[idx] - cz0;
                const double d2 = rx * rx + ry * ry + rz * rz;
                if (d2 > z1_lim2 && d2 <= r2) {
                    tail_acc += q / std::sqrt(d2);
                }
            }
        };

        for (const MacroCell &mc : macro_cells) {
            if (!mc.has_nonzero_crv) continue;
            const double d2_min = aabb_min_dist_sq(cx0, cy0, cz0, mc.minx, mc.maxx, mc.miny, mc.maxy, mc.minz, mc.maxz);
            if (d2_min > r2) continue;
            const double d2_max = aabb_max_dist_sq(cx0, cy0, cz0, mc.minx, mc.maxx, mc.miny, mc.maxy, mc.minz, mc.maxz);
            if (d2_max <= z1_lim2) continue;
            if (d2_min > z1_lim2 && d2_max <= r2) {
                if (eval_multipole_zone2(mc, cx0, cy0, cz0, tail_acc)) continue;
            }
            for (int cid : mc.child_cells) {
                const Cell &c = cells[cid];
                if (!c.has_nonzero_crv) continue;
                const double cd2_min = aabb_min_dist_sq(cx0, cy0, cz0, c.minx, c.maxx, c.miny, c.maxy, c.minz, c.maxz);
                if (cd2_min > r2) continue;
                const double cd2_max = aabb_max_dist_sq(cx0, cy0, cz0, c.minx, c.maxx, c.miny, c.maxy, c.minz, c.maxz);
                if (cd2_max <= z1_lim2) continue;
                if (cd2_min > z1_lim2 && cd2_max <= r2) {
                    if (eval_multipole_zone2(c, cx0, cy0, cz0, tail_acc)) continue;
                    tail_acc += accum_cell_z2_exact(c, cx0, cy0, cz0);
                    continue;
                }
                eval_cell_direct_z2(c);
            }
        }
    }

    template <typename Fn>
    void query_csr_zones(Vec3 center, double radius,
                         double max_z1_lim, double min_z2_hi,
                         double &tail_acc, Fn &&cb) const {
        const double r2 = radius * radius;
        const double cx0 = center.x, cy0 = center.y, cz0 = center.z;
        const bool can_skip_z2 = (max_z1_lim < min_z2_hi);
        const double z1_lim_pad = max_z1_lim + 1.0e-9;
        const double z1_lim2 = z1_lim_pad * z1_lim_pad;
        const double z2_hi_pad = std::max(0.0, min_z2_hi - 1.0e-9);
        const double z2_hi2 = std::min(r2, z2_hi_pad * z2_hi_pad);

        auto scan_fine_cell = [&](const Cell &c) {
            const double d2_min = aabb_min_dist_sq(cx0, cy0, cz0, c.minx, c.maxx, c.miny, c.maxy, c.minz, c.maxz);
            if (d2_min > r2) return;
            if (can_skip_z2 && d2_min > z1_lim2) {
                const double d2_max = aabb_max_dist_sq(cx0, cy0, cz0, c.minx, c.maxx, c.miny, c.maxy, c.minz, c.maxz);
                if (d2_max < z2_hi2) {
                    if (eval_multipole_zone2(c, cx0, cy0, cz0, tail_acc)) return;
                    tail_acc += accum_cell_z2_exact(c, cx0, cy0, cz0);
                    return;
                }
            }
            int idx = c.start;
#if defined(__AVX2__) && defined(__FMA__)
            const __m256d vcx = _mm256_set1_pd(cx0), vcy = _mm256_set1_pd(cy0), vcz = _mm256_set1_pd(cz0);
            const __m256d vr2 = _mm256_set1_pd(r2);
            for (; idx + 4 <= c.end; idx += 4) {
                __m256d rx = _mm256_sub_pd(_mm256_loadu_pd(gx.data() + idx), vcx);
                __m256d ry = _mm256_sub_pd(_mm256_loadu_pd(gy.data() + idx), vcy);
                __m256d rz = _mm256_sub_pd(_mm256_loadu_pd(gz.data() + idx), vcz);
                __m256d vd2 = _mm256_fmadd_pd(rz, rz, _mm256_fmadd_pd(ry, ry, _mm256_mul_pd(rx, rx)));
                int mask = _mm256_movemask_pd(_mm256_cmp_pd(vd2, vr2, _CMP_LE_OQ));
                if (mask == 0) continue;
                alignas(32) double d2v[4];
                _mm256_store_pd(d2v, vd2);
                while (mask) {
                    int b = __builtin_ctz(mask);
                    mask &= (mask - 1);
                    cb(gorig[idx + b], gsp[idx + b], d2v[b]);
                }
            }
#endif
            for (; idx < c.end; ++idx) {
                const double rx = gx[idx] - cx0;
                const double ry = gy[idx] - cy0;
                const double rz = gz[idx] - cz0;
                const double d2 = rx * rx + ry * ry + rz * rz;
                if (d2 <= r2) cb(gorig[idx], gsp[idx], d2);
            }
        };

        for (const MacroCell &mc : macro_cells) {
            const double d2_min = aabb_min_dist_sq(cx0, cy0, cz0, mc.minx, mc.maxx, mc.miny, mc.maxy, mc.minz, mc.maxz);
            if (d2_min > r2) continue;
            if (can_skip_z2 && d2_min > z1_lim2) {
                const double d2_max = aabb_max_dist_sq(cx0, cy0, cz0, mc.minx, mc.maxx, mc.miny, mc.maxy, mc.minz, mc.maxz);
                if (d2_max < z2_hi2) {
                    if (eval_multipole_zone2(mc, cx0, cy0, cz0, tail_acc)) continue;
                }
            }
            for (int cid : mc.child_cells) {
                scan_fine_cell(cells[cid]);
            }
        }
    }

    template <typename Fn>
    void query_sphere(const std::vector<Vec3> &, Vec3 center, double radius, Fn &&cb) const {
        query_sphere_d2(center, radius, [&](int orig, int /*sp*/, double d2) {
            cb(orig, std::sqrt(d2));
        });
    }
};

inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline int64_t quant_dist(double d, double inv_tol) {
    return static_cast<int64_t>(std::llround(d * inv_tol));
}

struct ShellItem {
    int sp;
    int64_t qd;
    int mult;
    bool operator==(const ShellItem &o) const {
        return sp == o.sp && qd == o.qd && mult == o.mult;
    }
};

// Exact 7-point (or N-point) Lagrangian DINTERP matching phagen_scf.f
inline double dinterp(const double *r, const double *p, int n, double rs) {
    double ps = 0.0;
    for (int j = 0; j < n; ++j) {
        double term = 1.0;
        double denom = 1.0;
        for (int i = 0; i < n; ++i) {
            if (i == j) continue;
            denom *= (r[j] - r[i]);
            term *= (rs - r[i]);
        }
        ps += term * p[j] / denom;
    }
    return ps;
}

template <typename T>
inline void cinterp_complex(const double *r, const std::complex<double> *p, int n, double rs,
                            T &ps, T &dps, bool deriv) {
    ps = T(0.0, 0.0);
    dps = T(0.0, 0.0);
    for (int j = 0; j < n; ++j) {
        double term = 1.0;
        double denom = 1.0;
        double dterm = 0.0;
        for (int i = 0; i < n; ++i) {
            if (i == j) continue;
            denom *= (r[j] - r[i]);
            term *= (rs - r[i]);
            if (deriv) {
                double dt1 = 1.0;
                for (int k = 0; k < n; ++k) {
                    if (k == j || k == i) continue;
                    dt1 *= (rs - r[k]);
                }
                dterm += dt1;
            }
        }
        ps += (term / denom) * p[j];
        if (deriv) dps += (dterm / denom) * p[j];
    }
}

// Quadratic Lagrange interpolation CINTERP_QUAD matching VREL
inline void cinterp_quad(double x1, std::complex<double> y1,
                         double x2, std::complex<double> y2,
                         double x3, std::complex<double> y3,
                         double x4,
                         std::complex<double> &y4,
                         std::complex<double> &dy4,
                         std::complex<double> &d2y4) {
    std::complex<double> top = (y2 - y1) * (x3 * x3 - x2 * x2) - (y3 - y2) * (x2 * x2 - x1 * x1);
    double bottom = (x2 - x1) * (x3 * x3 - x2 * x2) - (x3 - x2) * (x2 * x2 - x1 * x1);
    std::complex<double> b = top / bottom;
    std::complex<double> a = ((y2 - y1) - b * (x2 - x1)) / (x2 * x2 - x1 * x1);
    std::complex<double> c = y3 - a * x3 * x3 - b * x3;
    y4 = a * x4 * x4 + b * x4 + c;
    dy4 = 2.0 * a * x4 + b;
    d2y4 = 2.0 * a;
}

inline void cinterp_quad_f32(float x1, std::complex<float> y1,
                             float x2, std::complex<float> y2,
                             float x3, std::complex<float> y3,
                             float x4,
                             std::complex<float> &y4,
                             std::complex<float> &dy4,
                             std::complex<float> &d2y4) {
    float u1 = x1 - x2;
    float u3 = x3 - x2;
    float inv_span = 1.0f / (u3 - u1);
    std::complex<float> s1 = (y2 - y1) * (-1.0f / u1);
    std::complex<float> s3 = (y3 - y2) * (1.0f / u3);
    std::complex<float> a = (s3 - s1) * inv_span;
    std::complex<float> b = (s1 * u3 - s3 * u1) * inv_span;
    float u = x4 - x2;
    y4 = y2 + u * (b + u * a);
    dy4 = b + 2.0f * u * a;
    d2y4 = 2.0f * a;
}

// HL F1/F2/F3 and adaptive 16-pt GAUSS matching phagen_scf.f
// phagen_scf.f:9070-9076 uses single-precision literals eps=1.e-3, eta=1.e-3, ot=1./3., sqr3=sqrt(3.)
constexpr double OT_VXC = static_cast<double>(1.0f / 3.0f);
constexpr double EPS_VXC = static_cast<double>(1.0e-3f);
constexpr double ETA_VXC = static_cast<double>(1.0e-3f);
inline double sqr3_vxc() {
    static const double val = static_cast<double>(std::sqrt(3.0f));
    return val;
}

struct HedinParams {
    double wp2, xk, e, eta2;
};

inline double f1_fn(double x, const HedinParams &hp) {
    double yi = 1.0 / x;
    double yi2 = yi * yi;
    double wq = std::sqrt(hp.wp2 + OT_VXC * yi2 + 0.25 * yi2 * yi2);
    double t1 = 0.5 * (hp.xk + yi) * (hp.xk + yi) - hp.e + wq;
    double t2 = 0.5 * (hp.xk - yi) * (hp.xk - yi) - hp.e + wq;
    double r = (t1 * t1 + hp.eta2) / (t2 * t2 + hp.eta2);
    return 0.5 * std::log(r) * yi / wq;
}

inline double f2_fn(double x, const HedinParams &hp) {
    double x2 = x * x;
    double wq = std::sqrt(hp.wp2 + OT_VXC * x2 + 0.25 * x2 * x2);
    double t1 = 0.5 - hp.e - wq;
    double t2 = 0.5 * (hp.xk - x) * (hp.xk - x) - hp.e - wq;
    double t3 = t2 + 2.0 * wq;
    double t4 = 0.5 - hp.e + wq;
    double r = ((t1 * t1 + hp.eta2) * (t3 * t3 + hp.eta2)) /
               ((t2 * t2 + hp.eta2) * (t4 * t4 + hp.eta2));
    return 0.5 * std::log(r) / (wq * x);
}

inline double f3_fn(double x, const HedinParams &hp) {
    double x2 = x * x;
    double wq = std::sqrt(hp.wp2 + OT_VXC * x2 + 0.25 * x2 * x2);
    double t1 = 0.5 * (hp.xk + x) * (hp.xk + x) - hp.e + wq;
    double t2 = 0.5 * (hp.xk - x) * (hp.xk - x) - hp.e + wq;
    double r = (t1 * t1 + hp.eta2) / (t2 * t2 + hp.eta2);
    return 0.5 * std::log(r) / (wq * x);
}

template <typename Func>
double gauss_adapt(Func &&f, double a, double b, double eps, const HedinParams &hp) {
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
    double gauss = 0.0;
    double cst = 0.005 / (b - a);
    double bb = a;
    while (true) {
        double aa = bb;
        bb = b;
        while (true) {
            double c1 = 0.5 * (bb + aa);
            double c2 = 0.5 * (bb - aa);
            double s8 = 0.0;
            for (int i = 0; i < 4; ++i) {
                double u = c2 * X[i];
                s8 += W[i] * (f(c1 + u, hp) + f(c1 - u, hp));
            }
            s8 *= c2;
            double s16 = 0.0;
            for (int i = 4; i < 12; ++i) {
                double u = c2 * X[i];
                s16 += W[i] * (f(c1 + u, hp) + f(c1 - u, hp));
            }
            s16 *= c2;
            if (std::abs(s16 - s8) <= eps * (1.0 + std::abs(s16))) {
                gauss += s16;
                if (bb == b) return gauss;
                break;
            }
            bb = c1;
            if (1.0 + std::abs(cst * c2) == 1.0) {
                return gauss + s16;
            }
        }
    }
}

inline void eval_hl_real(double rsp, double eken, int nedhlp, double &re_hl, double eps = EPS_VXC) {
    static const double a_hl = std::pow(4.0 / (9.0 * PI), OT_VXC);
    constexpr double eta2 = ETA_VXC * ETA_VXC;
    double ef = 1.0 / ((a_hl * rsp) * (a_hl * rsp));
    double xk = (eken < 0.0) ? 1.0 : std::sqrt(1.0 + eken / ef);
    double wp2 = 4.0 * a_hl * rsp / (3.0 * PI);
    double xk2 = xk * xk;
    double xkp = xk + 1.0;
    double xkm = xk - 1.0;
    double xkpi = 1.0 / xkp;
    double flg = std::log((xkp + eta2) / (xkm + eta2));
    double edxc = (1.0 - xk2) / xk * 0.5 * flg;
    double vedx = 1.5 * wp2 * (1.0 + edxc);
    double vsex = 0.0, vch = 0.0;
    if (nedhlp == 0) {
        HedinParams hp{wp2, xk, 0.5 * xk2, eta2};
        vsex = 0.75 * wp2 * wp2 / xk * gauss_adapt(f2_fn, xkm, xkp, eps, hp);
        double vch1 = gauss_adapt(f3_fn, 0.0, xkp, eps, hp);
        double vch2 = gauss_adapt(f1_fn, 0.0, xkpi, eps, hp);
        vch = 0.75 * wp2 * wp2 / xk * (vch1 + vch2);
    }
    re_hl = -ef * (vedx + vsex + vch);
}

inline double eval_hl_imag(double rsp, double eken) {
    static const double a_hl = std::pow(4.0 / (9.0 * PI), OT_VXC);
    const double sqr3 = sqr3_vxc();
    constexpr double ts2 = 729.0;
    constexpr double t2 = 32.0;

    double ef = 1.0 / ((a_hl * rsp) * (a_hl * rsp));
    double xk = (eken < 0.0) ? 1.0 : std::sqrt(1.0 + eken / ef);
    double wp2 = 4.0 * a_hl * rsp / (3.0 * PI);
    double wp = std::sqrt(wp2);
    double xk2 = xk * xk;

    double xkl = 0.0;
    if (wp2 < t2 / ts2) {
        double c1 = ts2 * wp2 / 16.0;
        double phi = std::acos(std::clamp(1.0 - c1, -1.0, 1.0));
        double phit = phi * OT_VXC;
        xkl = 1.0 + (2.0 / 9.0) * (-1.0 + std::cos(phit) + sqr3 * std::sin(phit));
    } else {
        double q = (16.0 - ts2 * wp2) / 54.0;
        double del = (ts2 * wp2 - t2) * wp2 / 4.0;
        double srdel = std::sqrt(std::max(0.0, del));
        double v2 = -q - srdel;
        double v1 = -q + srdel;
        xkl = 7.0 / 9.0 + OT_VXC * (std::pow(std::max(0.0, v1), OT_VXC) +
                                    std::copysign(std::pow(std::abs(v2), OT_VXC), v2));
    }
    if (xk <= xkl) return 0.0;
    double rad_m2 = 4.0 / 9.0 - 4.0 * wp2 + (xk2 - 1.0) * (xk2 - 1.0);
    double xm2 = -2.0 * OT_VXC + std::sqrt(std::max(0.0, rad_m2));
    double denom = 2.0 * (xk2 - OT_VXC) * (xk2 - OT_VXC) * (xk2 - OT_VXC);
    double c1 = (27.0 * xk2 * wp2) / denom;
    double phi = std::acos(std::clamp(1.0 - c1, -1.0, 1.0));
    double phit = OT_VXC * phi;
    double xk1 = (1.0 - std::cos(phit) + sqr3 * std::sin(phit)) * (xk2 - OT_VXC) / (3.0 * xk);
    double xk12 = xk1 * xk1;
    double an = xm2 * (xk12 * (1.0 - 3.0 * wp) + 6.0 * wp * (wp + xk * xk1));
    double ad = xk12 * (xm2 + 3.0 * wp * (xk2 - 1.0 + 2.0 * wp));
    return ef * (3.0 * PI / 8.0 * (wp * wp * wp) / xk * std::log(an / ad));
}

#if defined(__AVX2__) && defined(__FMA__)
inline __m256 fast_log_ps_avx2(__m256 x) {
    const __m256i magic = _mm256_set1_epi32(0x3f3504f3);
    const __m256i exp_bias = _mm256_set1_epi32(127);
    const __m256i mant_mask = _mm256_set1_epi32(0x007fffff);
    const __m256i one_bias = _mm256_set1_epi32(0x3f800000);
    __m256i ix = _mm256_castps_si256(x);
    __m256i adj = _mm256_add_epi32(ix, _mm256_sub_epi32(one_bias, magic));
    __m256i e_i = _mm256_sub_epi32(_mm256_srli_epi32(adj, 23), exp_bias);
    __m256 e_f = _mm256_cvtepi32_ps(e_i);
    __m256 m = _mm256_castsi256_ps(_mm256_add_epi32(_mm256_and_si256(adj, mant_mask), magic));
    __m256 one = _mm256_set1_ps(1.0f);
    __m256 u = _mm256_div_ps(_mm256_sub_ps(m, one), _mm256_add_ps(m, one));
    __m256 u2 = _mm256_mul_ps(u, u);
    __m256 poly = _mm256_set1_ps(1.0f / 9.0f);
    poly = _mm256_fmadd_ps(poly, u2, _mm256_set1_ps(1.0f / 7.0f));
    poly = _mm256_fmadd_ps(poly, u2, _mm256_set1_ps(1.0f / 5.0f));
    poly = _mm256_fmadd_ps(poly, u2, _mm256_set1_ps(1.0f / 3.0f));
    poly = _mm256_fmadd_ps(poly, u2, one);
    __m256 ln_m = _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(2.0f), u), poly);
    return _mm256_fmadd_ps(e_f, _mm256_set1_ps(0.6931471805599453f), ln_m);
}

inline float hsum_ps_avx2(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, sh);
    sh = _mm_movehl_ps(sh, s);
    s = _mm_add_ss(s, sh);
    return _mm_cvtss_f32(s);
}

template <int FUNC_ID>
inline __m256 eval_hl_f_avx2(__m256 x, __m256 wp2, __m256 xk, __m256 e, __m256 eta2) {
    const __m256 half = _mm256_set1_ps(0.5f);
    const __m256 ot = _mm256_set1_ps(1.0f / 3.0f);
    const __m256 qtr = _mm256_set1_ps(0.25f);
    if constexpr (FUNC_ID == 1) {
        __m256 yi = _mm256_div_ps(_mm256_set1_ps(1.0f), x);
        __m256 yi2 = _mm256_mul_ps(yi, yi);
        __m256 wq = _mm256_sqrt_ps(_mm256_fmadd_ps(qtr, _mm256_mul_ps(yi2, yi2), _mm256_fmadd_ps(ot, yi2, wp2)));
        __m256 kp = _mm256_add_ps(xk, yi);
        __m256 km = _mm256_sub_ps(xk, yi);
        __m256 base = _mm256_sub_ps(wq, e);
        __m256 t1 = _mm256_fmadd_ps(half, _mm256_mul_ps(kp, kp), base);
        __m256 t2 = _mm256_fmadd_ps(half, _mm256_mul_ps(km, km), base);
        __m256 r = _mm256_div_ps(_mm256_fmadd_ps(t1, t1, eta2), _mm256_fmadd_ps(t2, t2, eta2));
        return _mm256_div_ps(_mm256_mul_ps(_mm256_mul_ps(half, fast_log_ps_avx2(r)), yi), wq);
    } else if constexpr (FUNC_ID == 2) {
        __m256 x2 = _mm256_mul_ps(x, x);
        __m256 wq = _mm256_sqrt_ps(_mm256_fmadd_ps(qtr, _mm256_mul_ps(x2, x2), _mm256_fmadd_ps(ot, x2, wp2)));
        __m256 he = _mm256_sub_ps(half, e);
        __m256 t1 = _mm256_sub_ps(he, wq);
        __m256 t4 = _mm256_add_ps(he, wq);
        __m256 km = _mm256_sub_ps(xk, x);
        __m256 t2 = _mm256_sub_ps(_mm256_fmadd_ps(half, _mm256_mul_ps(km, km), _mm256_sub_ps(_mm256_setzero_ps(), e)), wq);
        __m256 t3 = _mm256_fmadd_ps(_mm256_set1_ps(2.0f), wq, t2);
        __m256 num = _mm256_mul_ps(_mm256_fmadd_ps(t1, t1, eta2), _mm256_fmadd_ps(t3, t3, eta2));
        __m256 den = _mm256_mul_ps(_mm256_fmadd_ps(t2, t2, eta2), _mm256_fmadd_ps(t4, t4, eta2));
        return _mm256_div_ps(_mm256_mul_ps(half, fast_log_ps_avx2(_mm256_div_ps(num, den))), _mm256_mul_ps(wq, x));
    } else {
        __m256 x2 = _mm256_mul_ps(x, x);
        __m256 wq = _mm256_sqrt_ps(_mm256_fmadd_ps(qtr, _mm256_mul_ps(x2, x2), _mm256_fmadd_ps(ot, x2, wp2)));
        __m256 kp = _mm256_add_ps(xk, x);
        __m256 km = _mm256_sub_ps(xk, x);
        __m256 base = _mm256_sub_ps(wq, e);
        __m256 t1 = _mm256_fmadd_ps(half, _mm256_mul_ps(kp, kp), base);
        __m256 t2 = _mm256_fmadd_ps(half, _mm256_mul_ps(km, km), base);
        __m256 r = _mm256_div_ps(_mm256_fmadd_ps(t1, t1, eta2), _mm256_fmadd_ps(t2, t2, eta2));
        return _mm256_div_ps(_mm256_mul_ps(half, fast_log_ps_avx2(r)), _mm256_mul_ps(wq, x));
    }
}

template <int FUNC_ID, bool GUARD_FP64>
inline float gauss_adapt_avx2(float a, float b, float eps,
                              __m256 wp2, __m256 xk, __m256 e, __m256 eta2,
                              bool &near_boundary) {
    if (b == a) return 0.0f;
    static const __m256 X8 = _mm256_setr_ps(
        0.960289856f, 0.796666477f, 0.525532410f, 0.183434642f,
       -0.960289856f,-0.796666477f,-0.525532410f,-0.183434642f);
    static const __m256 W8 = _mm256_setr_ps(
        0.101228536f, 0.222381034f, 0.313706646f, 0.362683783f,
        0.101228536f, 0.222381034f, 0.313706646f, 0.362683783f);
    static const __m256 X16 = _mm256_setr_ps(
        0.989400935f, 0.944575023f, 0.865631202f, 0.755404408f,
        0.617876244f, 0.458016778f, 0.281603551f, 0.095012510f);
    static const __m256 W16 = _mm256_setr_ps(
        0.027152459f, 0.062253524f, 0.095158512f, 0.124628971f,
        0.149595989f, 0.169156519f, 0.182603415f, 0.189450610f);

    float gauss = 0.0f;
    float cst = 0.005f / (b - a);
    float bb = a;
    while (true) {
        float aa = bb;
        bb = b;
        while (true) {
            float c1 = 0.5f * (bb + aa);
            float c2 = 0.5f * (bb - aa);
            __m256 vc1 = _mm256_set1_ps(c1);
            __m256 vc2 = _mm256_set1_ps(c2);
            __m256 v8 = eval_hl_f_avx2<FUNC_ID>(_mm256_fmadd_ps(vc2, X8, vc1), wp2, xk, e, eta2);
            float s8 = hsum_ps_avx2(_mm256_mul_ps(W8, v8)) * c2;

            __m256 u16 = _mm256_mul_ps(vc2, X16);
            __m256 vp = eval_hl_f_avx2<FUNC_ID>(_mm256_add_ps(vc1, u16), wp2, xk, e, eta2);
            __m256 vm = eval_hl_f_avx2<FUNC_ID>(_mm256_sub_ps(vc1, u16), wp2, xk, e, eta2);
            float s16 = hsum_ps_avx2(_mm256_mul_ps(W16, _mm256_add_ps(vp, vm))) * c2;

            const float diff = std::abs(s16 - s8);
            const float thresh = eps * (1.0f + std::abs(s16));
            if constexpr (GUARD_FP64) {
                if (std::abs(diff - thresh) <= 1.5e-5f * (1.0f + std::abs(s16))) {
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
            if (1.0f + std::abs(cst * c2) == 1.0f) {
                return gauss + s16;
            }
        }
    }
}

template <bool GUARD_FP64>
inline void eval_hl_real32_avx2(double rsp_d, double eken_d, int nedhlp, double &re_hl) {
    static const float a_hl = static_cast<float>(std::pow(4.0 / (9.0 * PI), OT_VXC));
    constexpr float eta2 = 1.0e-6f;
    float rsp = static_cast<float>(rsp_d);
    float eken = static_cast<float>(eken_d);
    float ef = 1.0f / ((a_hl * rsp) * (a_hl * rsp));
    float xk = (eken < 0.0f) ? 1.0f : std::sqrt(1.0f + eken / ef);
    float wp2 = 4.0f * a_hl * rsp / (3.0f * static_cast<float>(PI));
    float xk2 = xk * xk;
    float xkp = xk + 1.0f;
    float xkm = xk - 1.0f;
    float xkpi = 1.0f / xkp;
    float flg = std::log((xkp + eta2) / (xkm + eta2));
    float edxc = (1.0f - xk2) / xk * 0.5f * flg;
    float vedx = 1.5f * wp2 * (1.0f + edxc);
    float vsex = 0.0f, vch = 0.0f;
    if (nedhlp == 0) {
        __m256 v_wp2 = _mm256_set1_ps(wp2);
        __m256 v_xk = _mm256_set1_ps(xk);
        __m256 v_e = _mm256_set1_ps(0.5f * xk2);
        __m256 v_eta2 = _mm256_set1_ps(eta2);
        float c_fac = 0.75f * wp2 * wp2 / xk;
        bool nb = false;
        vsex = c_fac * gauss_adapt_avx2<2, GUARD_FP64>(xkm, xkp, 1.0e-3f, v_wp2, v_xk, v_e, v_eta2, nb);
        float vch1 = (GUARD_FP64 && nb) ? 0.0f : gauss_adapt_avx2<3, GUARD_FP64>(0.0f, xkp, 1.0e-3f, v_wp2, v_xk, v_e, v_eta2, nb);
        float vch2 = (GUARD_FP64 && nb) ? 0.0f : gauss_adapt_avx2<1, GUARD_FP64>(0.0f, xkpi, 1.0e-3f, v_wp2, v_xk, v_e, v_eta2, nb);
        if constexpr (GUARD_FP64) {
            if (nb) {
                eval_hl_real(rsp_d, eken_d, nedhlp, re_hl);
                return;
            }
        }
        vch = c_fac * (vch1 + vch2);
    }
    re_hl = -static_cast<double>(ef * (vedx + vsex + vch));
}

inline void eval_molpot_minterp_avx2(
    __m256 vx, const SpeciesData &spb, bool do_roq,
    __m256 &out_rv_adj, __m256 &out_roq) {
    const float r1_f = spb.rad_f[1];
    const float r439_f = spb.rad_f[439];
    const float inv_r1 = 1.0f / r1_f;
    const float inv_40r1 = 1.0f / (40.0f * r1_f);

    __m256 scaled = _mm256_fmadd_ps(vx, _mm256_set1_ps(inv_40r1), _mm256_set1_ps(1.0f));
    __m256i b = _mm256_sub_epi32(_mm256_srli_epi32(_mm256_castps_si256(scaled), 23), _mm256_set1_epi32(127));
    b = _mm256_max_epi32(_mm256_setzero_si256(), _mm256_min_epi32(b, _mm256_set1_epi32(10)));
    __m256i base = _mm256_mullo_epi32(b, _mm256_set1_epi32(40));
    __m256 rad_base = _mm256_i32gather_ps(spb.rad_f.data(), base, 4);
    __m256i exp_inv = _mm256_slli_epi32(_mm256_sub_epi32(_mm256_set1_epi32(127), b), 23);
    __m256 inv_hb = _mm256_mul_ps(_mm256_castsi256_ps(exp_inv), _mm256_set1_ps(inv_r1));
    __m256i off = _mm256_cvttps_epi32(_mm256_mul_ps(_mm256_sub_ps(vx, rad_base), inv_hb));
    off = _mm256_max_epi32(_mm256_setzero_si256(), _mm256_min_epi32(off, _mm256_set1_epi32(39)));
    __m256i idx = _mm256_max_epi32(_mm256_set1_epi32(1), _mm256_min_epi32(_mm256_add_epi32(base, off), _mm256_set1_epi32(438)));
    for (int step = 0; step < 2; ++step) {
        __m256 r_lo = _mm256_i32gather_ps(spb.rad_f.data(), idx, 4);
        __m256 r_hi = _mm256_i32gather_ps(spb.rad_f.data() + 1, idx, 4);
        __m256 m_up = _mm256_cmp_ps(vx, r_hi, _CMP_GE_OQ);
        __m256 m_dn = _mm256_cmp_ps(vx, r_lo, _CMP_LT_OQ);
        idx = _mm256_sub_epi32(idx, _mm256_castps_si256(m_up));
        idx = _mm256_add_epi32(idx, _mm256_castps_si256(m_dn));
        idx = _mm256_max_epi32(_mm256_set1_epi32(1), _mm256_min_epi32(idx, _mm256_set1_epi32(438)));
    }

    __m256 xref = _mm256_i32gather_ps(spb.cubic_xref_f.data(), idx, 4);
    __m256 t = _mm256_sub_ps(vx, xref);

    __m256 a0 = _mm256_i32gather_ps(spb.rv_a0_f.data(), idx, 4);
    __m256 a1 = _mm256_i32gather_ps(spb.rv_a1_f.data(), idx, 4);
    __m256 a2 = _mm256_i32gather_ps(spb.rv_a2_f.data(), idx, 4);
    __m256 a3 = _mm256_i32gather_ps(spb.rv_a3_f.data(), idx, 4);
    __m256 val_rv = _mm256_fmadd_ps(t, _mm256_fmadd_ps(t, _mm256_fmadd_ps(t, a3, a2), a1), a0);

    __m256 m_lt = _mm256_cmp_ps(vx, _mm256_set1_ps(r1_f), _CMP_LT_OQ);
    __m256 m_gt = _mm256_cmp_ps(vx, _mm256_set1_ps(r439_f), _CMP_GT_OQ);
    __m256 m_eq439 = _mm256_cmp_ps(vx, _mm256_set1_ps(r439_f), _CMP_EQ_OQ);
    val_rv = _mm256_blendv_ps(val_rv, _mm256_set1_ps(spb.snlo_rv_439_f), m_eq439);
    // Add linear c_rv * vx inside [r1, r439], then blend boundaries
    if (spb.c_rv != 0.0) {
        val_rv = _mm256_fmadd_ps(_mm256_set1_ps(static_cast<float>(spb.c_rv)), vx, val_rv);
    }
    val_rv = _mm256_andnot_ps(m_lt, val_rv);
    out_rv_adj = _mm256_blendv_ps(val_rv, _mm256_set1_ps(spb.snlo_rv_440_f), m_gt);

    if (do_roq) {
        __m256 b0 = _mm256_i32gather_ps(spb.roq_a0_f.data(), idx, 4);
        __m256 b1 = _mm256_i32gather_ps(spb.roq_a1_f.data(), idx, 4);
        __m256 b2 = _mm256_i32gather_ps(spb.roq_a2_f.data(), idx, 4);
        __m256 b3 = _mm256_i32gather_ps(spb.roq_a3_f.data(), idx, 4);
        __m256 val_ro = _mm256_fmadd_ps(t, _mm256_fmadd_ps(t, _mm256_fmadd_ps(t, b3, b2), b1), b0);
        val_ro = _mm256_blendv_ps(val_ro, _mm256_set1_ps(spb.snlo_roq_439_f), m_eq439);
        val_ro = _mm256_andnot_ps(m_lt, val_ro);
        out_roq = _mm256_blendv_ps(val_ro, _mm256_set1_ps(spb.snlo_roq_440_f), m_gt);
    }
}
#endif

inline double eval_hl_imag32(double rsp_d, double eken_d) {
    static const float a_hl = static_cast<float>(std::pow(4.0 / (9.0 * PI), OT_VXC));
    static const float sqr3 = std::sqrt(3.0f);
    constexpr float ot = 1.0f / 3.0f;
    constexpr float ts2 = 729.0f;
    constexpr float t2 = 32.0f;
    constexpr float pi_f = static_cast<float>(PI);

    float rsp = static_cast<float>(rsp_d);
    float eken = static_cast<float>(eken_d);
    float ef = 1.0f / ((a_hl * rsp) * (a_hl * rsp));
    float xk = (eken < 0.0f) ? 1.0f : std::sqrt(1.0f + eken / ef);
    float wp2 = 4.0f * a_hl * rsp / (3.0f * pi_f);
    float wp = std::sqrt(wp2);
    float xk2 = xk * xk;

    float xkl = 0.0f;
    if (wp2 < t2 / ts2) {
        float c1 = ts2 * wp2 / 16.0f;
        float phi = std::acos(std::clamp(1.0f - c1, -1.0f, 1.0f));
        float phit = phi * ot;
        xkl = 1.0f + (2.0f / 9.0f) * (-1.0f + std::cos(phit) + sqr3 * std::sin(phit));
    } else {
        float q = (16.0f - ts2 * wp2) / 54.0f;
        float del = (ts2 * wp2 - t2) * wp2 / 4.0f;
        float srdel = std::sqrt(std::max(0.0f, del));
        float v2 = -q - srdel;
        float v1 = -q + srdel;
        xkl = 7.0f / 9.0f + ot * (std::cbrtf(std::max(0.0f, v1)) + std::cbrtf(v2));
    }
    if (xk <= xkl) return 0.0;
    float rad_m2 = 4.0f / 9.0f - 4.0f * wp2 + (xk2 - 1.0f) * (xk2 - 1.0f);
    float xm2 = -2.0f * ot + std::sqrt(std::max(0.0f, rad_m2));
    float denom = 2.0f * (xk2 - ot) * (xk2 - ot) * (xk2 - ot);
    float c1 = (27.0f * xk2 * wp2) / denom;
    float phi = std::acos(std::clamp(1.0f - c1, -1.0f, 1.0f));
    float phit = ot * phi;
    float xk1 = (1.0f - std::cos(phit) + sqr3 * std::sin(phit)) * (xk2 - ot) / (3.0f * xk);
    float xk12 = xk1 * xk1;
    float an = xm2 * (xk12 * (1.0f - 3.0f * wp) + 6.0f * wp * (wp + xk * xk1));
    float ad = xk12 * (xm2 + 3.0f * wp * (xk2 - 1.0f + 2.0f * wp));
    return static_cast<double>(ef * (3.0f * pi_f / 8.0f * (wp * wp * wp) / xk * std::log(an / ad)));
}

inline void eval_hl_real32_scalar(double rsp_d, double eken_d, int nedhlp, double &re_hl, bool guard_fp64 = true) {
#if defined(__AVX2__) && defined(__FMA__)
    if (guard_fp64) eval_hl_real32_avx2<true>(rsp_d, eken_d, nedhlp, re_hl);
    else eval_hl_real32_avx2<false>(rsp_d, eken_d, nedhlp, re_hl);
#else
    (void)guard_fp64;
    eval_hl_real(rsp_d, eken_d, nedhlp, re_hl);
#endif
}

// Uniform-grid natural cubic spline on log(rs)
struct NaturalLogSpline {
    double log_min = 0.0;
    double log_max = 0.0;
    double inv_h = 0.0;
    int n = 0;
    std::vector<double> y, b, c, d;

    void build(double rs_min, double rs_max, int num_nodes, double eken, int nedhlp) {
        n = num_nodes;
        log_min = std::log(rs_min);
        log_max = std::log(rs_max);
        double h = (log_max - log_min) / static_cast<double>(n - 1);
        inv_h = (h > 0.0) ? (1.0 / h) : 0.0;
        y.resize(n);
        b.assign(n, 0.0);
        c.assign(n, 0.0);
        d.assign(n, 0.0);

        #pragma omp parallel for schedule(dynamic, 8)
        for (int i = 0; i < n; ++i) {
            double lr = log_min + static_cast<double>(i) * h;
            eval_hl_real(std::exp(lr), eken, nedhlp, y[i]);
        }
        if (n < 3 || h <= 0.0) return;

        // Tridiagonal solve for natural spline second derivatives (M_i = 2*c_i)
        std::vector<double> alpha(n, 0.0), l_d(n, 1.0), mu(n, 0.0), z(n, 0.0);
        for (int i = 1; i < n - 1; ++i) {
            alpha[i] = (3.0 * inv_h) * (y[i + 1] - 2.0 * y[i] + y[i - 1]);
            l_d[i] = (4.0 - mu[i - 1]) * h;
            mu[i] = h / l_d[i];
            z[i] = (alpha[i] - h * z[i - 1]) / l_d[i];
        }
        for (int j = n - 2; j >= 0; --j) {
            c[j] = z[j] - mu[j] * c[j + 1];
            b[j] = (y[j + 1] - y[j]) * inv_h - h * (c[j + 1] + 2.0 * c[j]) / 3.0;
            d[j] = (c[j + 1] - c[j]) / (3.0 * h);
        }
    }

    inline double eval(double rs) const {
        double lr = std::log(rs);
        double u = (lr - log_min) * inv_h;
        int i = static_cast<int>(u);
        if (i < 0) i = 0;
        if (i >= n - 1) i = n - 2;
        double dx = lr - (log_min + static_cast<double>(i) / inv_h);
        return y[i] + dx * (b[i] + dx * (c[i] + dx * d[i]));
    }
};

// Self-certifying 64-panel degree-11 Chebyshev-Clenshaw Hedin-Lundqvist V_xc evaluator (IDEA-068)
constexpr int VXC_CHEB_PANELS = 64;
constexpr int VXC_CHEB_NODES = 12;
constexpr int VXC_CHEB_MAX_REFINE = 16;
constexpr int VXC_CHEB_SUB = 8;
constexpr double VXC_CHEB_RS_MIN = 1.0e-4;
constexpr double VXC_CHEB_RS_MAX = 16.0;
constexpr double VXC_CHEB_BUILD_EPS = 1.0e-11;
constexpr double VXC_CHEB_TAU_CERT = 1.0e-9;

inline thread_local int g_vxc_cheb_override = -1;

struct ScopedVxcChebOverride {
    int prev;
    explicit ScopedVxcChebOverride(int mode) : prev(g_vxc_cheb_override) {
        g_vxc_cheb_override = mode;
    }
    ~ScopedVxcChebOverride() { g_vxc_cheb_override = prev; }
};

inline double eval_hl_dimless_d(double rsp, double eken, double a_hl, double eps) {
    constexpr double eta2 = ETA_VXC * ETA_VXC;
    double ef = 1.0 / ((a_hl * rsp) * (a_hl * rsp));
    double xk = (eken < 0.0) ? 1.0 : std::sqrt(1.0 + eken / ef);
    double wp2 = 4.0 * a_hl * rsp / (3.0 * PI);
    double xk2 = xk * xk;
    double xkp = xk + 1.0;
    double xkm = xk - 1.0;
    double xkpi = 1.0 / xkp;
    HedinParams hp{wp2, xk, 0.5 * xk2, eta2};
    double vsex = 0.75 * wp2 * wp2 / xk * gauss_adapt(f2_fn, xkm, xkp, eps, hp);
    double vch1 = gauss_adapt(f3_fn, 0.0, xkp, eps, hp);
    double vch2 = gauss_adapt(f1_fn, 0.0, xkpi, eps, hp);
    double vch = 0.75 * wp2 * wp2 / xk * (vch1 + vch2);
    return vsex + vch;
}

inline double clenshaw8_d(double t, const double *c) {
    const double two_t = 2.0 * t;
    double b1 = 0.0, b2 = 0.0;
    for (int k = VXC_CHEB_NODES - 1; k >= 1; --k) {
        double b0 = c[k] + two_t * b1 - b2;
        b2 = b1;
        b1 = b0;
    }
    return c[0] + t * b1 - b2;
}

struct HlChebTable {
    double umin = 0.0;
    double umax = 0.0;
    double inv_h = 0.0;
    bool valid = false;
    std::array<double, VXC_CHEB_PANELS * VXC_CHEB_NODES> coeffs{};
    std::array<unsigned char, VXC_CHEB_PANELS> panel_ok{};
    std::array<double, VXC_CHEB_MAX_REFINE * VXC_CHEB_SUB * VXC_CHEB_NODES> fine_coeffs{};
    std::array<unsigned char, VXC_CHEB_MAX_REFINE * VXC_CHEB_SUB> fine_ok{};

    void build(double eken, double rs_min = VXC_CHEB_RS_MIN, double rs_max = VXC_CHEB_RS_MAX) {
        static const double a_hl = std::pow(4.0 / (9.0 * PI), OT_VXC);
        umin = std::log(rs_min);
        umax = std::log(rs_max);
        double h = (umax - umin) / static_cast<double>(VXC_CHEB_PANELS);
        inv_h = (h > 0.0) ? (1.0 / h) : 0.0;
        phagen_build_hl_cheb_table(
            rs_min, rs_max, eken, a_hl,
            coeffs.data(), panel_ok.data(), fine_coeffs.data(), fine_ok.data());
        valid = (h > 0.0);
    }

    inline bool eval(double rsp, double eken, double &out_re) const {
        if (!valid) return false;
        const double u = std::log(rsp);
        if (u < umin || u > umax) return false;
        const double pos = (u - umin) * inv_h;
        int p = static_cast<int>(pos);
        if (p < 0) p = 0;
        if (p >= VXC_CHEB_PANELS) p = VXC_CHEB_PANELS - 1;
        const unsigned char status = panel_ok[p];
        if (status == 0) return false;
        const double frac = pos - static_cast<double>(p);
        const double *c_ptr = nullptr;
        double t = 0.0;
        if (status == 1) {
            t = 2.0 * frac - 1.0;
            c_ptr = coeffs.data() + p * VXC_CHEB_NODES;
        } else {
            const int slot = static_cast<int>(status) - 2;
            const double fsub = frac * static_cast<double>(VXC_CHEB_SUB);
            int s = static_cast<int>(fsub);
            if (s < 0) s = 0;
            if (s >= VXC_CHEB_SUB) s = VXC_CHEB_SUB - 1;
            const int fidx = slot * VXC_CHEB_SUB + s;
            if (!fine_ok[fidx]) return false;
            t = 2.0 * (fsub - static_cast<double>(s)) - 1.0;
            c_ptr = fine_coeffs.data() + fidx * VXC_CHEB_NODES;
        }
        const double g_val = clenshaw8_d(t, c_ptr);

        static const double a_hl = std::pow(4.0 / (9.0 * PI), OT_VXC);
        constexpr double eta2 = ETA_VXC * ETA_VXC;
        const double ef = 1.0 / ((a_hl * rsp) * (a_hl * rsp));
        const double xk = (eken < 0.0) ? 1.0 : std::sqrt(1.0 + eken / ef);
        const double wp2 = 4.0 * a_hl * rsp / (3.0 * PI);
        const double flg = std::log((xk + 1.0 + eta2) / (xk - 1.0 + eta2));
        const double vedx = 1.5 * wp2 * (1.0 + (1.0 - xk * xk) / xk * 0.5 * flg);
        out_re = -ef * (vedx + g_val);
        return true;
    }
};

extern "C" int phagen_vxc_cheb_enabled(void) {
    return env_is_false("MSSPEC_PHAGEN_VXC_CHEB") ? 0 : 1;
}

extern "C" int phagen_vxc_cheb_should_use(int local_n_envs) {
    if (!phagen_vxc_cheb_enabled()) return 0;
    if (g_vxc_cheb_override >= 0) return g_vxc_cheb_override;
    return (local_n_envs >= 16) ? 1 : 0;
}

extern "C" int phagen_molpot_cheb_enabled(void) {
    return env_is_false("MSSPEC_PHAGEN_MOLPOT_CHEB") ? 0 : 1;
}

extern "C" int phagen_molpot_z3_enabled(void) {
    return env_is_false("MSSPEC_PHAGEN_MOLPOT_Z3") ? 0 : 1;
}

extern "C" int phagen_csr_prune_enabled(void) {
    return env_is_false("MSSPEC_PHAGEN_CSR_PRUNE") ? 0 : 1;
}

extern "C" int phagen_plot_cache_enabled(void) {
    return env_is_false("MSSPEC_PHAGEN_PLOT_CACHE") ? 0 : 1;
}

extern "C" int phagen_skip_plot_enabled(void) {
    return env_is_true("MSSPEC_PHAGEN_SKIP_PLOT") ? 1 : 0;
}

extern "C" int phagen_vxc_compact_enabled(void) {
    return env_is_false("MSSPEC_PHAGEN_VXC_COMPACT") ? 0 : 1;
}

extern "C" int phagen_gpu_csr_enabled(void) {
    if (env_is_false("MSSPEC_PHAGEN_GPU_CSR")) return 0;
    if (env_is_true("MSSPEC_PHAGEN_GPU_CSR")) return 1;
    // GPU 2-pass CSR evaluates FP64 pair sqrts; faster than CPU AVX2 only on fast-FP64 GPUs.
    return (phagen_gpu_is_built() == 1 && phagen_gpu_has_fast_fp64() == 1) ? 1 : 0;
}

constexpr int MOLPOT_CHEB_M = 12;
constexpr double MOLPOT_CHEB_TAU_CERT = 2.0e-5;

inline double clenshaw12_d(double t, const double *c) {
    const double two_t = 2.0 * t;
    double b1 = 0.0, b2 = 0.0;
    for (int k = MOLPOT_CHEB_M - 1; k >= 1; --k) {
        double b0 = c[k] + two_t * b1 - b2;
        b2 = b1;
        b1 = b0;
    }
    return c[0] + t * b1 - b2;
}

inline float clenshaw12_f(float t, const float *c) {
    const float two_t = 2.0f * t;
    float b1 = 0.0f, b2 = 0.0f;
    for (int k = MOLPOT_CHEB_M - 1; k >= 1; --k) {
        float b0 = c[k] + two_t * b1 - b2;
        b2 = b1;
        b1 = b0;
    }
    return c[0] + t * b1 - b2;
}

struct MolpotChebTables {
    std::array<double, MOLPOT_CHEB_M> rhat{};
    std::array<double, MOLPOT_CHEB_M * MOLPOT_CHEB_M> cmat{};
    std::array<float, MOLPOT_CHEB_M> rhat_f{};
    std::array<float, MOLPOT_CHEB_M * MOLPOT_CHEB_M> cmat_f{};

    MolpotChebTables() {
        const double inv_m = 1.0 / static_cast<double>(MOLPOT_CHEB_M);
        for (int m = 0; m < MOLPOT_CHEB_M; ++m) {
            const double theta = (static_cast<double>(m) + 0.5) * PI * inv_m;
            rhat[m] = std::sqrt(0.5 * (std::cos(theta) + 1.0));
            rhat_f[m] = static_cast<float>(rhat[m]);
            for (int k = 0; k < MOLPOT_CHEB_M; ++k) {
                const double scale = (k == 0) ? inv_m : (2.0 * inv_m);
                cmat[k * MOLPOT_CHEB_M + m] = scale * std::cos(static_cast<double>(k) * theta);
                cmat_f[k * MOLPOT_CHEB_M + m] = static_cast<float>(cmat[k * MOLPOT_CHEB_M + m]);
            }
        }
    }
};

inline const MolpotChebTables &get_molpot_cheb_tables() {
    static const MolpotChebTables tbl;
    return tbl;
}

extern "C" void phagen_build_hl_cheb_table(
    double rs_min,
    double rs_max,
    double eken,
    double a_hl,
    double *out_coeffs,
    unsigned char *out_panel_ok,
    double *out_fine_coeffs,
    unsigned char *out_fine_ok) {
    const double umin = std::log(rs_min);
    const double umax = std::log(rs_max);
    const double h = (umax - umin) / static_cast<double>(VXC_CHEB_PANELS);
    static const struct ChebTables {
        std::array<double, VXC_CHEB_NODES> t_nodes{};
        std::array<double, VXC_CHEB_NODES * VXC_CHEB_NODES> cmat{};
        ChebTables() {
            const double inv_m = 1.0 / static_cast<double>(VXC_CHEB_NODES);
            for (int j = 0; j < VXC_CHEB_NODES; ++j) {
                const double theta = (static_cast<double>(j) + 0.5) * PI * inv_m;
                t_nodes[j] = std::cos(theta);
                for (int k = 0; k < VXC_CHEB_NODES; ++k) {
                    const double scale = (k == 0) ? inv_m : (2.0 * inv_m);
                    cmat[k * VXC_CHEB_NODES + j] = scale * std::cos(static_cast<double>(k) * theta);
                }
            }
        }
    } tbl;

    auto fit_panel = [&](double u_lo, double width, double *c_out) -> unsigned char {
        double vals[VXC_CHEB_NODES];
        for (int j = 0; j < VXC_CHEB_NODES; ++j) {
            const double u = u_lo + 0.5 * width * (tbl.t_nodes[j] + 1.0);
            vals[j] = eval_hl_dimless_d(std::exp(u), eken, a_hl, VXC_CHEB_BUILD_EPS);
        }
        for (int k = 0; k < VXC_CHEB_NODES; ++k) {
            double acc = 0.0;
            for (int j = 0; j < VXC_CHEB_NODES; ++j) {
                acc += tbl.cmat[k * VXC_CHEB_NODES + j] * vals[j];
            }
            c_out[k] = acc;
        }
        const double tail = (std::abs(c_out[VXC_CHEB_NODES - 2]) + std::abs(c_out[VXC_CHEB_NODES - 1])) / std::max(std::abs(c_out[0]), 1.0e-12);
        return (tail <= VXC_CHEB_TAU_CERT) ? 1 : 0;
    };

    #pragma omp parallel for schedule(static) if (!omp_in_parallel())
    for (int p = 0; p < VXC_CHEB_PANELS; ++p) {
        const double u0 = umin + static_cast<double>(p) * h;
        out_panel_ok[p] = fit_panel(u0, h, out_coeffs + p * VXC_CHEB_NODES);
    }

    if (out_fine_coeffs && out_fine_ok) {
        int refine_panels[VXC_CHEB_MAX_REFINE];
        int n_ref = 0;
        for (int p = 0; p < VXC_CHEB_PANELS; ++p) {
            if (out_panel_ok[p] == 0 && n_ref < VXC_CHEB_MAX_REFINE) {
                out_panel_ok[p] = static_cast<unsigned char>(2 + n_ref);
                refine_panels[n_ref] = p;
                ++n_ref;
            }
        }
        if (n_ref > 0) {
            const double h_sub = h / static_cast<double>(VXC_CHEB_SUB);
            const int total_sub = n_ref * VXC_CHEB_SUB;
            #pragma omp parallel for schedule(static) if (!omp_in_parallel())
            for (int idx = 0; idx < total_sub; ++idx) {
                const int slot = idx / VXC_CHEB_SUB;
                const int s = idx % VXC_CHEB_SUB;
                const int p = refine_panels[slot];
                const double u_sub = umin + static_cast<double>(p) * h + static_cast<double>(s) * h_sub;
                out_fine_ok[idx] = fit_panel(u_sub, h_sub, out_fine_coeffs + idx * VXC_CHEB_NODES);
            }
        }
    }
}

extern "C" void phagen_host_eval_vxc_misses(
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
    double /*a_hl*/,
    double /*sqr3*/,
    double *out_re_im) {
    #pragma omp parallel for schedule(dynamic, 32) if (n_tasks >= 128)
    for (int idx = 0; idx < n_tasks; ++idx) {
        const int packed = tasks[idx];
        const int task = packed / 441;
        const int k = packed - task * 441;
        const int sb = task / n_envs;
        const int e = task - sb * n_envs;
        const int s = env_sp[e];
        const double rsp = rs_vxc_env[static_cast<size_t>(e) * 441 + k];
        const double eken = eken_arr[sb];
        double re_xc = 0.0;
        eval_hl_real(rsp, eken, nedhlp, re_xc);
        const double vr = vcoul_env[static_cast<size_t>(e) * 441 + k] + re_xc;
        const double vi = gamma_val + ((imvhl != 0) ? eval_hl_imag(rsp, eken) : 0.0);
        const double rk = sp_rad[static_cast<size_t>(s) * 441 + k];
        out_re_im[2 * static_cast<size_t>(idx)] = -vr * rk;
        out_re_im[2 * static_cast<size_t>(idx) + 1] = -vi * rk;
    }
}

// Spherical Bessel CSBF matching phagen_scf.f
void csbf(std::complex<double> x0, std::complex<double> y0, int max_n,
          std::complex<double> *sbf, std::complex<double> *dsbf) {
    using cd = std::complex<double>;
    cd x = x0;
    cd y = y0;
    cd dsbf1(0.0, 0.0);

    if (std::abs(x) >= 0.5) {
        cd sbf2(0.0, 0.0);
        cd sbf1 = (std::abs(x) < 2.0) ? cd(0.5e-38, 0.5e-38) : cd(0.5e-25, 0.5e-25);
        int jmin = 10 + static_cast<int>(std::abs(x));
        int kmax = max_n + jmin - 1;
        int k = max_n - 1;
        double xf1 = static_cast<double>(2 * kmax + 1);
        for (int j = 1; j <= kmax; ++j) {
            cd sbfk = xf1 * sbf1 / x - sbf2;
            sbf2 = sbf1;
            sbf1 = sbfk;
            xf1 -= 2.0;
            if (j >= jmin) {
                sbf[k] = sbfk;
                --k;
            }
        }
        cd rat = std::sin(x) / (x * sbf[0]);
        for (int i = 0; i < max_n; ++i) sbf[i] *= rat;
        dsbf1 = -sbf[1];
    } else {
        cd z = -0.5 * x * x;
        cd a(1.0, 0.0);
        int mmx = (max_n == 1 && y != cd(0.0, 0.0)) ? 2 : max_n;
        for (int j = 1; j <= mmx; ++j) {
            cd sbfj = a;
            cd b = a;
            for (int i = 1; i <= 20; ++i) {
                b = b * z / static_cast<double>(i * (2 * (j + i) - 1));
                sbfj += b;
                if (std::abs(b) <= 1.0e-7 * std::abs(sbfj)) break;
            }
            if (j == 2) dsbf1 = -sbfj;
            if (j <= max_n) sbf[j - 1] = sbfj;
            a = a * x / static_cast<double>(2 * j + 1);
        }
    }

    if (y == cd(0.0, 0.0)) return;
    dsbf[0] = y * dsbf1;
    for (int i = 1; i < max_n; ++i) {
        dsbf[i] = y * (sbf[i - 1] - static_cast<double>(i + 1) * sbf[i] / x);
    }
}

// Spherical Hankel CSHF2 (returns snf + i*sbf) matching phagen_scf.f
void cshf2(std::complex<double> x0, std::complex<double> y0, int max_n,
           std::complex<double> *sbf, std::complex<double> *dsbf) {
    using cd = std::complex<double>;
    cd x = x0;
    cd y = y0;
    constexpr cd cplu(0.0, 1.0);

    if (std::abs(x) >= 0.5) {
        cd sbf2(0.0, 0.0);
        cd sbf1 = (std::abs(x) < 2.0) ? cd(0.5e-38, 0.5e-38) : cd(0.5e-25, 0.5e-25);
        int jmin = 10 + static_cast<int>(std::abs(x));
        int kmax = max_n + jmin - 1;
        int k = max_n - 1;
        double xf1 = static_cast<double>(2 * kmax + 1);
        for (int j = 1; j <= kmax; ++j) {
            cd sbfk = xf1 * sbf1 / x - sbf2;
            sbf2 = sbf1;
            sbf1 = sbfk;
            xf1 -= 2.0;
            if (j >= jmin) {
                sbf[k] = sbfk;
                --k;
            }
        }
        cd rat = std::sin(x) / (x * sbf[0]);
        for (int i = 0; i < max_n; ++i) sbf[i] *= rat;
    } else {
        cd z = -0.5 * x * x;
        cd a(1.0, 0.0);
        int mmx = (max_n == 1 && y != cd(0.0, 0.0)) ? 2 : max_n;
        for (int j = 1; j <= mmx; ++j) {
            cd sbfj = a;
            cd b = a;
            for (int i = 1; i <= 20; ++i) {
                b = b * z / static_cast<double>(i * (2 * (j + i) - 1));
                sbfj += b;
                if (std::abs(b) <= 1.0e-7 * std::abs(sbfj)) break;
            }
            if (j <= max_n) sbf[j - 1] = sbfj;
            a = a * x / static_cast<double>(2 * j + 1);
        }
    }

    cd sbf2 = -std::cos(x) / x;
    cd sbf1 = (sbf2 - std::sin(x)) / x;
    dsbf[0] = sbf2;
    if (max_n > 1) {
        dsbf[1] = sbf1;
        double xf1 = 3.0;
        for (int i = 2; i < max_n; ++i) {
            cd sbfk = xf1 * sbf1 / x - sbf2;
            dsbf[i] = sbfk;
            sbf2 = sbf1;
            sbf1 = sbfk;
            xf1 += 2.0;
        }
    }

    for (int i = 0; i < max_n; ++i) {
        sbf[i] = cplu * sbf[i] + dsbf[i];
    }
    if (y == cd(0.0, 0.0)) return;
    dsbf[0] = -y * sbf[1];
    for (int i = 1; i < max_n; ++i) {
        dsbf[i] = y * (sbf[i - 1] - static_cast<double>(i + 1) * sbf[i] / x);
    }
}

// Scale-invariant rolling 2-register forward Numerov for non-absorber centers (zero heap scratch)
std::complex<double> pgenll1m_fast(
    int l, double en, double h, int kmx, int kplx, double rs,
    double alpha, double beta,
    const double *rx, const std::complex<double> *v, const std::complex<double> *b,
    bool use_b, double expr,
    std::complex<double> sbf_l, std::complex<double> dsbf_l,
    std::complex<double> shf_l, std::complex<double> dshf_l) {
    using cd = std::complex<double>;
    const double a = static_cast<double>(l) * static_cast<double>(l + 1);
    const double hsq12 = (h * h) / 12.0;
    const int k_end = std::min(kmx - 1, kplx + 3);
    const int k_beg = kplx - 3;

    auto calc_am = [&](int i) -> cd {
        double rxi = rx[i];
        double arb = alpha * rxi + beta;
        double arb2 = arb * arb;
        return 1.0 + (rxi * rxi * (en - v[i]) - a -
                      beta * (alpha * rxi + 0.25 * beta) / arb2) * (hsq12 / arb2);
    };

    cd am_prev = calc_am(0);
    cd am_curr = calc_am(1);
    cd bm_curr = 2.0 * (6.0 - 5.0 * am_curr);

    cd phi_prev = std::pow(rx[0], expr) * std::sqrt(alpha + beta / rx[0]);
    cd phi_curr = std::pow(rx[1], expr) * std::sqrt(alpha + beta / rx[1]);

    cd p_win[7];
    if (0 >= k_beg && 0 <= k_end) p_win[0 - k_beg] = phi_prev;
    if (1 >= k_beg && 1 <= k_end) p_win[1 - k_beg] = phi_curr;

    for (int i = 1; i < k_end; ++i) {
        cd am_next = calc_am(i + 1);
        cd phi_next = (bm_curr * phi_curr - am_prev * phi_prev) / am_next;

        // Keep values bounded while preserving scale across the 7-pt interpolation window
        double mabs = std::max(std::abs(phi_next.real()), std::abs(phi_next.imag()));
        if (mabs > 1.0e100) {
            constexpr double inv_s = 1.0e-100;
            phi_curr *= inv_s;
            phi_next *= inv_s;
            for (int w = 0; w < 7; ++w) {
                if (k_beg + w <= i) p_win[w] *= inv_s;
            }
        }

        if (i + 1 >= k_beg && i + 1 <= k_end) {
            p_win[(i + 1) - k_beg] = phi_next;
        }
        phi_prev = phi_curr;
        phi_curr = phi_next;
        am_prev = am_curr;
        am_curr = am_next;
        bm_curr = 2.0 * (6.0 - 5.0 * am_curr);
    }

    for (int w = 0; w < 7; ++w) {
        int gi = k_beg + w;
        double rxi = rx[gi];
        cd fac = std::sqrt(rxi / (alpha * rxi + beta)) * (0.5 * FSC) / rxi;
        if (use_b) fac /= std::sqrt(b[gi]);
        p_win[w] *= fac;
    }

    cd ps(0.0, 0.0), dps(0.0, 0.0);
    cinterp_complex(rx + k_beg, p_win, 7, rs, ps, dps, true);
    cd x = dps / ps;
    cd ramff = sbf_l * x - dsbf_l;
    return ramff / (shf_l * x - dshf_l);
}

// Precomputed per-(energy, center) Numerov arrays + 7-point stencil weights
struct ContCenterPrecomp {
    int k_beg = 0;
    int k_end = 0;
    double r0 = 0.0, r1 = 0.0;
    double sqrt_ab_ratio = 0.0;
    std::vector<double> am0_r, am0_i, sc;
    std::vector<double> vso_r, vso_i;
    std::complex<double> st_fac[7]{};
    double st_wps[7]{};
    double st_wdps[7]{};

    void prepare(double en, double h, int kmx, int kplx, double rs,
                 double alpha, double beta, const double *rx,
                 const std::complex<double> *v, const std::complex<double> *b,
                 const std::complex<double> *vxso, int rel_mode) {
        using cd = std::complex<double>;
        k_end = std::min(kmx - 1, kplx + 3);
        k_beg = kplx - 3;
        r0 = rx[0];
        r1 = rx[1];
        sqrt_ab_ratio = std::sqrt((alpha + beta / r1) / (alpha + beta / r0));
        const double hsq12 = (h * h) / 12.0;
        const int n = k_end + 1;
        am0_r.resize(n);
        am0_i.resize(n);
        sc.resize(n);
        if (rel_mode == 2) {
            vso_r.resize(n);
            vso_i.resize(n);
        }
        for (int i = 0; i < n; ++i) {
            const double rxi = rx[i];
            const double arb = alpha * rxi + beta;
            const double inv_arb2 = 1.0 / (arb * arb);
            const double sci = hsq12 * inv_arb2;
            const double r2 = rxi * rxi;
            const cd vi = v[i];
            am0_r[i] = 1.0 + (r2 * (en - vi.real()) - beta * (alpha * rxi + 0.25 * beta) * inv_arb2) * sci;
            am0_i[i] = (-r2 * vi.imag()) * sci;
            sc[i] = sci;
            if (rel_mode == 2) {
                const cd vsoi = vxso[i];
                vso_r[i] = (r2 * vsoi.real()) * sci;
                vso_i[i] = (r2 * vsoi.imag()) * sci;
            }
        }
        const double *srx = rx + k_beg;
        for (int j = 0; j < 7; ++j) {
            double term = 1.0, denom = 1.0, dterm = 0.0;
            const double rj = srx[j];
            for (int i = 0; i < 7; ++i) {
                if (i == j) continue;
                denom *= (rj - srx[i]);
                term *= (rs - srx[i]);
                double dt1 = 1.0;
                for (int k = 0; k < 7; ++k) {
                    if (k == j || k == i) continue;
                    dt1 *= (rs - srx[k]);
                }
                dterm += dt1;
            }
            st_wps[j] = term / denom;
            st_wdps[j] = dterm / denom;
            cd fac = std::sqrt(rj / (alpha * rj + beta)) * (0.5 * FSC) / rj;
            if (rel_mode != 0) fac /= std::sqrt(b[k_beg + j]);
            st_fac[j] = fac;
        }
    }

    inline std::complex<double> solve_one(
        double a_ll, double expr, double c_so, int rel_mode,
        std::complex<double> sbf_l, std::complex<double> dsbf_l,
        std::complex<double> shf_l, std::complex<double> dshf_l) const {
        using cd = std::complex<double>;
        auto get_am = [&](int i) -> cd {
            double re = am0_r[i] - a_ll * sc[i];
            double im = am0_i[i];
            if (rel_mode == 2) {
                re -= c_so * vso_r[i];
                im -= c_so * vso_i[i];
            }
            return cd(re, im);
        };
        cd am_prev = get_am(0);
        cd am_curr = get_am(1);
        cd bm_curr(12.0 - 10.0 * am_curr.real(), -10.0 * am_curr.imag());

        cd phi_prev(1.0, 0.0);
        cd phi_curr(std::exp(expr * std::log(r1 / r0)) * sqrt_ab_ratio, 0.0);
        cd ps(0.0, 0.0), dps(0.0, 0.0);
        if (0 >= k_beg && 0 <= k_end) {
            int w = 0 - k_beg;
            cd pp = phi_prev * st_fac[w];
            ps += pp * st_wps[w];
            dps += pp * st_wdps[w];
        }
        if (1 >= k_beg && 1 <= k_end) {
            int w = 1 - k_beg;
            cd pp = phi_curr * st_fac[w];
            ps += pp * st_wps[w];
            dps += pp * st_wdps[w];
        }
        for (int i = 1; i < k_end; ++i) {
            cd am_next = get_am(i + 1);
            double nr = bm_curr.real() * phi_curr.real() - bm_curr.imag() * phi_curr.imag() -
                        (am_prev.real() * phi_prev.real() - am_prev.imag() * phi_prev.imag());
            double ni = bm_curr.real() * phi_curr.imag() + bm_curr.imag() * phi_curr.real() -
                        (am_prev.real() * phi_prev.imag() + am_prev.imag() * phi_prev.real());
            double inv_n2 = 1.0 / (am_next.real() * am_next.real() + am_next.imag() * am_next.imag());
            cd phi_next((nr * am_next.real() + ni * am_next.imag()) * inv_n2,
                        (ni * am_next.real() - nr * am_next.imag()) * inv_n2);
            double mabs = std::max(std::abs(phi_next.real()), std::abs(phi_next.imag()));
            if (mabs > 1.0e100) {
                constexpr double inv_s = 1.0e-100;
                phi_curr *= inv_s;
                phi_next *= inv_s;
                ps *= inv_s;
                dps *= inv_s;
            }
            if (i + 1 >= k_beg && i + 1 <= k_end) {
                int w = (i + 1) - k_beg;
                cd pp = phi_next * st_fac[w];
                ps += pp * st_wps[w];
                dps += pp * st_wdps[w];
            }
            phi_prev = phi_curr;
            phi_curr = phi_next;
            am_prev = am_curr;
            am_curr = am_next;
            bm_curr = cd(12.0 - 10.0 * am_next.real(), -10.0 * am_next.imag());
        }
        cd x = dps / ps;
        cd ramff = sbf_l * x - dsbf_l;
        return ramff / (shf_l * x - dshf_l);
    }

#if defined(__AVX2__) && defined(__FMA__)
    inline void solve_batch4(
        const double a_ll[4], const double expr[4], const double c_so[4], int rel_mode,
        const std::complex<double> sbf_l[4], const std::complex<double> dsbf_l[4],
        const std::complex<double> shf_l[4], const std::complex<double> dshf_l[4],
        std::complex<double> out_t[4]) const {
        using cd = std::complex<double>;
        const __m256d va = _mm256_loadu_pd(a_ll);
        const __m256d vcso = _mm256_loadu_pd(c_so);
        const __m256d v12 = _mm256_set1_pd(12.0);
        const __m256d v10 = _mm256_set1_pd(10.0);
        const __m256d vneg10 = _mm256_set1_pd(-10.0);

        auto load_am = [&](int i, __m256d &ar, __m256d &ai) {
            ar = _mm256_fnmadd_pd(va, _mm256_set1_pd(sc[i]), _mm256_set1_pd(am0_r[i]));
            ai = _mm256_set1_pd(am0_i[i]);
            if (rel_mode == 2) {
                ar = _mm256_fnmadd_pd(vcso, _mm256_set1_pd(vso_r[i]), ar);
                ai = _mm256_fnmadd_pd(vcso, _mm256_set1_pd(vso_i[i]), ai);
            }
        };

        __m256d am_prev_r, am_prev_i, am_curr_r, am_curr_i;
        load_am(0, am_prev_r, am_prev_i);
        load_am(1, am_curr_r, am_curr_i);
        __m256d bm_r = _mm256_fnmadd_pd(v10, am_curr_r, v12);
        __m256d bm_i = _mm256_mul_pd(vneg10, am_curr_i);

        __m256d phi_prev_r = _mm256_set1_pd(1.0);
        __m256d phi_prev_i = _mm256_setzero_pd();
        const double log_r1r0 = std::log(r1 / r0);
        __m256d phi_curr_r = _mm256_setr_pd(
            std::exp(expr[0] * log_r1r0) * sqrt_ab_ratio,
            std::exp(expr[1] * log_r1r0) * sqrt_ab_ratio,
            std::exp(expr[2] * log_r1r0) * sqrt_ab_ratio,
            std::exp(expr[3] * log_r1r0) * sqrt_ab_ratio);
        __m256d phi_curr_i = _mm256_setzero_pd();

        __m256d ps_r = _mm256_setzero_pd(), ps_i = _mm256_setzero_pd();
        __m256d dps_r = _mm256_setzero_pd(), dps_i = _mm256_setzero_pd();

        auto accum_st = [&](int gi, __m256d pr, __m256d pi) {
            if (gi >= k_beg && gi <= k_end) {
                int w = gi - k_beg;
                __m256d fr = _mm256_set1_pd(st_fac[w].real());
                __m256d fi = _mm256_set1_pd(st_fac[w].imag());
                __m256d ppr = _mm256_fmsub_pd(pr, fr, _mm256_mul_pd(pi, fi));
                __m256d ppi = _mm256_fmadd_pd(pr, fi, _mm256_mul_pd(pi, fr));
                __m256d wps = _mm256_set1_pd(st_wps[w]);
                __m256d wdps = _mm256_set1_pd(st_wdps[w]);
                ps_r = _mm256_fmadd_pd(ppr, wps, ps_r);
                ps_i = _mm256_fmadd_pd(ppi, wps, ps_i);
                dps_r = _mm256_fmadd_pd(ppr, wdps, dps_r);
                dps_i = _mm256_fmadd_pd(ppi, wdps, dps_i);
            }
        };
        accum_st(0, phi_prev_r, phi_prev_i);
        accum_st(1, phi_curr_r, phi_curr_i);

        const __m256d sign_mask = _mm256_set1_pd(-0.0);
        const __m256d v_lim = _mm256_set1_pd(1.0e100);
        const __m256d v_inv_s = _mm256_set1_pd(1.0e-100);
        const __m256d v_one = _mm256_set1_pd(1.0);

        for (int i = 1; i < k_end; ++i) {
            __m256d am_next_r, am_next_i;
            load_am(i + 1, am_next_r, am_next_i);

            __m256d t1_r = _mm256_fmsub_pd(bm_r, phi_curr_r, _mm256_mul_pd(bm_i, phi_curr_i));
            __m256d t1_i = _mm256_fmadd_pd(bm_r, phi_curr_i, _mm256_mul_pd(bm_i, phi_curr_r));
            __m256d t0_r = _mm256_fmsub_pd(am_prev_r, phi_prev_r, _mm256_mul_pd(am_prev_i, phi_prev_i));
            __m256d t0_i = _mm256_fmadd_pd(am_prev_r, phi_prev_i, _mm256_mul_pd(am_prev_i, phi_prev_r));
            __m256d nr = _mm256_sub_pd(t1_r, t0_r);
            __m256d ni = _mm256_sub_pd(t1_i, t0_i);

            __m256d n2 = _mm256_fmadd_pd(am_next_r, am_next_r, _mm256_mul_pd(am_next_i, am_next_i));
            __m256d inv_n2 = _mm256_div_pd(v_one, n2);
            __m256d phi_next_r = _mm256_mul_pd(_mm256_fmadd_pd(nr, am_next_r, _mm256_mul_pd(ni, am_next_i)), inv_n2);
            __m256d phi_next_i = _mm256_mul_pd(_mm256_fmsub_pd(ni, am_next_r, _mm256_mul_pd(nr, am_next_i)), inv_n2);

            __m256d abs_r = _mm256_andnot_pd(sign_mask, phi_next_r);
            __m256d abs_i = _mm256_andnot_pd(sign_mask, phi_next_i);
            __m256d mabs = _mm256_max_pd(abs_r, abs_i);
            __m256d over = _mm256_cmp_pd(mabs, v_lim, _CMP_GT_OQ);
            if (_mm256_movemask_pd(over) != 0) {
                __m256d sf = _mm256_blendv_pd(v_one, v_inv_s, over);
                phi_curr_r = _mm256_mul_pd(phi_curr_r, sf);
                phi_curr_i = _mm256_mul_pd(phi_curr_i, sf);
                phi_next_r = _mm256_mul_pd(phi_next_r, sf);
                phi_next_i = _mm256_mul_pd(phi_next_i, sf);
                ps_r = _mm256_mul_pd(ps_r, sf);
                ps_i = _mm256_mul_pd(ps_i, sf);
                dps_r = _mm256_mul_pd(dps_r, sf);
                dps_i = _mm256_mul_pd(dps_i, sf);
            }

            accum_st(i + 1, phi_next_r, phi_next_i);
            phi_prev_r = phi_curr_r;
            phi_prev_i = phi_curr_i;
            phi_curr_r = phi_next_r;
            phi_curr_i = phi_next_i;
            am_prev_r = am_curr_r;
            am_prev_i = am_curr_i;
            am_curr_r = am_next_r;
            am_curr_i = am_next_i;
            bm_r = _mm256_fnmadd_pd(v10, am_next_r, v12);
            bm_i = _mm256_mul_pd(vneg10, am_next_i);
        }

        alignas(32) double r_ps[4], i_ps[4], r_dps[4], i_dps[4];
        _mm256_store_pd(r_ps, ps_r);
        _mm256_store_pd(i_ps, ps_i);
        _mm256_store_pd(r_dps, dps_r);
        _mm256_store_pd(i_dps, dps_i);
        for (int k = 0; k < 4; ++k) {
            cd x = cd(r_dps[k], i_dps[k]) / cd(r_ps[k], i_ps[k]);
            cd ramff = sbf_l[k] * x - dsbf_l[k];
            out_t[k] = ramff / (shf_l[k] * x - dshf_l[k]);
        }
    }
#endif
};

// Pure-FP32 Summed First-Difference Numerov solver for single precision CPU & Hybrid CPU workers
struct ContCenterPrecompFp32 {
    int k_beg = 0;
    int k_end = 0;
    double r0_d = 0.0, r1_d = 0.0;
    double sqrt_ab_ratio_d = 0.0;
    std::vector<float> g0_r, g0_i, sc;
    std::vector<float> vso_r, vso_i;
    std::complex<double> st_fac[7]{};
    double st_wps[7]{};
    double st_wdps[7]{};

    void prepare(double en, double h, int kmx, int kplx, double rs,
                 double alpha, double beta, const double *rx,
                 const std::complex<double> *v, const std::complex<double> *b,
                 const std::complex<double> *vxso, int rel_mode) {
        using cd = std::complex<double>;
        k_end = std::min(kmx - 1, kplx + 3);
        k_beg = kplx - 3;
        r0_d = rx[0];
        r1_d = rx[1];
        sqrt_ab_ratio_d = std::sqrt((alpha + beta / r1_d) / (alpha + beta / r0_d));
        const float hsq12_f = static_cast<float>((h * h) / 12.0);
        const float en_f = static_cast<float>(en);
        const float alpha_f = static_cast<float>(alpha);
        const float beta_f = static_cast<float>(beta);
        const int n = k_end + 1;
        g0_r.resize(n);
        g0_i.resize(n);
        sc.resize(n);
        if (rel_mode == 2) {
            vso_r.resize(n);
            vso_i.resize(n);
        }
        for (int i = 0; i < n; ++i) {
            const float rxi = static_cast<float>(rx[i]);
            const float arb = alpha_f * rxi + beta_f;
            const float inv_arb2 = 1.0f / (arb * arb);
            const float sci = hsq12_f * inv_arb2;
            const float r2 = rxi * rxi;
            const cd &vi = v[i];
            g0_r[i] = (r2 * (en_f - static_cast<float>(vi.real())) -
                       beta_f * (alpha_f * rxi + 0.25f * beta_f) * inv_arb2) * sci;
            g0_i[i] = (-r2 * static_cast<float>(vi.imag())) * sci;
            sc[i] = sci;
            if (rel_mode == 2) {
                const cd &vsoi = vxso[i];
                vso_r[i] = (r2 * static_cast<float>(vsoi.real())) * sci;
                vso_i[i] = (r2 * static_cast<float>(vsoi.imag())) * sci;
            }
        }
        const double *srx = rx + k_beg;
        for (int j = 0; j < 7; ++j) {
            double term = 1.0, denom = 1.0, dterm = 0.0;
            const double rj = srx[j];
            for (int i = 0; i < 7; ++i) {
                if (i == j) continue;
                denom *= (rj - srx[i]);
                term *= (rs - srx[i]);
                double dt1 = 1.0;
                for (int k = 0; k < 7; ++k) {
                    if (k == j || k == i) continue;
                    dt1 *= (rs - srx[k]);
                }
                dterm += dt1;
            }
            st_wps[j] = term / denom;
            st_wdps[j] = dterm / denom;
            cd fac = std::sqrt(rj / (alpha * rj + beta)) * (0.5 * FSC) / rj;
            if (rel_mode != 0) fac /= std::sqrt(b[k_beg + j]);
            st_fac[j] = fac;
        }
    }

    inline std::complex<double> solve_one(
        float a_ll, float expr, float c_so, int rel_mode,
        std::complex<double> sbf_l, std::complex<double> dsbf_l,
        std::complex<double> shf_l, std::complex<double> dshf_l) const {
        using cd = std::complex<double>;
        using cf = std::complex<float>;
        auto get_g = [&](int i) -> cf {
            float gr = g0_r[i] - a_ll * sc[i];
            float gi = g0_i[i];
            if (rel_mode == 2) {
                gr -= c_so * vso_r[i];
                gi -= c_so * vso_i[i];
            }
            return cf(gr, gi);
        };
        cf g0_c = get_g(0);
        cf g_curr = get_g(1);
        float dp10 = static_cast<float>(
            std::expm1(static_cast<double>(expr) * std::log(r1_d / r0_d)) * sqrt_ab_ratio_d +
            (sqrt_ab_ratio_d - 1.0));
        cf p_curr(1.0f + dp10, 0.0f);
        cf g1p1 = g_curr * p_curr;
        cf y_curr = p_curr + g1p1;
        cf delta(dp10 + g1p1.real() - g0_c.real(), g1p1.imag() - g0_c.imag());

        cd ps(0.0, 0.0), dps(0.0, 0.0);
        if (0 >= k_beg && 0 <= k_end) {
            int w = 0 - k_beg;
            cd pp = st_fac[w];
            ps += pp * st_wps[w];
            dps += pp * st_wdps[w];
        }
        if (1 >= k_beg && 1 <= k_end) {
            int w = 1 - k_beg;
            cd pp = cd(static_cast<double>(p_curr.real()), static_cast<double>(p_curr.imag())) * st_fac[w];
            ps += pp * st_wps[w];
            dps += pp * st_wdps[w];
        }
        for (int i = 1; i < k_end; ++i) {
            cf g_next = get_g(i + 1);
            delta -= 12.0f * (g_curr * p_curr);
            y_curr += delta;
            float br = 1.0f + g_next.real();
            float bi = g_next.imag();
            float inv_b2 = 1.0f / (br * br + bi * bi);
            p_curr = cf((y_curr.real() * br + y_curr.imag() * bi) * inv_b2,
                        (y_curr.imag() * br - y_curr.real() * bi) * inv_b2);
            g_curr = g_next;

            float maxy = std::max(std::abs(y_curr.real()), std::abs(y_curr.imag()));
            if (maxy > 0x1.0p+64f) {
                constexpr float kDownF = 0x1.0p-64f;
                constexpr double kDownD = 0x1.0p-64;
                y_curr *= kDownF;
                delta *= kDownF;
                p_curr *= kDownF;
                ps *= kDownD;
                dps *= kDownD;
            } else if (maxy > 0.0f && maxy < 0x1.0p-64f) {
                constexpr float kUpF = 0x1.0p+64f;
                constexpr double kUpD = 0x1.0p+64;
                y_curr *= kUpF;
                delta *= kUpF;
                p_curr *= kUpF;
                ps *= kUpD;
                dps *= kUpD;
            }

            if (i + 1 >= k_beg && i + 1 <= k_end) {
                int w = (i + 1) - k_beg;
                cd pp = cd(static_cast<double>(p_curr.real()), static_cast<double>(p_curr.imag())) * st_fac[w];
                ps += pp * st_wps[w];
                dps += pp * st_wdps[w];
            }
        }
        cd x = dps / ps;
        cd ramff = sbf_l * x - dsbf_l;
        return ramff / (shf_l * x - dshf_l);
    }

#if defined(__AVX2__) && defined(__FMA__)
    inline void solve_batch8(
        const float a_ll[8], const float expr[8], const float c_so[8], int rel_mode,
        const std::complex<double> sbf_l[8], const std::complex<double> dsbf_l[8],
        const std::complex<double> shf_l[8], const std::complex<double> dshf_l[8],
        std::complex<double> out_t[8]) const {
        using cd = std::complex<double>;
        const __m256 va = _mm256_loadu_ps(a_ll);
        const __m256 vcso = _mm256_loadu_ps(c_so);
        const __m256 v12 = _mm256_set1_ps(12.0f);
        const __m256 v_one = _mm256_set1_ps(1.0f);
        const __m256 v_zero = _mm256_setzero_ps();
        const __m256 sign_mask = _mm256_set1_ps(-0.0f);
        const __m256 v_hi = _mm256_set1_ps(0x1.0p+64f);
        const __m256 v_lo = _mm256_set1_ps(0x1.0p-64f);
        const __m256 v_down = _mm256_set1_ps(0x1.0p-64f);
        const __m256 v_up = _mm256_set1_ps(0x1.0p+64f);

        auto load_g = [&](int i, __m256 &gr, __m256 &gi) {
            gr = _mm256_fnmadd_ps(va, _mm256_set1_ps(sc[i]), _mm256_set1_ps(g0_r[i]));
            gi = _mm256_set1_ps(g0_i[i]);
            if (rel_mode == 2) {
                gr = _mm256_fnmadd_ps(vcso, _mm256_set1_ps(vso_r[i]), gr);
                gi = _mm256_fnmadd_ps(vcso, _mm256_set1_ps(vso_i[i]), gi);
            }
        };

        __m256 g0c_r, g0c_i, gc_r, gc_i;
        load_g(0, g0c_r, g0c_i);
        load_g(1, gc_r, gc_i);

        alignas(32) float dp10_arr[8];
        const double log_r1r0 = std::log(r1_d / r0_d);
        for (int k = 0; k < 8; ++k) {
            dp10_arr[k] = static_cast<float>(
                std::expm1(static_cast<double>(expr[k]) * log_r1r0) * sqrt_ab_ratio_d +
                (sqrt_ab_ratio_d - 1.0));
        }
        __m256 vdp10 = _mm256_load_ps(dp10_arr);
        __m256 p_r = _mm256_add_ps(v_one, vdp10);
        __m256 p_i = v_zero;
        __m256 g1p1_r = _mm256_mul_ps(gc_r, p_r);
        __m256 g1p1_i = _mm256_mul_ps(gc_i, p_r);
        __m256 y_r = _mm256_add_ps(p_r, g1p1_r);
        __m256 y_i = g1p1_i;
        __m256 del_r = _mm256_add_ps(vdp10, _mm256_sub_ps(g1p1_r, g0c_r));
        __m256 del_i = _mm256_sub_ps(g1p1_i, g0c_i);

        cd ps[8]{}, dps[8]{};
        auto accum_st = [&](int gi, __m256 pr, __m256 pi) {
            if (gi >= k_beg && gi <= k_end) {
                int w = gi - k_beg;
                alignas(32) float rr[8], ii[8];
                _mm256_store_ps(rr, pr);
                _mm256_store_ps(ii, pi);
                const cd fac = st_fac[w];
                const double wps = st_wps[w];
                const double wdps = st_wdps[w];
                for (int k = 0; k < 8; ++k) {
                    cd pp = cd(static_cast<double>(rr[k]), static_cast<double>(ii[k])) * fac;
                    ps[k] += pp * wps;
                    dps[k] += pp * wdps;
                }
            }
        };
        accum_st(0, v_one, v_zero);
        accum_st(1, p_r, p_i);

        for (int i = 1; i < k_end; ++i) {
            __m256 gn_r, gn_i;
            load_g(i + 1, gn_r, gn_i);

            __m256 gp_r = _mm256_fmsub_ps(gc_r, p_r, _mm256_mul_ps(gc_i, p_i));
            __m256 gp_i = _mm256_fmadd_ps(gc_r, p_i, _mm256_mul_ps(gc_i, p_r));
            del_r = _mm256_fnmadd_ps(v12, gp_r, del_r);
            del_i = _mm256_fnmadd_ps(v12, gp_i, del_i);
            y_r = _mm256_add_ps(y_r, del_r);
            y_i = _mm256_add_ps(y_i, del_i);

            __m256 b_r = _mm256_add_ps(v_one, gn_r);
            __m256 b2 = _mm256_fmadd_ps(b_r, b_r, _mm256_mul_ps(gn_i, gn_i));
            __m256 inv_b2 = _mm256_div_ps(v_one, b2);
            p_r = _mm256_mul_ps(_mm256_fmadd_ps(y_r, b_r, _mm256_mul_ps(y_i, gn_i)), inv_b2);
            p_i = _mm256_mul_ps(_mm256_fmsub_ps(y_i, b_r, _mm256_mul_ps(y_r, gn_i)), inv_b2);
            gc_r = gn_r;
            gc_i = gn_i;

            __m256 abs_r = _mm256_andnot_ps(sign_mask, y_r);
            __m256 abs_i = _mm256_andnot_ps(sign_mask, y_i);
            __m256 maxy = _mm256_max_ps(abs_r, abs_i);
            __m256 over = _mm256_cmp_ps(maxy, v_hi, _CMP_GT_OQ);
            int omask = _mm256_movemask_ps(over);
            if (omask != 0) {
                __m256 sf = _mm256_blendv_ps(v_one, v_down, over);
                y_r = _mm256_mul_ps(y_r, sf);
                y_i = _mm256_mul_ps(y_i, sf);
                del_r = _mm256_mul_ps(del_r, sf);
                del_i = _mm256_mul_ps(del_i, sf);
                p_r = _mm256_mul_ps(p_r, sf);
                p_i = _mm256_mul_ps(p_i, sf);
                if (i + 1 >= k_beg) {
                    constexpr double kDownD = 0x1.0p-64;
                    for (int k = 0; k < 8; ++k) {
                        if (omask & (1 << k)) { ps[k] *= kDownD; dps[k] *= kDownD; }
                    }
                }
            } else {
                __m256 under = _mm256_and_ps(_mm256_cmp_ps(maxy, v_zero, _CMP_GT_OQ),
                                             _mm256_cmp_ps(maxy, v_lo, _CMP_LT_OQ));
                int umask = _mm256_movemask_ps(under);
                if (umask != 0) {
                    __m256 sf = _mm256_blendv_ps(v_one, v_up, under);
                    y_r = _mm256_mul_ps(y_r, sf);
                    y_i = _mm256_mul_ps(y_i, sf);
                    del_r = _mm256_mul_ps(del_r, sf);
                    del_i = _mm256_mul_ps(del_i, sf);
                    p_r = _mm256_mul_ps(p_r, sf);
                    p_i = _mm256_mul_ps(p_i, sf);
                    if (i + 1 >= k_beg) {
                        constexpr double kUpD = 0x1.0p+64;
                        for (int k = 0; k < 8; ++k) {
                            if (umask & (1 << k)) { ps[k] *= kUpD; dps[k] *= kUpD; }
                        }
                    }
                }
            }

            if (i + 1 >= k_beg) {
                accum_st(i + 1, p_r, p_i);
            }
        }

        for (int k = 0; k < 8; ++k) {
            cd x = dps[k] / ps[k];
            cd ramff = sbf_l[k] * x - dsbf_l[k];
            out_t[k] = ramff / (shf_l[k] * x - dshf_l[k]);
        }
    }
#endif
};

// Full-wavefunction regular pgenll1m matching phagen_scf.f for absorber
void pgenll1m_full(
    int l, double en, double h, int kmx, int kplx, double rs,
    double alpha, double beta, std::complex<double> xe,
    const double *rx, const std::complex<double> *v, const std::complex<double> *b,
    double expr,
    std::complex<double> sbf_l, std::complex<double> dsbf_l,
    std::complex<double> shf_l, std::complex<double> dshf_l,
    std::complex<double> *p_out,
    std::complex<double> &ramf, std::complex<double> &stmat) {
    using cd = std::complex<double>;
    const double a = static_cast<double>(l) * static_cast<double>(l + 1);
    const double hsq12 = (h * h) / 12.0;

    auto calc_am = [&](int i) -> cd {
        double rxi = rx[i];
        double arb = alpha * rxi + beta;
        double arb2 = arb * arb;
        return 1.0 + (rxi * rxi * (en - v[i]) - a -
                      beta * (alpha * rxi + 0.25 * beta) / arb2) * (hsq12 / arb2);
    };

    cd am_prev = calc_am(0);
    cd am_curr = calc_am(1);
    cd bm_curr = 2.0 * (6.0 - 5.0 * am_curr);

    p_out[0] = std::pow(rx[0], expr) * std::sqrt(alpha + beta / rx[0]);
    p_out[1] = std::pow(rx[1], expr) * std::sqrt(alpha + beta / rx[1]);
    for (int i = 1; i < kmx - 1; ++i) {
        cd am_next = calc_am(i + 1);
        p_out[i + 1] = (bm_curr * p_out[i] - am_prev * p_out[i - 1]) / am_next;
        am_prev = am_curr;
        am_curr = am_next;
        bm_curr = 2.0 * (6.0 - 5.0 * am_curr);
    }

    for (int i = 0; i < kmx; ++i) {
        double rxi = rx[i];
        p_out[i] *= std::sqrt(rxi / (alpha * rxi + beta)) * (0.5 * FSC) / std::sqrt(b[i]) / rxi;
    }

    cd ps(0.0, 0.0), dps(0.0, 0.0);
    cinterp_complex(rx + (kplx - 3), p_out + (kplx - 3), 7, rs, ps, dps, true);
    cd x = dps / ps;
    cd ramff = sbf_l * x - dsbf_l;
    stmat = ramff / (shf_l * x - dshf_l);
    ramf = (ramff * ps * rs * rs * PI) * (xe / PI);
}

// Irregular inward Numerov pgenll2 matching phagen_scf.f
void pgenll2(
    int l, double en, double h, int kmax,
    double alpha, double beta,
    const double *rx, const std::complex<double> *v, const std::complex<double> *b,
    std::complex<double> pkmx, std::complex<double> pkmx1,
    std::complex<double> *p_out) {
    using cd = std::complex<double>;
    const double a = static_cast<double>(l) * static_cast<double>(l + 1);
    const double hsq12 = (h * h) / 12.0;

    std::vector<cd> am(kmax), bm(kmax), vm(kmax), um(kmax);
    for (int i = 0; i < kmax; ++i) {
        double rxi = rx[i];
        double arb = alpha * rxi + beta;
        double arb2 = arb * arb;
        am[i] = 1.0 + (rxi * rxi * (en - v[i]) - a -
                       beta * (alpha * rxi + 0.25 * beta) / arb2) * (hsq12 / arb2);
        bm[i] = 2.0 * (6.0 - 5.0 * am[i]);
    }
    vm[kmax - 1] = cd(0.0, 0.0);
    um[kmax - 1] = pkmx * std::sqrt(alpha + beta / rx[kmax - 1]);
    for (int i = kmax - 2; i >= 1; --i) {
        cd dnm = bm[i] - am[i + 1] * vm[i + 1];
        vm[i] = am[i - 1] / dnm;
        um[i] = am[i + 1] * um[i + 1] / dnm;
    }

    p_out[kmax - 1] = pkmx * std::sqrt(alpha + beta / rx[kmax - 1]);
    p_out[kmax - 2] = pkmx1 * std::sqrt(alpha + beta / rx[kmax - 2]);
    for (int i = kmax - 2; i >= 1; --i) {
        p_out[i - 1] = (p_out[i] - um[i]) / vm[i];
    }
    for (int i = 0; i < kmax; ++i) {
        double rxi = rx[i];
        p_out[i] *= std::sqrt(rxi / (alpha * rxi + beta)) * (0.5 * FSC) / std::sqrt(b[i]) / rxi;
    }
}

void defint0_c(const std::complex<double> *f, double dx, int kmax, std::complex<double> &a) {
    using cd = std::complex<double>;
    constexpr double s720 = 720.0;
    cd f0(0.0, 0.0);
    a = dx * (251.0 * f0 + 646.0 * f[0] - 264.0 * f[1] + 106.0 * f[2] - 19.0 * f[3]) / s720;
    a += dx * (-19.0 * f0 + 346.0 * f[0] + 456.0 * f[1] - 74.0 * f[2] + 11.0 * f[3]) / s720;
    a += dx * (11.0 * f0 - 74.0 * f[0] + 456.0 * f[1] + 346.0 * f[2] - 19.0 * f[3]) / s720;
    for (int k = 3; k < kmax; ++k) {
        a += dx * (9.0 * f[k] + 19.0 * f[k - 1] - 5.0 * f[k - 2] + f[k - 3]) / 24.0;
    }
}

void defint1_c(const std::complex<double> *f, double dx, int kmax, std::complex<double> &a) {
    // Matches Fortran DEFINT1(..., ID=1): K0 = 0, F0 = (0.0, 0.0)
    defint0_c(f, dx, kmax, a);
}

void integrcm_c(const std::complex<double> *f, double dx, int kmax, std::complex<double> *a) {
    // Matches Fortran INTEGRCM(..., ID=1): K0 = 0, F0 = (0.0, 0.0)
    using cd = std::complex<double>;
    constexpr double s720 = 720.0;
    cd f0(0.0, 0.0);
    a[0] = dx * (251.0 * f0 + 646.0 * f[0] - 264.0 * f[1] + 106.0 * f[2] - 19.0 * f[3]) / s720;
    a[1] = a[0] + dx * (-19.0 * f0 + 346.0 * f[0] + 456.0 * f[1] - 74.0 * f[2] + 11.0 * f[3]) / s720;
    a[2] = a[1] + dx * (11.0 * f0 - 74.0 * f[0] + 456.0 * f[1] + 346.0 * f[2] - 19.0 * f[3]) / s720;
    for (int k = 3; k < kmax; ++k) {
        a[k] = a[k - 1] + dx * (9.0 * f[k] + 19.0 * f[k - 1] - 5.0 * f[k - 2] + f[k - 3]) / 24.0;
    }
}

struct RadialResult {
    std::complex<double> dmxx[2]{};
    std::complex<double> dmxx1[2]{};
    std::complex<double> dmxxa[2]{};
    std::complex<double> dmxxa1[2]{};
    std::complex<double> qmxx[3]{};
    std::complex<double> qmxx1[3]{};
    std::complex<double> qmxxa[3]{};
    std::complex<double> qmxxa1[3]{};
    std::complex<double> mdxx{};
    std::complex<double> mdxx1{};
    std::complex<double> mdxxa{};
    std::complex<double> mdxxa1{};
    std::complex<double> omxx[4]{};
    std::complex<double> omxx1[4]{};
    std::complex<double> omxxa[4]{};
    std::complex<double> omxxa1[4]{};
    std::complex<double> dqxx1[2][3]{};
};

inline double safe_num(double v) {
    return (std::abs(v) < 1.0e-99) ? 0.0 : v;
}

inline void append_spaces(std::string &out, int n) {
    if (n > 0) out.append(static_cast<size_t>(n), ' ');
}

inline void append_int(std::string &out, int val, int width) {
    char buf[32];
    auto res = std::to_chars(buf, buf + sizeof(buf), val);
    int len = static_cast<int>(res.ptr - buf);
    append_spaces(out, width - len);
    out.append(buf, static_cast<size_t>(len));
}

inline void append_fixed(std::string &out, double val, int prec, int width) {
    char buf[64];
    auto res = std::to_chars(buf, buf + sizeof(buf), val, std::chars_format::fixed, prec);
    int len = static_cast<int>(res.ptr - buf);
    append_spaces(out, width - len);
    out.append(buf, static_cast<size_t>(len));
}

inline void append_sci_upper(std::string &out, double val, int prec, int width) {
    char buf[64];
    auto res = std::to_chars(buf, buf + sizeof(buf), val, std::chars_format::scientific, prec);
    for (char *p = buf; p < res.ptr; ++p) {
        if (*p == 'e') *p = 'E';
    }
    int len = static_cast<int>(res.ptr - buf);
    append_spaces(out, width - len);
    out.append(buf, static_cast<size_t>(len));
}

inline void append_fortran_e12_5(std::string &out, double val) {
    if (!std::isfinite(val) || val == 0.0) {
        out.append(" 0.00000E+00", 12);
        return;
    }
    bool neg = (val < 0.0);
    double a = std::abs(val);
    char buf[32];
    auto res = std::to_chars(buf, buf + sizeof(buf), a, std::chars_format::scientific, 4);
    char *epos = nullptr;
    for (char *p = buf; p < res.ptr; ++p) {
        if (*p == 'e' || *p == 'E') {
            epos = p;
            break;
        }
    }
    if (!epos || (epos - buf) < 6) {
        out.append(" 0.00000E+00", 12);
        return;
    }
    int exp10 = 0;
    std::from_chars(epos + 1, res.ptr, exp10);
    exp10 += 1;  // shift d.ddddE+ee -> 0.dddddE+(ee+1) matching Fortran E12.5
    char fbuf[12];
    fbuf[0] = neg ? '-' : ' ';
    fbuf[1] = '0';
    fbuf[2] = '.';
    fbuf[3] = buf[0];
    fbuf[4] = buf[2];
    fbuf[5] = buf[3];
    fbuf[6] = buf[4];
    fbuf[7] = buf[5];
    char esign = (exp10 < 0) ? '-' : '+';
    int ae = std::abs(exp10);
    if (ae < 100) {
        fbuf[8] = 'E';
        fbuf[9] = esign;
        fbuf[10] = static_cast<char>('0' + (ae / 10));
        fbuf[11] = static_cast<char>('0' + (ae % 10));
    } else if (ae < 1000) {
        fbuf[8] = esign;
        fbuf[9] = static_cast<char>('0' + (ae / 100));
        fbuf[10] = static_cast<char>('0' + ((ae / 10) % 10));
        fbuf[11] = static_cast<char>('0' + (ae % 10));
    } else {
        std::memset(fbuf, '*', 12);
    }
    out.append(fbuf, 12);
}

class BufferedWriter {
public:
    explicit BufferedWriter(const char *path, size_t buf_sz = 1 << 20)
        : buf_(buf_sz), pos_(0) {
        fp_ = std::fopen(path, "wb");
    }
    ~BufferedWriter() { close(); }

    bool is_open() const { return fp_ != nullptr; }

    void write_bytes(const char *data, size_t n) {
        if (!fp_) return;
        if (pos_ + n > buf_.size()) {
            flush();
            if (n > buf_.size()) {
                std::fwrite(data, 1, n, fp_);
                return;
            }
        }
        std::memcpy(buf_.data() + pos_, data, n);
        pos_ += n;
    }

    void write_str(const char *s) {
        if (s) write_bytes(s, std::strlen(s));
    }

    void write_str(const std::string &s) {
        if (!s.empty()) write_bytes(s.data(), s.size());
    }

    template <typename... Args>
    void printf(const char *fmt, Args... args) {
        if (!fp_) return;
        if (buf_.size() - pos_ < 512) flush();
        int k = std::snprintf(buf_.data() + pos_, buf_.size() - pos_, fmt, args...);
        if (k < 0) return;
        if (static_cast<size_t>(k) >= buf_.size() - pos_) {
            flush();
            k = std::snprintf(buf_.data() + pos_, buf_.size() - pos_, fmt, args...);
            if (k > 0 && static_cast<size_t>(k) < buf_.size()) pos_ += static_cast<size_t>(k);
        } else {
            pos_ += static_cast<size_t>(k);
        }
    }

    void flush() {
        if (fp_ && pos_ > 0) {
            std::fwrite(buf_.data(), 1, pos_, fp_);
            pos_ = 0;
        }
    }

    void close() {
        flush();
        if (fp_) {
            std::fclose(fp_);
            fp_ = nullptr;
        }
    }

private:
    FILE *fp_ = nullptr;
    std::vector<char> buf_;
    size_t pos_ = 0;
};

}  // namespace

extern "C" void phagen_fast_try_(int *ifast_handled) {
    *ifast_handled = 0;

    g_last_phagen_stats.backend_used.store(0, std::memory_order_relaxed);
    g_last_phagen_stats.precision_used.store(PHAGEN_PRECISION_MIXED, std::memory_order_relaxed);
    g_last_phagen_stats.molpot_gpu_envs.store(0, std::memory_order_relaxed);
    g_last_phagen_stats.molpot_cpu_envs.store(0, std::memory_order_relaxed);
    g_last_phagen_stats.cont_gpu_units.store(0, std::memory_order_relaxed);
    g_last_phagen_stats.cont_cpu_units.store(0, std::memory_order_relaxed);
    g_last_phagen_stats.gpu_vram_bytes.store(0, std::memory_order_relaxed);

    if (env_is_false("MSSPEC_PHAGEN_FAST")) return;

    const int precision_mode = parse_phagen_precision_mode();
    const int raw_backend_req = parse_phagen_backend_request(); // 0=smart_auto, 1=cpu, 2=gpu, 3=hybrid
    g_last_phagen_stats.precision_used.store(precision_mode, std::memory_order_relaxed);

    const bool do_profile = env_is_true("MSSPEC_PHAGEN_PROFILE");
    using ProfClock = std::chrono::steady_clock;
    auto prof_now = []() { return ProfClock::now(); };
    auto prof_ms = [](ProfClock::time_point t0, ProfClock::time_point t1) {
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    };
    const auto t_start = prof_now();

    InputConfig cfg;
    if (!parse_input_ms("../input/input.ms", cfg)) return;

    int ihole = 0;
    int l0i = 0;
    if (cfg.calctype == "led") {
        ihole = 0;
        l0i = 0;
    } else {
        if (!map_edge(cfg.edge, ihole, l0i)) return;
    }

    // Check optional radial potential cutoff
    double pot_rcut = 0.0;
    if (const char *rc = std::getenv("MSSPEC_PHAGEN_POT_RCUT")) {
        double v = 0.0;
        if (parse_double_f(rc, v) && v > 0.0) pot_rcut = v;
    }

    const int n_atoms = static_cast<int>(cfg.atoms.size());

    // Match MOLDAT potype -> (iexcpot, irho, imvhl, nedhlp, ipot)
    int iexcpot = 5;
    int irho = 2;
    int imvhl = 1;
    int nedhlp = 0;
    int ipot = 1;
    if (cfg.potype == "xalph") {
        iexcpot = 1; irho = 0; imvhl = 0; nedhlp = 0; ipot = 0;
    } else if (cfg.potype == "dhrel") {
        iexcpot = 2; irho = 2; imvhl = 0; nedhlp = 1; ipot = 0;
    } else if (cfg.potype == "hdrel") {
        iexcpot = 3; irho = 2; imvhl = 0; nedhlp = 0; ipot = 0;
    } else if (cfg.potype == "dhcmp") {
        iexcpot = 4; irho = 2; imvhl = 1; nedhlp = 1; ipot = 1;
    } else {  // hedin
        iexcpot = 5; irho = 2; imvhl = 1; nedhlp = 0; ipot = 1;
    }

    int rel_mode = 0;
    if (cfg.relc == "sr") rel_mode = 1;
    else if (cfg.relc == "so") rel_mode = 2;

    // Determine energy grid matching inctrl_v2 / cont_sub
    int kxe = 1;
    if (cfg.delta > 0.0 && cfg.emax > cfg.emin) {
        kxe = static_cast<int>(std::llround((cfg.emax - cfg.emin) / cfg.delta + 1.0));
    }
    if (kxe < 1) kxe = 1;
    double de = (kxe > 1) ? cfg.delta : 0.0;
    std::vector<double> e_ryd(kxe);
    for (int ie = 0; ie < kxe; ++ie) {
        e_ryd[ie] = cfg.emin + static_cast<double>(ie) * de;
    }

    // Create output directories matching phagen()
    mkdir_p("div/wf");
    mkdir_p("plot");
    mkdir_p("tl");
    mkdir_p("clus");

    const auto t_atom0 = prof_now();
    // Step 1: Resolve ionization threshold cip is unused in fast path (skip dead phagen_f_calc_edge_)

    // Step 2: Build unique species (Z, ihole_eff, xion) via thread-safe cached Dirac-Fock
    int abs_ihole = (cfg.charelx == "ex" && cfg.calctype != "led") ? ihole : 0;
    std::vector<SpeciesData> species;
    std::vector<int> atom_sp(n_atoms);
    bool zero_alphap = (iexcpot == 4 || iexcpot == 5);
    double z1_tol_cfg = 1.0e-8;
    if (const char *zt = std::getenv("MSSPEC_PHAGEN_Z1_TOL")) {
        double v = 0.0;
        if (parse_double_f(zt, v) && v > 0.0) z1_tol_cfg = v;
    }
    uint64_t z1_tol_bits = 0;
    std::memcpy(&z1_tol_bits, &z1_tol_cfg, sizeof(uint64_t));

    auto get_or_add_species = [&](int z, int h_eff, double xion) -> int {
        for (int s = 0; s < static_cast<int>(species.size()); ++s) {
            if (species[s].z == z && species[s].ihole == h_eff &&
                std::abs(species[s].xion - xion) < 1e-12) {
                return s;
            }
        }
        uint64_t xion_bits = 0;
        std::memcpy(&xion_bits, &xion, sizeof(uint64_t));
        SpeciesCacheKey key{z, h_eff, xion_bits, zero_alphap, z1_tol_bits};
        {
            std::lock_guard<std::mutex> lk(g_species_cache_mutex);
            for (const auto &entry : g_species_cache) {
                if (entry.first == key) {
                    species.push_back(*entry.second);
                    return static_cast<int>(species.size() - 1);
                }
            }
        }

        auto sp_ptr = std::make_shared<SpeciesData>();
        SpeciesData &sp = *sp_ptr;
        sp.z = z;
        sp.ihole = h_eff;
        sp.xion = xion;
        sp.alphap = (zero_alphap || z == 0) ? 0.0 : ALPHAP_TABLE[std::clamp(z, 0, 100)];
        build_hs_mesh(z, sp.rad.data());
        std::fill(sp.ro.begin(), sp.ro.end(), 0.0);
        if (z > 0) {
            // RHOAT passes RMESH(1), RO(1,M,1) (0-based index 0!) to atom_sub
            phagen_f_atom_rho_(&sp.z, &sp.ihole, &sp.xion, sp.rad.data(), sp.ro.data());
            // Verify 1e-11 tail cutoff
            for (int j = 0; j < 441; ++j) {
                if (std::abs(sp.ro[j]) < 1.0e-11) sp.ro[j] = 0.0;
            }
        }
        std::array<double, 441> q{}, xi{}, xj{};
        q[0] = 0.0;
        for (int j = 1; j < 441; ++j) q[j] = sp.ro[j] / sp.rad[j];
        if (z > 0) {
            mintegr(sp.ro.data(), xi.data(), sp.rad.data(), 441);
            mintegr(q.data(), xj.data(), sp.rad.data(), 441);
            double tz = 2.0 * static_cast<double>(z);
            for (int j = 0; j < 441; ++j) {
                sp.rv[j] = -tz + 2.0 * (xi[j] + sp.rad[j] * (xj[440] - xj[j]));
            }
        } else {
            std::fill(sp.rv.begin(), sp.rv.end(), 0.0);
        }
        mintegr(sp.rv.data(), sp.snlo_rv.data(), sp.rad.data(), 441);
        mintegr(q.data(), sp.snlo_roq.data(), sp.rad.data(), 441);

        // Precompute outer-sphere scalar & moment tables for this species
        std::array<double, 441> y_ro{}, y2_ro{}, f_rv0{}, f_rv1{}, f_rv2{};
        for (int j = 0; j < 441; ++j) {
            double rj = sp.rad[j];
            y_ro[j] = rj * sp.ro[j];
            f_rv0[j] = sp.rv[j];
            f_rv1[j] = rj * sp.rv[j];
            f_rv2[j] = rj * rj * sp.rv[j];
            y2_ro[j] = y_ro[j];
        }
        sp.m0_ro = sp.snlo_roq;
        sp.m1_ro = xi;
        mintegr(y2_ro.data(), sp.m2_ro.data(), sp.rad.data(), 441);
        sp.m0_rv = sp.snlo_rv;
        mintegr(f_rv1.data(), sp.m1_rv.data(), sp.rad.data(), 441);
        mintegr(f_rv2.data(), sp.m2_rv.data(), sp.rad.data(), 441);
        sp.xi_rv_r = sp.m1_rv;
        sp.q_tot = xi[440];
        sp.p_tot = sp.xi_rv_r[440];

        sp.c_rv = sp.rv[440];
        int j_last = 1;
        for (int j = 1; j < 441; ++j) {
            if (std::abs(sp.ro[j]) > z1_tol_cfg || std::abs(sp.rv[j] - sp.c_rv) > std::max(1.0e-12, z1_tol_cfg)) {
                j_last = j;
            }
        }
        int k_z1 = std::min(439, j_last + 5);
        sp.r_z1_cut = sp.rad[k_z1];
        sp.r_rsc_free = 6.5;
        if (z > 0 && xi[440] >= static_cast<double>(z) * (1.0 - CHPERC)) {
            double zf = static_cast<double>(z);
            for (int j = 0; j < 441; ++j) {
                if ((zf - xi[j]) / zf <= CHPERC) {
                    sp.r_rsc_free = sp.rad[j];
                    break;
                }
            }
        }
        build_species_cubic_tables(sp);

        {
            std::lock_guard<std::mutex> lk(g_species_cache_mutex);
            bool found = false;
            for (const auto &entry : g_species_cache) {
                if (entry.first == key) { found = true; break; }
            }
            if (!found) g_species_cache.emplace_back(key, sp_ptr);
        }
        species.push_back(*sp_ptr);
        return static_cast<int>(species.size() - 1);
    };

    atom_sp[0] = get_or_add_species(cfg.atoms[0].z, abs_ihole, cfg.atoms[0].xion);
    for (int i = 1; i < n_atoms; ++i) {
        atom_sp[i] = get_or_add_species(cfg.atoms[i].z, 0, cfg.atoms[i].xion);
    }

    double exfac0 = 0.0;
    {
        int npa = 0;
        for (int i = 0; i < n_atoms; ++i) {
            if (cfg.atoms[i].z != 0) {
                exfac0 += species[atom_sp[i]].alphap;
                ++npa;
            }
        }
        if (npa > 0) exfac0 /= static_cast<double>(npa);
    }

    // Step 3: Coordinate centering matching input_xasymfn + seteqs (Fortran ULP parity) & 3D spatial grid
    std::vector<int> z_atoms(n_atoms);
    std::vector<double> zw_atoms(n_atoms, 0.0);
    std::vector<double> px_mol(n_atoms), py_mol(n_atoms), pz_mol(n_atoms);
    for (int i = 0; i < n_atoms; ++i) {
        z_atoms[i] = cfg.atoms[i].z;
        px_mol[i] = cfg.atoms[i].x;
        py_mol[i] = cfg.atoms[i].y;
        pz_mol[i] = cfg.atoms[i].zc;
    }
    const int is_angs_i = (cfg.coor == "angs") ? 1 : 0;
    const int noproto_i = cfg.noproto ? 1 : 0;
    const int abs_idx1 = std::clamp(cfg.absorber, 1, n_atoms);
    Vec3 pos_osph{0.0, 0.0, 0.0};
    phagen_f_scale_center_(&n_atoms, &is_angs_i, &noproto_i, &abs_idx1,
                           z_atoms.data(), zw_atoms.data(),
                           px_mol.data(), py_mol.data(), pz_mol.data(),
                           &pos_osph.x, &pos_osph.y, &pos_osph.z);
    std::vector<Vec3> pos_mol(n_atoms);
    for (int i = 0; i < n_atoms; ++i) {
        pos_mol[i] = {px_mol[i], py_mol[i], pz_mol[i]};
    }

    // Maximum possible neighbor influence cutoff (exact upper bound from species/input radii + Stage-1 NN distances)
    double max_rad439 = 0.0;
    for (const auto &sp : species) max_rad439 = std::max(max_rad439, sp.rad[439]);
    auto rad_upper_for_need = [](const SpeciesData &sp, double r_need_val) -> double {
        int im = 441;
        for (int j = 10; j < 441; ++j) {
            if (sp.rad[j] >= r_need_val) {
                im = std::min(441, j + 5);
                break;
            }
        }
        return sp.rad[im - 1];
    };
    double max_rmt_bound = 0.0;
    for (int i = 0; i < n_atoms; ++i) {
        const auto &sp = species[atom_sp[i]];
        double r_need_base = sp.r_rsc_free + 0.5;
        if (cfg.norman == "extrad") r_need_base = std::max(r_need_base, cfg.atoms[i].extra * 1.15);
        if (cfg.atoms[i].z == 1 && cfg.optrsh == "y") r_need_base = std::max(r_need_base, cfg.rsh * 1.15);
        max_rmt_bound = std::max(max_rmt_bound, rad_upper_for_need(sp, r_need_base));
    }
    double r_clamp = max_rad439 + max_rmt_bound;
    if (pot_rcut > 0.0) r_clamp = std::min(r_clamp, pot_rcut + max_rmt_bound);

    const auto t_grid0 = prof_now();
    SpatialGrid grid;
    grid.build(pos_mol, atom_sp, 6.0);
    const auto t_dedup0 = prof_now();

    // Step 4: Two-stage deduplication & exact GRPNEI nearest-neighbor lookup
    // Stage A builds radial potential environments (env_rep -> n_envs), keeping absorber as env 0.
    bool do_dedup = true;
    if (cfg.noproto && env_is_false("MSSPEC_PHAGEN_DEDUP")) do_dedup = false;

    std::vector<int> env_rep;
    std::vector<int> atom_to_env(n_atoms, -1);
    std::vector<std::vector<int>> env_members;

    if (!do_dedup) {
        env_rep.resize(n_atoms);
        env_members.resize(n_atoms);
        for (int i = 0; i < n_atoms; ++i) {
            env_rep[i] = i;
            atom_to_env[i] = i;
            env_members[i].push_back(i);
        }
    } else if (!cfg.noproto) {
        // Legacy seteqs behavior: identical Z + full sorted cluster distances within tol=1e-4
        atom_to_env[0] = 0;
        env_rep.push_back(0);
        env_members.push_back({0});

        std::vector<uint64_t> hash1(n_atoms, 0);
        std::vector<std::vector<std::pair<int, int64_t>>> sigs(n_atoms);
        #pragma omp parallel for schedule(dynamic, 4)
        for (int i = 1; i < n_atoms; ++i) {
            auto &sv = sigs[i];
            sv.reserve(n_atoms - 1);
            for (int j = 0; j < n_atoms; ++j) {
                if (j == i) continue;
                double dx = pos_mol[j].x - pos_mol[i].x;
                double dy = pos_mol[j].y - pos_mol[i].y;
                double dz = pos_mol[j].z - pos_mol[i].z;
                double d = std::sqrt(dx * dx + dy * dy + dz * dz);
                sv.emplace_back(cfg.atoms[j].z, quant_dist(d, 1e4));
            }
            std::sort(sv.begin(), sv.end());
            uint64_t h = splitmix64(static_cast<uint64_t>(cfg.atoms[i].z));
            for (const auto &pr : sv) {
                h = splitmix64(h ^ static_cast<uint64_t>(pr.first));
                h = splitmix64(h ^ static_cast<uint64_t>(pr.second));
            }
            hash1[i] = h;
        }
        std::unordered_map<uint64_t, std::vector<int>> buckets;
        buckets.reserve(n_atoms);
        for (int i = 1; i < n_atoms; ++i) {
            int matched = -1;
            auto &vec = buckets[hash1[i]];
            for (int rep_env : vec) {
                int rep_atom = env_rep[rep_env];
                if (cfg.atoms[i].z != cfg.atoms[rep_atom].z) continue;
                if (std::abs(cfg.atoms[i].extra - cfg.atoms[rep_atom].extra) > 1e-6) continue;
                if (sigs[i] == sigs[rep_atom]) {
                    matched = rep_env;
                    break;
                }
            }
            if (matched < 0) {
                matched = static_cast<int>(env_rep.size());
                env_rep.push_back(i);
                env_members.push_back({i});
                vec.push_back(matched);
            } else {
                env_members[matched].push_back(i);
            }
            atom_to_env[i] = matched;
        }
    } else {
        // noproto == true && dedup enabled: Stage A radial-potential environments within r_clamp.
        // Stage 1 (r_short=7.5) -> Stage 1.5 (r_mid=15.0) -> Stage 2 (r_clamp, Zone 1+3 shells + Zone 2 tail).
        // Also refine max_rmt_bound using observed Stage-1 NN distances (or sp.rad[440] for ultra-sparse atoms).
        double r_short = (pot_rcut > 0.0) ? std::min(7.5, pot_rcut) : 7.5;
        std::vector<uint64_t> short_hash(n_atoms, 0);
        std::vector<std::vector<ShellItem>> short_shells(n_atoms);
        const double ovlp_pos = std::max(0.0, cfg.ovlpfac);
        double stage1_max_rmt = max_rmt_bound;

        #pragma omp parallel reduction(max: stage1_max_rmt)
        {
            std::vector<std::pair<int, int64_t>> raw_nbrs;
            raw_nbrs.reserve(64);
            #pragma omp for schedule(dynamic, 16)
            for (int i = 1; i < n_atoms; ++i) {
                raw_nbrs.clear();
                double min_d2_nzes = 1.0e60;
                double min_d2_any = 1.0e60;
                grid.query_sphere_d2(pos_mol[i], r_short, [&](int j, int sp_j, double d2) {
                    if (j == i) return;
                    if (d2 < min_d2_any) min_d2_any = d2;
                    if (cfg.atoms[j].z != 0 && d2 < min_d2_nzes) min_d2_nzes = d2;
                    raw_nbrs.emplace_back(sp_j, quant_dist(std::sqrt(d2), 1e5));
                });
                const auto &sp_i = species[atom_sp[i]];
                if (cfg.atoms[i].z == 0) {
                    if (min_d2_any < 1.0e59) {
                        double r_nn = std::sqrt(min_d2_any) * (1.0 + 1.0e-12);
                        double r_need_i = std::max(sp_i.r_rsc_free + 0.5, r_nn * (1.0 + ovlp_pos) + 0.5);
                        stage1_max_rmt = std::max(stage1_max_rmt, rad_upper_for_need(sp_i, r_need_i));
                    } else {
                        stage1_max_rmt = std::max(stage1_max_rmt, sp_i.rad[440]);
                    }
                } else {
                    if (min_d2_nzes < 1.0e59) {
                        double r_nn = std::sqrt(min_d2_nzes) * (1.0 + 1.0e-12);
                        double r_need_i = std::max(sp_i.r_rsc_free + 0.5, r_nn * (1.0 + ovlp_pos) * 0.95 + 0.5);
                        stage1_max_rmt = std::max(stage1_max_rmt, rad_upper_for_need(sp_i, r_need_i));
                    } else {
                        stage1_max_rmt = std::max(stage1_max_rmt, sp_i.rad[440]);
                    }
                }
                std::sort(raw_nbrs.begin(), raw_nbrs.end());
                auto &sh = short_shells[i];
                sh.reserve(16);
                for (const auto &pr : raw_nbrs) {
                    if (!sh.empty() && sh.back().sp == pr.first && sh.back().qd == pr.second) {
                        sh.back().mult += 1;
                    } else {
                        sh.push_back({pr.first, pr.second, 1});
                    }
                }
                uint64_t h = splitmix64(static_cast<uint64_t>(atom_sp[i]));
                uint64_t qe = static_cast<uint64_t>(std::llround(cfg.atoms[i].extra * 1e6));
                h = splitmix64(h ^ qe);
                for (const auto &s : sh) {
                    h = splitmix64(h ^ static_cast<uint64_t>(s.sp));
                    h = splitmix64(h ^ static_cast<uint64_t>(s.qd));
                    h = splitmix64(h ^ static_cast<uint64_t>(s.mult));
                }
                short_hash[i] = h;
            }
        }
        max_rmt_bound = stage1_max_rmt + 1.0e-9;
        r_clamp = max_rad439 + max_rmt_bound;
        if (pot_rcut > 0.0) r_clamp = std::min(r_clamp, pot_rcut + max_rmt_bound);
        double r_mid = std::min(15.0, r_clamp);

        std::unordered_map<uint64_t, std::vector<int>> stage1_buckets;
        stage1_buckets.reserve(n_atoms);
        for (int i = 1; i < n_atoms; ++i) {
            stage1_buckets[short_hash[i]].push_back(i);
        }

        std::vector<int> singleton_flags(n_atoms, 0);
        std::vector<int> mid_atoms;
        for (const auto &kv : stage1_buckets) {
            if (kv.second.size() == 1) {
                singleton_flags[kv.second[0]] = 1;
            } else {
                for (int a : kv.second) mid_atoms.push_back(a);
            }
        }

        std::vector<int> multi_atoms;
        if (!mid_atoms.empty() && r_mid > r_short + 1e-6) {
            std::vector<uint64_t> mid_hash(n_atoms, 0);
            #pragma omp parallel
            {
                std::vector<std::pair<int, int64_t>> raw_nbrs;
                raw_nbrs.reserve(256);
                std::vector<ShellItem> msh;
                msh.reserve(64);
                #pragma omp for schedule(dynamic, 16)
                for (size_t idx = 0; idx < mid_atoms.size(); ++idx) {
                    int i = mid_atoms[idx];
                    raw_nbrs.clear();
                    grid.query_sphere_d2(pos_mol[i], r_mid, [&](int j, int sp_j, double d2) {
                        if (j == i) return;
                        raw_nbrs.emplace_back(sp_j, quant_dist(std::sqrt(d2), 1e5));
                    });
                    std::sort(raw_nbrs.begin(), raw_nbrs.end());
                    msh.clear();
                    for (const auto &pr : raw_nbrs) {
                        if (!msh.empty() && msh.back().sp == pr.first && msh.back().qd == pr.second) {
                            msh.back().mult += 1;
                        } else {
                            msh.push_back({pr.first, pr.second, 1});
                        }
                    }
                    uint64_t h = short_hash[i];
                    for (const auto &s : msh) {
                        h = splitmix64(h ^ static_cast<uint64_t>(s.sp));
                        h = splitmix64(h ^ static_cast<uint64_t>(s.qd));
                        h = splitmix64(h ^ static_cast<uint64_t>(s.mult));
                    }
                    mid_hash[i] = h;
                }
            }
            std::unordered_map<uint64_t, std::vector<int>> mid_buckets;
            mid_buckets.reserve(mid_atoms.size());
            for (int a : mid_atoms) mid_buckets[mid_hash[a]].push_back(a);
            for (const auto &kv : mid_buckets) {
                if (kv.second.size() == 1) {
                    singleton_flags[kv.second[0]] = 1;
                } else {
                    for (int a : kv.second) multi_atoms.push_back(a);
                }
            }
        } else {
            multi_atoms = std::move(mid_atoms);
        }

        // Lazy r_clamp full shell verification only for candidate colliding/ordered atoms
        std::vector<std::vector<ShellItem>> full_shells;
        std::vector<uint64_t> full_hash;
        std::vector<double> z2_tail_hash;
        if (!multi_atoms.empty()) {
            full_shells.resize(n_atoms);
            full_hash.assign(n_atoms, 0);
            z2_tail_hash.assign(n_atoms, 0.0);
            #pragma omp parallel
            {
                std::vector<std::pair<int, int64_t>> raw_nbrs;
                raw_nbrs.reserve(512);
                #pragma omp for schedule(dynamic, 4)
                for (size_t idx = 0; idx < multi_atoms.size(); ++idx) {
                    int i = multi_atoms[idx];
                    raw_nbrs.clear();
                    double z2_tail = 0.0;
                    grid.query_sphere_d2(pos_mol[i], r_clamp, [&](int j, int sp_j, double d2) {
                        if (j == i) return;
                        const auto &spb = species[sp_j];
                        double z2_lo = spb.r_z1_cut + max_rmt_bound;
                        double z2_hi = spb.rad[437] - max_rmt_bound;
                        if (z2_lo < z2_hi && d2 > z2_lo * z2_lo && d2 < z2_hi * z2_hi) {
                            if (spb.c_rv != 0.0) z2_tail += spb.c_rv / std::sqrt(d2);
                            return;
                        }
                        raw_nbrs.emplace_back(sp_j, quant_dist(std::sqrt(d2), 1e5));
                    });
                    std::sort(raw_nbrs.begin(), raw_nbrs.end());
                    auto &sh = full_shells[i];
                    for (const auto &pr : raw_nbrs) {
                        if (!sh.empty() && sh.back().sp == pr.first && sh.back().qd == pr.second) {
                            sh.back().mult += 1;
                        } else {
                            sh.push_back({pr.first, pr.second, 1});
                        }
                    }
                    z2_tail_hash[i] = z2_tail;
                    uint64_t h = splitmix64(static_cast<uint64_t>(atom_sp[i]));
                    uint64_t qe = static_cast<uint64_t>(std::llround(cfg.atoms[i].extra * 1e6));
                    h = splitmix64(h ^ qe);
                    h = splitmix64(h ^ static_cast<uint64_t>(quant_dist(z2_tail, 1e10)));
                    for (const auto &s : sh) {
                        h = splitmix64(h ^ static_cast<uint64_t>(s.sp));
                        h = splitmix64(h ^ static_cast<uint64_t>(s.qd));
                        h = splitmix64(h ^ static_cast<uint64_t>(s.mult));
                    }
                    full_hash[i] = h;
                }
            }
        }

        atom_to_env[0] = 0;
        env_rep.push_back(0);
        env_members.push_back({0});
        std::unordered_map<uint64_t, std::vector<int>> stage2_map;
        stage2_map.reserve(n_atoms);

        for (int i = 1; i < n_atoms; ++i) {
            if (singleton_flags[i]) {
                int eid = static_cast<int>(env_rep.size());
                atom_to_env[i] = eid;
                env_rep.push_back(i);
                env_members.push_back({i});
                continue;
            }
            int matched = -1;
            auto &vec = stage2_map[full_hash[i]];
            for (int rep_env : vec) {
                int rep_atom = env_rep[rep_env];
                if (atom_sp[i] != atom_sp[rep_atom]) continue;
                if (std::abs(cfg.atoms[i].extra - cfg.atoms[rep_atom].extra) > 1e-6) continue;
                if (std::abs(z2_tail_hash[i] - z2_tail_hash[rep_atom]) > 1e-10) continue;
                if (short_shells[i] == short_shells[rep_atom] &&
                    full_shells[i] == full_shells[rep_atom]) {
                    matched = rep_env;
                    break;
                }
            }
            if (matched < 0) {
                matched = static_cast<int>(env_rep.size());
                env_rep.push_back(i);
                env_members.push_back({i});
                vec.push_back(matched);
            } else {
                env_members[matched].push_back(i);
            }
            atom_to_env[i] = matched;
        }
    }

    const int n_envs = static_cast<int>(env_rep.size());

    // Shuffled atom rank for !cfg.noproto matching legacy seteqs + GRPNEI
    std::vector<int> shuf_rank(n_atoms, 0);
    if (!cfg.noproto) {
        int rk = 0;
        for (int e = 0; e < n_envs; ++e) shuf_rank[env_rep[e]] = rk++;
        for (int e = 0; e < n_envs; ++e) {
            for (size_t k = 1; k < env_members[e].size(); ++k) {
                shuf_rank[env_members[e][k]] = rk++;
            }
        }
    } else {
        for (int i = 0; i < n_atoms; ++i) shuf_rank[i] = i;
    }

    // Exact Fortran GRPNEI nearest-neighbor search (strict `<` in rank order, optional GROUPN merge)
    struct CandNbr {
        int rank;
        int j;
        double d;
    };
    struct FindDnnScratch {
        std::vector<CandNbr> cands;
        std::vector<double> cx, cy, cz, cd;
        std::vector<std::pair<int, double>> grp_shells;
        std::vector<int> grp_rep;
    };
    auto find_d_nn = [&](int aidx, bool non_es_only, double &d_min, int &mn_atom,
                         FindDnnScratch &scr) {
        d_min = 1e30;
        mn_atom = -1;
        auto &cands = scr.cands;
        cands.clear();
        for (double sr : {7.0, 16.0, 40.0}) {
            cands.clear();
            grid.query_sphere_d2(pos_mol[aidx], sr, [&](int j, int /*sp_j*/, double d2) {
                if (j == aidx) return;
                if (non_es_only && cfg.atoms[j].z == 0) return;
                cands.push_back({shuf_rank[j], j, d2});
            });
            if (!cands.empty()) break;
        }
        if (cands.empty()) {
            for (int j = 0; j < n_atoms; ++j) {
                if (j == aidx) continue;
                if (non_es_only && cfg.atoms[j].z == 0) continue;
                cands.push_back({shuf_rank[j], j, 0.0});
            }
        }
        if (cands.empty()) return;

        std::sort(cands.begin(), cands.end(), [](const CandNbr &a, const CandNbr &b) {
            return a.rank < b.rank;
        });

        const int nc = static_cast<int>(cands.size());
        scr.cx.resize(nc); scr.cy.resize(nc); scr.cz.resize(nc); scr.cd.resize(nc);
        for (int k = 0; k < nc; ++k) {
            int j = cands[k].j;
            scr.cx[k] = px_mol[j];
            scr.cy[k] = py_mol[j];
            scr.cz[k] = pz_mol[j];
        }
        phagen_f_cand_dists_(&px_mol[aidx], &py_mol[aidx], &pz_mol[aidx], &nc,
                              scr.cx.data(), scr.cy.data(), scr.cz.data(), scr.cd.data());
        for (int k = 0; k < nc; ++k) cands[k].d = scr.cd[k];

        // Merge into (GROUPN, 1e-5) shells preserving first-encounter distance, matching GRPNEI:2794
        if (!cfg.noproto) {
            scr.grp_shells.clear();
            scr.grp_rep.clear();
            for (const auto &c : cands) {
                int g = atom_to_env[c.j];
                bool is_new = true;
                for (size_t s = 0; s < scr.grp_shells.size(); ++s) {
                    if (scr.grp_shells[s].first == g && std::abs(scr.grp_shells[s].second - c.d) < 1.0e-5) {
                        is_new = false;
                        break;
                    }
                }
                if (is_new) {
                    scr.grp_shells.emplace_back(g, c.d);
                    scr.grp_rep.push_back(c.j);
                }
            }
            for (size_t s = 0; s < scr.grp_shells.size(); ++s) {
                if (scr.grp_shells[s].second < d_min) {
                    d_min = scr.grp_shells[s].second;
                    mn_atom = scr.grp_rep[s];
                }
            }
        } else {
            for (const auto &c : cands) {
                if (c.d < d_min) {
                    d_min = c.d;
                    mn_atom = c.j;
                }
            }
        }
    };

    std::vector<int> env_sp(n_envs);
    std::vector<int> env_z(n_envs);
    std::vector<int> env_imax(n_envs);
    std::vector<double> env_dnn(n_envs);
    std::vector<int> env_mn_atom(n_envs);
    std::vector<double> env_any_dist(n_envs);
    std::vector<int> env_any_atom(n_envs);

    #pragma omp parallel
    {
        FindDnnScratch scr;
        scr.cands.reserve(64);
        #pragma omp for schedule(dynamic, 16)
        for (int e = 0; e < n_envs; ++e) {
            int a = env_rep[e];
            env_sp[e] = atom_sp[a];
            env_z[e] = cfg.atoms[a].z;
            double dnn_nzes = 1e30, dnn_any = 1e30;
            int mn_nzes = -1, mn_any = -1;
            find_d_nn(a, true, dnn_nzes, mn_nzes, scr);
            find_d_nn(a, false, dnn_any, mn_any, scr);
            if (mn_nzes < 0) { dnn_nzes = dnn_any; mn_nzes = mn_any; }
            env_dnn[e] = dnn_nzes;
            env_mn_atom[e] = mn_nzes;
            env_any_dist[e] = dnn_any;
            env_any_atom[e] = mn_any;

            const auto &sp_e = species[env_sp[e]];
            double r_need = std::max(sp_e.r_rsc_free + 0.5,
                                     dnn_nzes * (1.0 + std::max(0.0, cfg.ovlpfac)) * 0.95 + 0.5);
            if (cfg.atoms[a].z == 0) r_need = std::max(r_need, dnn_any * (1.0 + std::max(0.0, cfg.ovlpfac)) + 0.5);
            if (cfg.norman == "extrad") {
                for (int m : env_members[e]) r_need = std::max(r_need, cfg.atoms[m].extra * 1.15);
            }
            if (cfg.atoms[a].z == 1 && cfg.optrsh == "y") r_need = std::max(r_need, cfg.rsh * 1.15);
            const auto &rad = species[env_sp[e]].rad;
            int im = 441;
            for (int j = 10; j < 441; ++j) {
                if (rad[j] >= r_need) {
                    im = std::min(441, j + 5);
                    break;
                }
            }
            env_imax[e] = im;
        }
    }

    // Step 5: Stage A — 3-Zone CSR & MOLPOT over n_envs unique potential environments
    const auto t_csr0 = prof_now();
    const int n_species = static_cast<int>(species.size());
    const size_t gpu_vram_limit_bytes = parse_gpu_vram_limit_bytes();
    const bool gpu_avail = (phagen_gpu_is_built() == 1) &&
                           (phagen_gpu_device_available(nullptr, nullptr) == 1);
    int backend_req_mode = raw_backend_req;
    if (backend_req_mode == 0) {
        if (!gpu_avail) {
            backend_req_mode = 1;
        } else if (precision_mode == PHAGEN_PRECISION_SINGLE) {
            backend_req_mode = 2;
        } else if (phagen_gpu_has_fast_fp64() == 1) {
            backend_req_mode = (n_envs < 32 && static_cast<size_t>(kxe) * n_envs < 64) ? 1 : 2;
        } else {
            const size_t est_tasks = static_cast<size_t>(kxe) * static_cast<size_t>(n_envs);
            const int omp_thr = omp_get_max_threads();
            if (n_envs < 128 && est_tasks < 512) {
                backend_req_mode = (omp_thr >= 2)
                    ? 1
                    : ((precision_mode == PHAGEN_PRECISION_MIXED && (n_envs >= 24 || est_tasks >= 64))
                        ? 2
                        : ((n_envs >= 64 || est_tasks >= 128) ? 3 : 1));
            } else {
                backend_req_mode = (omp_thr >= 2)
                    ? 3
                    : ((precision_mode == PHAGEN_PRECISION_MIXED) ? 2 : 3);
            }
        }
    }
    const bool allow_gpu = (backend_req_mode != 1) && gpu_avail;

    const int nat_tot = static_cast<int>(pos_mol.size());
    const bool csr_prune = phagen_csr_prune_enabled() != 0;
    const bool skip_sort = csr_prune && (n_envs >= 256) && (n_envs * 2 >= nat_tot);
    const bool try_gpu_csr = allow_gpu && (backend_req_mode == 2) && csr_prune && skip_sort &&
                             (phagen_gpu_csr_enabled() != 0) && (n_envs > 0) && (nat_tot > 0);

    double max_z1_cut = 0.0;
    double min_rad437 = (n_species > 0) ? species[0].rad[437] : 0.0;
    std::vector<double> sp_crv(n_species, 0.0);
    std::vector<double> sp_r_z1_cut(n_species, 0.0), sp_rad437(n_species, 0.0), sp_rad439(n_species, 0.0);
    for (int s = 0; s < n_species; ++s) {
        sp_crv[s] = species[s].c_rv;
        sp_r_z1_cut[s] = species[s].r_z1_cut;
        sp_rad437[s] = species[s].rad[437];
        sp_rad439[s] = species[s].rad[439];
        if (species[s].r_z1_cut > max_z1_cut) max_z1_cut = species[s].r_z1_cut;
        if (species[s].rad[437] < min_rad437) min_rad437 = species[s].rad[437];
    }
    if (csr_prune) {
        grid.tag_cell_crv(sp_crv);
    }

    std::vector<double> zpalph_env(static_cast<size_t>(n_envs) * 441, 0.0);
    std::vector<double> rototl_env(static_cast<size_t>(n_envs) * 441, 0.0);
    std::vector<double> rsc_env(n_envs, 0.0);
    std::vector<double> vcoul_env(static_cast<size_t>(n_envs) * 441, 0.0);
    std::vector<double> beta_env(static_cast<size_t>(n_envs) * 441, 0.0);
    std::vector<double> gamma_env(static_cast<size_t>(n_envs) * 441, 0.0);

    std::vector<double> sp_rad_flat, sp_rv, sp_ro, sp_snlo_rv, sp_snlo_roq;
    if (allow_gpu) {
        phagen_gpu_session_begin(gpu_vram_limit_bytes);
        sp_rad_flat.resize(static_cast<size_t>(n_species) * 441);
        sp_rv.resize(static_cast<size_t>(n_species) * 441);
        sp_ro.resize(static_cast<size_t>(n_species) * 441);
        sp_snlo_rv.resize(static_cast<size_t>(n_species) * 441);
        sp_snlo_roq.resize(static_cast<size_t>(n_species) * 441);
        for (int s = 0; s < n_species; ++s) {
            std::memcpy(sp_rad_flat.data() + static_cast<size_t>(s) * 441, species[s].rad.data(), 441 * sizeof(double));
            std::memcpy(sp_rv.data() + static_cast<size_t>(s) * 441, species[s].rv.data(), 441 * sizeof(double));
            std::memcpy(sp_ro.data() + static_cast<size_t>(s) * 441, species[s].ro.data(), 441 * sizeof(double));
            std::memcpy(sp_snlo_rv.data() + static_cast<size_t>(s) * 441, species[s].snlo_rv.data(), 441 * sizeof(double));
            std::memcpy(sp_snlo_roq.data() + static_cast<size_t>(s) * 441, species[s].snlo_roq.data(), 441 * sizeof(double));
        }
    }

    auto t_molpot0 = prof_now();
    double gpu_csr_extra_ms = 0.0;
    bool gpu_csr_used = false;
    bool molpot_gpu_ok = false;
    int molpot_gpu_envs_cnt = 0;
    int molpot_cpu_envs_cnt = 0;

    if (try_gpu_csr) {
        std::vector<PhagenGridCell> h_cells(grid.cells.size());
        for (size_t i = 0; i < grid.cells.size(); ++i) {
            const auto &c = grid.cells[i];
            h_cells[i] = {
                c.start, c.end, c.has_nonzero_crv ? 1 : 0, 0,
                c.minx, c.maxx, c.miny, c.maxy, c.minz, c.maxz,
                c.q_sum, c.q_abs, c.cx, c.cy, c.cz, c.rho,
                c.px, c.py, c.pz, c.mxx, c.mxy, c.mxz, c.myy, c.myz, c.mzz, c.tr_m
            };
        }
        std::vector<PhagenGridMacroCell> h_macros(grid.macro_cells.size());
        std::vector<int> h_macro_children;
        for (size_t i = 0; i < grid.macro_cells.size(); ++i) {
            const auto &mc = grid.macro_cells[i];
            int coff = static_cast<int>(h_macro_children.size());
            int ccnt = static_cast<int>(mc.child_cells.size());
            h_macro_children.insert(h_macro_children.end(), mc.child_cells.begin(), mc.child_cells.end());
            h_macros[i] = {
                coff, ccnt, mc.has_nonzero_crv ? 1 : 0, 0,
                mc.minx, mc.maxx, mc.miny, mc.maxy, mc.minz, mc.maxz,
                mc.q_sum, mc.q_abs, mc.cx, mc.cy, mc.cz, mc.rho,
                mc.px, mc.py, mc.pz, mc.mxx, mc.mxy, mc.mxz, mc.myy, mc.myz, mc.mzz, mc.tr_m
            };
        }
        std::vector<double> env_px(n_envs), env_py(n_envs), env_pz(n_envs), env_rlim(n_envs), env_rmax_a(n_envs);
        for (int e = 0; e < n_envs; ++e) {
            int a = env_rep[e];
            env_px[e] = pos_mol[a].x;
            env_py[e] = pos_mol[a].y;
            env_pz[e] = pos_mol[a].z;
            double r_max_a = species[env_sp[e]].rad[env_imax[e] - 1];
            double r_lim = max_rad439 + r_max_a;
            if (pot_rcut > 0.0) r_lim = std::min(r_lim, pot_rcut);
            env_rlim[e] = r_lim;
            env_rmax_a[e] = r_max_a;
        }
        t_molpot0 = prof_now();
        int rc = phagen_gpu_molpot_grid(
            n_species, sp_rad_flat.data(), sp_rv.data(), sp_ro.data(), sp_snlo_rv.data(), sp_snlo_roq.data(),
            sp_r_z1_cut.data(), sp_rad437.data(), sp_rad439.data(), sp_crv.data(),
            nat_tot, grid.gx.data(), grid.gy.data(), grid.gz.data(), grid.gsp.data(), grid.gorig.data(), grid.gcrv.data(),
            static_cast<int>(h_cells.size()), h_cells.data(),
            static_cast<int>(h_macros.size()), h_macros.data(),
            static_cast<int>(h_macro_children.size()), h_macro_children.data(),
            grid.cl_minx, grid.cl_maxx, grid.cl_miny, grid.cl_maxy, grid.cl_minz, grid.cl_maxz,
            n_envs, env_rep.data(), env_sp.data(), env_imax.data(),
            env_px.data(), env_py.data(), env_pz.data(), env_rlim.data(), env_rmax_a.data(),
            zpalph_env.data(), rototl_env.data(),
            gpu_vram_limit_bytes, precision_mode,
            do_profile ? &gpu_csr_extra_ms : nullptr);
        if (rc == 0) {
            gpu_csr_used = true;
            molpot_gpu_ok = true;
            molpot_gpu_envs_cnt = n_envs;
        }
    }

    std::vector<double> env_tail_slope;
    std::vector<int> env_nbr_off;
    std::vector<int> env_z1_end;
    int nnbr_total = 0;
    std::unique_ptr<int[]> nbr_sp;
    std::unique_ptr<double[]> nbr_dist;
    std::unique_ptr<int[]> nbr_mult;

    if (!gpu_csr_used) {
        env_tail_slope.assign(n_envs, 0.0);
        env_nbr_off.assign(n_envs + 1, 0);
        env_z1_end.assign(n_envs, 0);

        struct PerEnvCSR {
            double tail_slope = 0.0;
            std::vector<int> z1_sp, z1_mult;
            std::vector<double> z1_dist;
            std::vector<int> z3_sp, z3_mult;
            std::vector<double> z3_dist;
        };
        std::vector<PerEnvCSR> tmp_csr(n_envs);

    #pragma omp parallel
    {
        struct RawNbr {
            int sp;
            int64_t qd;
            double d;
            bool operator<(const RawNbr &o) const {
                if (sp != o.sp) return sp < o.sp;
                return qd < o.qd;
            }
        };
        std::vector<RawNbr> raw;
        if (!skip_sort) raw.reserve(1024);
        #pragma omp for schedule(dynamic, 4)
        for (int e = 0; e < n_envs; ++e) {
            int a = env_rep[e];
            double r_max_a = species[env_sp[e]].rad[env_imax[e] - 1];
            double r_lim = max_rad439 + r_max_a;
            if (pot_rcut > 0.0) r_lim = std::min(r_lim, pot_rcut);

            auto &out = tmp_csr[e];
            if (!csr_prune) {
                raw.clear();
                grid.query_sphere_d2(pos_mol[a], r_lim, [&](int j, int sp_b, double d2) {
                    if (j == a) return;
                    const auto &spb = species[sp_b];
                    double z1_lim = spb.r_z1_cut + r_max_a;
                    double z2_hi = spb.rad[437] - r_max_a;
                    if (d2 > z1_lim * z1_lim && d2 < z2_hi * z2_hi) {
                        if (spb.c_rv != 0.0) out.tail_slope += spb.c_rv / std::sqrt(d2);
                        return;
                    }
                    double d = std::sqrt(d2);
                    raw.push_back({sp_b, quant_dist(d, 1e5), d});
                });
                std::sort(raw.begin(), raw.end());
            } else {
                const double max_z1_lim = max_z1_cut + r_max_a;
                const double min_z2_hi = min_rad437 - r_max_a;
                const double d2_max_cl = SpatialGrid::aabb_max_dist_sq(
                    pos_mol[a].x, pos_mol[a].y, pos_mol[a].z,
                    grid.cl_minx, grid.cl_maxx, grid.cl_miny, grid.cl_maxy, grid.cl_minz, grid.cl_maxz);
                const double min_z2_pad = std::max(0.0, min_z2_hi - 1.0e-9);
                const bool zone3_empty = (min_z2_hi > 0.0) && (d2_max_cl < min_z2_pad * min_z2_pad);

                if (skip_sort) {
                    out.z1_sp.reserve(512);
                    out.z1_dist.reserve(512);
                    out.z1_mult.reserve(512);
                    if (!zone3_empty) {
                        out.z3_sp.reserve(512);
                        out.z3_dist.reserve(512);
                        out.z3_mult.reserve(512);
                    }
                    if (zone3_empty) {
                        const double r_q = std::min(r_lim, max_z1_lim);
                        grid.query_sphere_d2(pos_mol[a], r_q, [&](int j, int sp_b, double d2) {
                            if (j == a) return;
                            const auto &spb = species[sp_b];
                            double z1_lim = spb.r_z1_cut + r_max_a;
                            if (d2 <= z1_lim * z1_lim) {
                                out.z1_sp.push_back(sp_b);
                                out.z1_dist.push_back(std::sqrt(d2));
                                out.z1_mult.push_back(1);
                            }
                        });
                        if (r_lim > max_z1_lim) {
                            grid.accum_zone2_multipole(pos_mol[a], r_lim, max_z1_lim, out.tail_slope);
                        }
                        if (n_species > 1) {
                            // Also cover any species with z1_lim < max_z1_lim inside (z1_lim, max_z1_lim]
                            grid.query_sphere_d2(pos_mol[a], std::min(r_lim, max_z1_lim), [&](int j, int sp_b, double d2) {
                                if (j == a) return;
                                const auto &spb = species[sp_b];
                                double z1_lim = spb.r_z1_cut + r_max_a;
                                if (d2 > z1_lim * z1_lim && spb.c_rv != 0.0) {
                                    out.tail_slope += spb.c_rv / std::sqrt(d2);
                                }
                            });
                        }
                    } else {
                        grid.query_csr_zones(pos_mol[a], r_lim, max_z1_lim, min_z2_hi, out.tail_slope,
                                             [&](int j, int sp_b, double d2) {
                            if (j == a) return;
                            const auto &spb = species[sp_b];
                            double z1_lim = spb.r_z1_cut + r_max_a;
                            double z2_hi = spb.rad[437] - r_max_a;
                            if (d2 <= z1_lim * z1_lim) {
                                out.z1_sp.push_back(sp_b);
                                out.z1_dist.push_back(std::sqrt(d2));
                                out.z1_mult.push_back(1);
                            } else if (d2 < z2_hi * z2_hi) {
                                if (spb.c_rv != 0.0) out.tail_slope += spb.c_rv / std::sqrt(d2);
                            } else {
                                double z3_hi = spb.rad[439] + r_max_a;
                                if (d2 <= z3_hi * z3_hi) {
                                    out.z3_sp.push_back(sp_b);
                                    out.z3_dist.push_back(std::sqrt(d2));
                                    out.z3_mult.push_back(1);
                                }
                            }
                        });
                    }
                    continue;
                }

                raw.clear();
                if (zone3_empty) {
                    const double r_q = std::min(r_lim, max_z1_lim);
                    grid.query_sphere_d2(pos_mol[a], r_q, [&](int j, int sp_b, double d2) {
                        if (j == a) return;
                        const auto &spb = species[sp_b];
                        double z1_lim = spb.r_z1_cut + r_max_a;
                        if (d2 <= z1_lim * z1_lim) {
                            double d = std::sqrt(d2);
                            raw.push_back({sp_b, quant_dist(d, 1e5), d});
                        } else if (spb.c_rv != 0.0) {
                            out.tail_slope += spb.c_rv / std::sqrt(d2);
                        }
                    });
                    if (r_lim > max_z1_lim) {
                        grid.accum_zone2_multipole(pos_mol[a], r_lim, max_z1_lim, out.tail_slope);
                    }
                } else {
                    grid.query_csr_zones(pos_mol[a], r_lim, max_z1_lim, min_z2_hi, out.tail_slope,
                                         [&](int j, int sp_b, double d2) {
                        if (j == a) return;
                        const auto &spb = species[sp_b];
                        double z1_lim = spb.r_z1_cut + r_max_a;
                        double z2_hi = spb.rad[437] - r_max_a;
                        if (d2 > z1_lim * z1_lim && d2 < z2_hi * z2_hi) {
                            if (spb.c_rv != 0.0) out.tail_slope += spb.c_rv / std::sqrt(d2);
                            return;
                        }
                        double d = std::sqrt(d2);
                        raw.push_back({sp_b, quant_dist(d, 1e5), d});
                    });
                }
                std::sort(raw.begin(), raw.end());
            }

            size_t i = 0;
            while (i < raw.size()) {
                int sp_b = raw[i].sp;
                int64_t qd = raw[i].qd;
                double d = raw[i].d;
                int mult = 0;
                while (i < raw.size() && raw[i].sp == sp_b && raw[i].qd == qd) {
                    ++mult;
                    ++i;
                }
                const auto &spb = species[sp_b];
                double z1_lim = spb.r_z1_cut + r_max_a;
                double z3_hi = spb.rad[439] + r_max_a;

                if (d <= z1_lim) {
                    out.z1_sp.push_back(sp_b);
                    out.z1_dist.push_back(d);
                    out.z1_mult.push_back(mult);
                } else if (d <= z3_hi) {
                    out.z3_sp.push_back(sp_b);
                    out.z3_dist.push_back(d);
                    out.z3_mult.push_back(mult);
                }
            }
        }
    }

        for (int e = 0; e < n_envs; ++e) {
            env_tail_slope[e] = tmp_csr[e].tail_slope;
            env_nbr_off[e] = nnbr_total;
            nnbr_total += static_cast<int>(tmp_csr[e].z1_sp.size());
            env_z1_end[e] = nnbr_total;
            nnbr_total += static_cast<int>(tmp_csr[e].z3_sp.size());
        }
        env_nbr_off[n_envs] = nnbr_total;

        if (nnbr_total > 0) {
            nbr_sp.reset(new int[nnbr_total]);
            nbr_dist.reset(new double[nnbr_total]);
            nbr_mult.reset(new int[nnbr_total]);
        }
        #pragma omp parallel for schedule(static) if (n_envs >= 256)
        for (int e = 0; e < n_envs; ++e) {
            int off = env_nbr_off[e];
            int n1 = static_cast<int>(tmp_csr[e].z1_sp.size());
            int n3 = static_cast<int>(tmp_csr[e].z3_sp.size());
            if (n1 > 0) {
                std::memcpy(nbr_sp.get() + off, tmp_csr[e].z1_sp.data(), n1 * sizeof(int));
                std::memcpy(nbr_dist.get() + off, tmp_csr[e].z1_dist.data(), n1 * sizeof(double));
                std::memcpy(nbr_mult.get() + off, tmp_csr[e].z1_mult.data(), n1 * sizeof(int));
            }
            if (n3 > 0) {
                std::memcpy(nbr_sp.get() + off + n1, tmp_csr[e].z3_sp.data(), n3 * sizeof(int));
                std::memcpy(nbr_dist.get() + off + n1, tmp_csr[e].z3_dist.data(), n3 * sizeof(double));
                std::memcpy(nbr_mult.get() + off + n1, tmp_csr[e].z3_mult.data(), n3 * sizeof(int));
            }
            tmp_csr[e] = PerEnvCSR();
        }
        { std::vector<PerEnvCSR>().swap(tmp_csr); }
        t_molpot0 = prof_now();
    }

    const bool use_molpot_cheb_global = phagen_molpot_cheb_enabled() != 0;
    const bool use_molpot_z3_global = phagen_molpot_z3_enabled() != 0;

    auto eval_molpot_env_cpu = [&](int e) {
        const SpeciesData &spa = species[env_sp[e]];
        const int imax = env_imax[e];
        double *zp = zpalph_env.data() + static_cast<size_t>(e) * 441;
        double *rt = rototl_env.data() + static_cast<size_t>(e) * 441;
        const int off = env_nbr_off[e];
        const int z1e = env_z1_end[e];
        const int end = env_nbr_off[e + 1];
        const bool cheb_active = use_molpot_cheb_global && (imax >= 64);
        const double r_max_a = (imax > 0) ? spa.rad[imax - 1] : 0.0;
        static thread_local std::vector<int> far_ks;
        far_ks.clear();

        auto eval_z1_direct_f32 = [&](int k, float *azp, float *art, double *dslope) {
            const SpeciesData &spb = species[nbr_sp[k]];
            const double d = nbr_dist[k];
            const float df = static_cast<float>(d);
            const float pref_f = static_cast<float>(static_cast<double>(nbr_mult[k]) / (2.0 * d));
            const float *brad_f = spb.rad_f.data();

            int j_start = 1;
            if (d > spb.r_z1_cut && d + spa.rad[imax - 1] <= spb.rad[439]) {
                double r_tail = d - spb.r_z1_cut;
                j_start = static_cast<int>(
                    std::upper_bound(spa.rad.begin() + 1, spa.rad.begin() + imax, r_tail) - spa.rad.begin());
                if (j_start > 1 && spb.c_rv != 0.0) {
                    double s = spb.c_rv * static_cast<double>(nbr_mult[k]) / d;
                    dslope[1] += s;
                    dslope[j_start] -= s;
                }
            }
            if (j_start >= imax) return;

            int j = j_start;
            float x_init_p = df + spa.rad_f[j];
            float x_init_m = std::abs(df - spa.rad_f[j]);
            int idx_p = (x_init_p >= brad_f[1] && x_init_p < brad_f[439]) ? minterp_find_idx_f32(x_init_p, brad_f) : 1;
            int idx_m = (x_init_m >= brad_f[1] && x_init_m < brad_f[439]) ? minterp_find_idx_f32(x_init_m, brad_f) : 1;
#if defined(__AVX2__) && defined(__FMA__)
            const __m256 vdf = _mm256_set1_ps(df);
            const __m256 vpref = _mm256_set1_ps(pref_f);
            const __m256 vabs_f = _mm256_set1_ps(-0.0f);
            for (; j + 8 <= imax; j += 8) {
                __m256 vrj = _mm256_loadu_ps(spa.rad_f.data() + j);
                float xp0 = df + spa.rad_f[j], xp7 = df + spa.rad_f[j + 7];
                float xm0 = std::abs(df - spa.rad_f[j]), xm7 = std::abs(df - spa.rad_f[j + 7]);
                float xm_lo = std::min(xm0, xm7), xm_hi = std::max(xm0, xm7);
                if (xp0 > brad_f[idx_p] && xp7 < brad_f[idx_p + 1] &&
                    xm_lo > brad_f[idx_m] && xm_hi < brad_f[idx_m + 1] &&
                    ((df >= spa.rad_f[j + 7]) || (df <= spa.rad_f[j]))) {
                    if (idx_p == idx_m) {
                        __m256 vdx = _mm256_mul_ps(_mm256_set1_ps(2.0f), _mm256_min_ps(vdf, vrj));
                        __m256 vxr = _mm256_set1_ps(spb.cubic_xref_f[idx_m]);
                        __m256 vtm = (df >= spa.rad_f[j + 7])
                            ? _mm256_sub_ps(_mm256_sub_ps(vdf, vxr), vrj)
                            : _mm256_sub_ps(_mm256_sub_ps(vrj, vxr), vdf);
                        __m256 vtp = _mm256_add_ps(vtm, vdx);
                        __m256 vs = _mm256_add_ps(vtp, vtm);
                        __m256 vq = _mm256_fmadd_ps(vtp, vtp, _mm256_fmadd_ps(vtp, vtm, _mm256_mul_ps(vtm, vtm)));
                        __m256 drv = _mm256_fmadd_ps(
                            vdx,
                            _mm256_fmadd_ps(vq, _mm256_set1_ps(spb.rv_a3_f[idx_m]),
                                _mm256_fmadd_ps(vs, _mm256_set1_ps(spb.rv_a2_f[idx_m]), _mm256_set1_ps(spb.rv_a1_f[idx_m]))),
                            _mm256_mul_ps(_mm256_set1_ps(spb.c_rv_f), vdx));
                        __m256 dro = _mm256_mul_ps(
                            vdx,
                            _mm256_fmadd_ps(vq, _mm256_set1_ps(spb.roq_a3_f[idx_m]),
                                _mm256_fmadd_ps(vs, _mm256_set1_ps(spb.roq_a2_f[idx_m]), _mm256_set1_ps(spb.roq_a1_f[idx_m]))));
                        _mm256_storeu_ps(azp + j, _mm256_fmadd_ps(vpref, drv, _mm256_loadu_ps(azp + j)));
                        _mm256_storeu_ps(art + j, _mm256_fmadd_ps(vpref, dro, _mm256_loadu_ps(art + j)));
                    } else {
                        __m256 vxp = _mm256_add_ps(vdf, vrj);
                        __m256 vxm = _mm256_andnot_ps(vabs_f, _mm256_sub_ps(vdf, vrj));
                        __m256 vtp = _mm256_sub_ps(vxp, _mm256_set1_ps(spb.cubic_xref_f[idx_p]));
                        __m256 vtm = _mm256_sub_ps(vxm, _mm256_set1_ps(spb.cubic_xref_f[idx_m]));
                        __m256 vcrv = _mm256_set1_ps(spb.c_rv_f);
                        __m256 rvp = _mm256_fmadd_ps(vcrv, vxp,
                            _mm256_fmadd_ps(vtp, _mm256_fmadd_ps(vtp, _mm256_fmadd_ps(vtp,
                                _mm256_set1_ps(spb.rv_a3_f[idx_p]), _mm256_set1_ps(spb.rv_a2_f[idx_p])),
                                _mm256_set1_ps(spb.rv_a1_f[idx_p])), _mm256_set1_ps(spb.rv_a0_f[idx_p])));
                        __m256 rvm = _mm256_fmadd_ps(vcrv, vxm,
                            _mm256_fmadd_ps(vtm, _mm256_fmadd_ps(vtm, _mm256_fmadd_ps(vtm,
                                _mm256_set1_ps(spb.rv_a3_f[idx_m]), _mm256_set1_ps(spb.rv_a2_f[idx_m])),
                                _mm256_set1_ps(spb.rv_a1_f[idx_m])), _mm256_set1_ps(spb.rv_a0_f[idx_m])));
                        __m256 rop = _mm256_fmadd_ps(vtp, _mm256_fmadd_ps(vtp, _mm256_fmadd_ps(vtp,
                            _mm256_set1_ps(spb.roq_a3_f[idx_p]), _mm256_set1_ps(spb.roq_a2_f[idx_p])),
                            _mm256_set1_ps(spb.roq_a1_f[idx_p])), _mm256_set1_ps(spb.roq_a0_f[idx_p]));
                        __m256 rom = _mm256_fmadd_ps(vtm, _mm256_fmadd_ps(vtm, _mm256_fmadd_ps(vtm,
                            _mm256_set1_ps(spb.roq_a3_f[idx_m]), _mm256_set1_ps(spb.roq_a2_f[idx_m])),
                            _mm256_set1_ps(spb.roq_a1_f[idx_m])), _mm256_set1_ps(spb.roq_a0_f[idx_m]));
                        _mm256_storeu_ps(azp + j, _mm256_fmadd_ps(vpref, _mm256_sub_ps(rvp, rvm), _mm256_loadu_ps(azp + j)));
                        _mm256_storeu_ps(art + j, _mm256_fmadd_ps(vpref, _mm256_sub_ps(rop, rom), _mm256_loadu_ps(art + j)));
                    }
                    continue;
                }
                for (int jj = j; jj < j + 8; ++jj) {
                    float drv = 0.0f, dro = 0.0f;
                    minterp_diff_scalar_f32(df, spa.rad_f[jj], spb, true, idx_p, idx_m, drv, dro);
                    azp[jj] += pref_f * drv;
                    art[jj] += pref_f * dro;
                }
            }
#endif
            for (; j < imax; ++j) {
                float drv = 0.0f, dro = 0.0f;
                minterp_diff_scalar_f32(df, spa.rad_f[j], spb, true, idx_p, idx_m, drv, dro);
                azp[j] += pref_f * drv;
                art[j] += pref_f * dro;
            }
        };

        if (precision_mode == PHAGEN_PRECISION_SINGLE) {
            float acc_zp_f[448]{};
            float acc_rt_f[448]{};
            double diff_slope[442]{};
            double diff_const[442]{};
            for (int k = off; k < z1e; ++k) {
                const SpeciesData &spb = species[nbr_sp[k]];
                const double d = nbr_dist[k];
                if (cheb_active && d >= 1.4 * r_max_a && d + r_max_a <= spb.rad[439] &&
                    (use_molpot_z3_global || d <= spb.r_z1_cut)) {
                    far_ks.push_back(k);
                    continue;
                }
                eval_z1_direct_f32(k, acc_zp_f, acc_rt_f, diff_slope);
            }
            if (far_ks.size() >= 4) {
                const auto &tbl = get_molpot_cheb_tables();
                const float rmax_f = static_cast<float>(r_max_a);
                float r_nodes[MOLPOT_CHEB_M];
                for (int m = 0; m < MOLPOT_CHEB_M; ++m) r_nodes[m] = rmax_f * tbl.rhat_f[m];
                float S_rv[MOLPOT_CHEB_M]{}, S_ro[MOLPOT_CHEB_M]{};
                for (int k : far_ks) {
                    const SpeciesData &spb = species[nbr_sp[k]];
                    const double d = nbr_dist[k];
                    const float df = static_cast<float>(d);
                    const float pref_f = static_cast<float>(static_cast<double>(nbr_mult[k]) / (2.0 * d));
                    const float *brad_f = spb.rad_f.data();
                    int idx_p = minterp_find_idx_f32(df + r_nodes[0], brad_f);
                    int idx_m = minterp_find_idx_f32(std::abs(df - r_nodes[0]), brad_f);
                    for (int m = 0; m < MOLPOT_CHEB_M; ++m) {
                        const float rm = r_nodes[m];
                        float drv = 0.0f, dro = 0.0f;
                        minterp_diff_scalar_f32(df, rm, spb, true, idx_p, idx_m, drv, dro);
                        const float w = pref_f / rm;
                        S_rv[m] += w * drv;
                        S_ro[m] += w * dro;
                    }
                }
                float c_rv[MOLPOT_CHEB_M]{}, c_ro[MOLPOT_CHEB_M]{};
                for (int kc = 0; kc < MOLPOT_CHEB_M; ++kc) {
                    float arv = 0.0f, aro = 0.0f;
                    for (int m = 0; m < MOLPOT_CHEB_M; ++m) {
                        const float cm = tbl.cmat_f[kc * MOLPOT_CHEB_M + m];
                        arv += cm * S_rv[m];
                        aro += cm * S_ro[m];
                    }
                    c_rv[kc] = arv;
                    c_ro[kc] = aro;
                }
                const float tail_rv = (std::abs(c_rv[10]) + std::abs(c_rv[11])) / std::max(std::abs(c_rv[0]), 1.0e-12f);
                const float tail_ro = (std::abs(c_ro[10]) + std::abs(c_ro[11])) / std::max(std::abs(c_ro[0]), 1.0e-12f);
                if (tail_rv <= static_cast<float>(MOLPOT_CHEB_TAU_CERT) &&
                    tail_ro <= static_cast<float>(MOLPOT_CHEB_TAU_CERT)) {
                    const float inv_rmax2 = 1.0f / (rmax_f * rmax_f);
                    for (int j = 1; j < imax; ++j) {
                        const float rj = spa.rad_f[j];
                        const float tj = 2.0f * (rj * rj) * inv_rmax2 - 1.0f;
                        acc_zp_f[j] += rj * clenshaw12_f(tj, c_rv);
                        acc_rt_f[j] += rj * clenshaw12_f(tj, c_ro);
                    }
                } else {
                    for (int k : far_ks) eval_z1_direct_f32(k, acc_zp_f, acc_rt_f, diff_slope);
                }
            } else {
                for (int k : far_ks) eval_z1_direct_f32(k, acc_zp_f, acc_rt_f, diff_slope);
            }
            for (int k = z1e; k < end; ++k) {
                const SpeciesData &spb = species[nbr_sp[k]];
                const double d = nbr_dist[k];
                if (use_molpot_z3_global && d - r_max_a >= spb.r_z1_cut && imax > 1) {
                    const double mult_d = static_cast<double>(nbr_mult[k]);
                    const double delta440 = spb.snlo_rv[440] - spb.snlo_rv[439];
                    const double s_full = spb.c_rv * mult_d / d;
                    const double s_half = 0.5 * s_full;
                    const double c_off = (mult_d / (2.0 * d)) * (delta440 + spb.c_rv * (spb.rad[439] - d));
                    if (d <= spb.rad[439]) {
                        const int j_cut = static_cast<int>(
                            std::upper_bound(spa.rad.begin() + 1, spa.rad.begin() + imax, spb.rad[439] - d) - spa.rad.begin());
                        diff_slope[1] += s_full;
                        if (j_cut < imax) {
                            diff_slope[j_cut] -= s_half;
                            diff_const[j_cut] += c_off;
                        }
                    } else {
                        const int j_lo = static_cast<int>(
                            std::lower_bound(spa.rad.begin() + 1, spa.rad.begin() + imax, d - spb.rad[439]) - spa.rad.begin());
                        if (j_lo < imax) {
                            diff_slope[j_lo] += s_half;
                            diff_const[j_lo] += c_off;
                        }
                    }
                    continue;
                }
                const float df = static_cast<float>(d);
                const float pref_f = static_cast<float>(static_cast<double>(nbr_mult[k]) / (2.0 * d));
                const float *brad_f = spb.rad_f.data();
                double r_tail = spb.rad[439] - d;
                int j_start = 1;
                if (r_tail > 0.0) {
                    j_start = static_cast<int>(
                        std::upper_bound(spa.rad.begin() + 1, spa.rad.begin() + imax, r_tail) - spa.rad.begin());
                    if (j_start > 1 && spb.c_rv != 0.0) {
                        double s = spb.c_rv * static_cast<double>(nbr_mult[k]) / d;
                        diff_slope[1] += s;
                        diff_slope[j_start] -= s;
                    }
                }
                if (j_start >= imax) continue;

                int j = j_start;
                float x_init_p = df + spa.rad_f[j];
                float x_init_m = std::abs(df - spa.rad_f[j]);
                int idx_p = (x_init_p >= brad_f[1] && x_init_p < brad_f[439]) ? minterp_find_idx_f32(x_init_p, brad_f) : 1;
                int idx_m = (x_init_m >= brad_f[1] && x_init_m < brad_f[439]) ? minterp_find_idx_f32(x_init_m, brad_f) : 1;
#if defined(__AVX2__) && defined(__FMA__)
                const __m256 vdf = _mm256_set1_ps(df);
                const __m256 vpref = _mm256_set1_ps(pref_f);
                const __m256 vabs_f = _mm256_set1_ps(-0.0f);
                const __m256 vrv_hi = _mm256_set1_ps(spb.snlo_rv_440_f);
                const __m256 vcrv = _mm256_set1_ps(spb.c_rv_f);
                for (; j + 8 <= imax; j += 8) {
                    __m256 vrj = _mm256_loadu_ps(spa.rad_f.data() + j);
                    float xp0 = df + spa.rad_f[j];
                    float xm0 = std::abs(df - spa.rad_f[j]), xm7 = std::abs(df - spa.rad_f[j + 7]);
                    float xm_lo = std::min(xm0, xm7), xm_hi = std::max(xm0, xm7);
                    if (xp0 > brad_f[439] && xm_lo > brad_f[idx_m] && xm_hi < brad_f[idx_m + 1] &&
                        ((df >= spa.rad_f[j + 7]) || (df <= spa.rad_f[j]))) {
                        __m256 vxm = _mm256_andnot_ps(vabs_f, _mm256_sub_ps(vdf, vrj));
                        __m256 vtm = _mm256_sub_ps(vxm, _mm256_set1_ps(spb.cubic_xref_f[idx_m]));
                        __m256 rvm = _mm256_fmadd_ps(vcrv, vxm,
                            _mm256_fmadd_ps(vtm, _mm256_fmadd_ps(vtm, _mm256_fmadd_ps(vtm,
                                _mm256_set1_ps(spb.rv_a3_f[idx_m]), _mm256_set1_ps(spb.rv_a2_f[idx_m])),
                                _mm256_set1_ps(spb.rv_a1_f[idx_m])), _mm256_set1_ps(spb.rv_a0_f[idx_m])));
                        _mm256_storeu_ps(acc_zp_f + j, _mm256_fmadd_ps(vpref, _mm256_sub_ps(vrv_hi, rvm), _mm256_loadu_ps(acc_zp_f + j)));
                        continue;
                    }
                    for (int jj = j; jj < j + 8; ++jj) {
                        float drv = 0.0f, dro = 0.0f;
                        minterp_diff_scalar_f32(df, spa.rad_f[jj], spb, false, idx_p, idx_m, drv, dro);
                        acc_zp_f[jj] += pref_f * drv;
                    }
                }
#endif
                for (; j < imax; ++j) {
                    float drv = 0.0f, dro = 0.0f;
                    minterp_diff_scalar_f32(df, spa.rad_f[j], spb, false, idx_p, idx_m, drv, dro);
                    acc_zp_f[j] += pref_f * drv;
                }
            }

            zp[0] = spa.rv[0];
            rt[0] = spa.ro[0];
            const double ts = env_tail_slope[e];
            double cur_slope = ts;
            double cur_const = 0.0;
            for (int j = 1; j < imax; ++j) {
                cur_slope += diff_slope[j];
                cur_const += diff_const[j];
                double rj = spa.rad[j];
                zp[j] = static_cast<double>(acc_zp_f[j]) + cur_slope * rj + cur_const + spa.rv[j];
                rt[j] = static_cast<double>(acc_rt_f[j]) * rj + spa.ro[j];
            }
            return;
        }

        double acc_zp[441]{};
        double acc_rt[441]{};
        double diff_slope[442]{};
        double diff_const[442]{};

        auto eval_z1_direct_f64 = [&](int k) {
            const SpeciesData &spb = species[nbr_sp[k]];
            const double d = nbr_dist[k];
            const double pref = static_cast<double>(nbr_mult[k]) / (2.0 * d);
            const double *brad = spb.rad.data();
            const double *brv = spb.snlo_rv.data();
            const double *bro = spb.snlo_roq.data();

            int j_start = 1;
            if (d > spb.r_z1_cut && d + spa.rad[imax - 1] <= brad[439]) {
                double r_tail = d - spb.r_z1_cut;
                j_start = static_cast<int>(
                    std::upper_bound(spa.rad.begin() + 1, spa.rad.begin() + imax, r_tail) - spa.rad.begin());
                if (j_start > 1 && spb.c_rv != 0.0) {
                    double s = spb.c_rv * static_cast<double>(nbr_mult[k]) / d;
                    diff_slope[1] += s;
                    diff_slope[j_start] -= s;
                }
            }
            if (j_start >= imax) return;

            int j = j_start;
            double x_init_p = d + spa.rad[j];
            double x_init_m = std::abs(d - spa.rad[j]);
            int idx_p = (x_init_p >= brad[1] && x_init_p < brad[439]) ? minterp_find_idx(x_init_p, brad) : 1;
            int idx_m = (x_init_m >= brad[1] && x_init_m < brad[439]) ? minterp_find_idx(x_init_m, brad) : 1;
#if defined(__AVX2__) && defined(__FMA__)
            const __m256d vd = _mm256_set1_pd(d);
            const __m256d vpref = _mm256_set1_pd(pref);
            const __m256d vabs_mask = _mm256_set1_pd(-0.0);
            for (; j + 4 <= imax; j += 4) {
                __m256d vrj = _mm256_loadu_pd(spa.rad.data() + j);
                __m256d vxp = _mm256_add_pd(vd, vrj);
                __m256d vxm = _mm256_andnot_pd(vabs_mask, _mm256_sub_pd(vd, vrj));
                double xp0 = d + spa.rad[j], xp3 = d + spa.rad[j + 3];
                double xm0 = std::abs(d - spa.rad[j]), xm3 = std::abs(d - spa.rad[j + 3]);
                double xm_lo = std::min(xm0, xm3), xm_hi = std::max(xm0, xm3);
                if (xp0 > brad[idx_p] && xp3 < brad[idx_p + 1] &&
                    xm_lo > brad[idx_m] && xm_hi < brad[idx_m + 1] &&
                    ((d >= spa.rad[j + 3]) || (d <= spa.rad[j]))) {
                    __m256d tp = _mm256_sub_pd(vxp, _mm256_set1_pd(spb.cubic_xref[idx_p]));
                    __m256d tm = _mm256_sub_pd(vxm, _mm256_set1_pd(spb.cubic_xref[idx_m]));
                    __m256d rvp = _mm256_fmadd_pd(tp, _mm256_fmadd_pd(tp, _mm256_fmadd_pd(tp,
                        _mm256_set1_pd(spb.rv_a3[idx_p]), _mm256_set1_pd(spb.rv_a2[idx_p])),
                        _mm256_set1_pd(spb.rv_a1[idx_p])), _mm256_set1_pd(spb.rv_a0[idx_p]));
                    __m256d rvm = _mm256_fmadd_pd(tm, _mm256_fmadd_pd(tm, _mm256_fmadd_pd(tm,
                        _mm256_set1_pd(spb.rv_a3[idx_m]), _mm256_set1_pd(spb.rv_a2[idx_m])),
                        _mm256_set1_pd(spb.rv_a1[idx_m])), _mm256_set1_pd(spb.rv_a0[idx_m]));
                    __m256d rop = _mm256_fmadd_pd(tp, _mm256_fmadd_pd(tp, _mm256_fmadd_pd(tp,
                        _mm256_set1_pd(spb.roq_a3[idx_p]), _mm256_set1_pd(spb.roq_a2[idx_p])),
                        _mm256_set1_pd(spb.roq_a1[idx_p])), _mm256_set1_pd(spb.roq_a0[idx_p]));
                    __m256d rom = _mm256_fmadd_pd(tm, _mm256_fmadd_pd(tm, _mm256_fmadd_pd(tm,
                        _mm256_set1_pd(spb.roq_a3[idx_m]), _mm256_set1_pd(spb.roq_a2[idx_m])),
                        _mm256_set1_pd(spb.roq_a1[idx_m])), _mm256_set1_pd(spb.roq_a0[idx_m]));
                    _mm256_storeu_pd(acc_zp + j, _mm256_fmadd_pd(vpref, _mm256_sub_pd(rvp, rvm), _mm256_loadu_pd(acc_zp + j)));
                    _mm256_storeu_pd(acc_rt + j, _mm256_fmadd_pd(vpref, _mm256_sub_pd(rop, rom), _mm256_loadu_pd(acc_rt + j)));
                    continue;
                }
                (void)vxm;
                for (int jj = j; jj < j + 4; ++jj) {
                    double rj = spa.rad[jj];
                    double xp = d + rj;
                    double xm = std::abs(d - rj);
                    double rv_p = 0.0, ro_p = 0.0, rv_m = 0.0, ro_m = 0.0;
                    minterp_cubic_pair(xp, idx_p, brad, brv, bro, spb.cubic_xref.data(),
                                       spb.rv_a0.data(), spb.rv_a1.data(), spb.rv_a2.data(), spb.rv_a3.data(),
                                       spb.roq_a0.data(), spb.roq_a1.data(), spb.roq_a2.data(), spb.roq_a3.data(),
                                       rv_p, ro_p);
                    minterp_cubic_pair(xm, idx_m, brad, brv, bro, spb.cubic_xref.data(),
                                       spb.rv_a0.data(), spb.rv_a1.data(), spb.rv_a2.data(), spb.rv_a3.data(),
                                       spb.roq_a0.data(), spb.roq_a1.data(), spb.roq_a2.data(), spb.roq_a3.data(),
                                       rv_m, ro_m);
                    acc_zp[jj] += pref * (rv_p - rv_m);
                    acc_rt[jj] += pref * (ro_p - ro_m);
                }
            }
#endif
            for (; j < imax; ++j) {
                double rj = spa.rad[j];
                double xp = d + rj;
                double xm = std::abs(d - rj);
                double rv_p = 0.0, ro_p = 0.0, rv_m = 0.0, ro_m = 0.0;
                minterp_cubic_pair(xp, idx_p, brad, brv, bro, spb.cubic_xref.data(),
                                   spb.rv_a0.data(), spb.rv_a1.data(), spb.rv_a2.data(), spb.rv_a3.data(),
                                   spb.roq_a0.data(), spb.roq_a1.data(), spb.roq_a2.data(), spb.roq_a3.data(),
                                   rv_p, ro_p);
                minterp_cubic_pair(xm, idx_m, brad, brv, bro, spb.cubic_xref.data(),
                                   spb.rv_a0.data(), spb.rv_a1.data(), spb.rv_a2.data(), spb.rv_a3.data(),
                                   spb.roq_a0.data(), spb.roq_a1.data(), spb.roq_a2.data(), spb.roq_a3.data(),
                                   rv_m, ro_m);
                acc_zp[j] += pref * (rv_p - rv_m);
                acc_rt[j] += pref * (ro_p - ro_m);
            }
        };

        for (int k = off; k < z1e; ++k) {
            const SpeciesData &spb = species[nbr_sp[k]];
            const double d = nbr_dist[k];
            if (cheb_active && d >= 1.4 * r_max_a && d + r_max_a <= spb.rad[439] &&
                (use_molpot_z3_global || d <= spb.r_z1_cut)) {
                far_ks.push_back(k);
                continue;
            }
            eval_z1_direct_f64(k);
        }
        if (far_ks.size() >= 4) {
            const auto &tbl = get_molpot_cheb_tables();
            double r_nodes[MOLPOT_CHEB_M];
            for (int m = 0; m < MOLPOT_CHEB_M; ++m) r_nodes[m] = r_max_a * tbl.rhat[m];
            double S_rv[MOLPOT_CHEB_M]{}, S_ro[MOLPOT_CHEB_M]{};
            for (int k : far_ks) {
                const SpeciesData &spb = species[nbr_sp[k]];
                const double d = nbr_dist[k];
                const double pref = static_cast<double>(nbr_mult[k]) / (2.0 * d);
                const double *brad = spb.rad.data();
                const double *brv = spb.snlo_rv.data();
                const double *bro = spb.snlo_roq.data();
                int idx_p = minterp_find_idx(d + r_nodes[0], brad);
                int idx_m = minterp_find_idx(std::abs(d - r_nodes[0]), brad);
                for (int m = 0; m < MOLPOT_CHEB_M; ++m) {
                    const double rm = r_nodes[m];
                    double rv_p = 0.0, ro_p = 0.0, rv_m = 0.0, ro_m = 0.0;
                    minterp_cubic_pair(d + rm, idx_p, brad, brv, bro, spb.cubic_xref.data(),
                                       spb.rv_a0.data(), spb.rv_a1.data(), spb.rv_a2.data(), spb.rv_a3.data(),
                                       spb.roq_a0.data(), spb.roq_a1.data(), spb.roq_a2.data(), spb.roq_a3.data(),
                                       rv_p, ro_p);
                    minterp_cubic_pair(std::abs(d - rm), idx_m, brad, brv, bro, spb.cubic_xref.data(),
                                       spb.rv_a0.data(), spb.rv_a1.data(), spb.rv_a2.data(), spb.rv_a3.data(),
                                       spb.roq_a0.data(), spb.roq_a1.data(), spb.roq_a2.data(), spb.roq_a3.data(),
                                       rv_m, ro_m);
                    const double w = pref / rm;
                    S_rv[m] += w * (rv_p - rv_m);
                    S_ro[m] += w * (ro_p - ro_m);
                }
            }
            double c_rv[MOLPOT_CHEB_M]{}, c_ro[MOLPOT_CHEB_M]{};
            for (int kc = 0; kc < MOLPOT_CHEB_M; ++kc) {
                double arv = 0.0, aro = 0.0;
                for (int m = 0; m < MOLPOT_CHEB_M; ++m) {
                    const double cm = tbl.cmat[kc * MOLPOT_CHEB_M + m];
                    arv += cm * S_rv[m];
                    aro += cm * S_ro[m];
                }
                c_rv[kc] = arv;
                c_ro[kc] = aro;
            }
            const double tail_rv = (std::abs(c_rv[10]) + std::abs(c_rv[11])) / std::max(std::abs(c_rv[0]), 1.0e-12);
            const double tail_ro = (std::abs(c_ro[10]) + std::abs(c_ro[11])) / std::max(std::abs(c_ro[0]), 1.0e-12);
            if (tail_rv <= MOLPOT_CHEB_TAU_CERT && tail_ro <= MOLPOT_CHEB_TAU_CERT) {
                const double inv_rmax2 = 1.0 / (r_max_a * r_max_a);
                for (int j = 1; j < imax; ++j) {
                    const double rj = spa.rad[j];
                    const double tj = 2.0 * (rj * rj) * inv_rmax2 - 1.0;
                    acc_zp[j] += rj * clenshaw12_d(tj, c_rv);
                    acc_rt[j] += rj * clenshaw12_d(tj, c_ro);
                }
            } else {
                for (int k : far_ks) eval_z1_direct_f64(k);
            }
        } else {
            for (int k : far_ks) eval_z1_direct_f64(k);
        }
        for (int k = z1e; k < end; ++k) {
            const SpeciesData &spb = species[nbr_sp[k]];
            const double d = nbr_dist[k];
            if (use_molpot_z3_global && d - r_max_a >= spb.r_z1_cut && imax > 1) {
                const double mult_d = static_cast<double>(nbr_mult[k]);
                const double delta440 = spb.snlo_rv[440] - spb.snlo_rv[439];
                const double s_full = spb.c_rv * mult_d / d;
                const double s_half = 0.5 * s_full;
                const double c_off = (mult_d / (2.0 * d)) * (delta440 + spb.c_rv * (spb.rad[439] - d));
                if (d <= spb.rad[439]) {
                    const int j_cut = static_cast<int>(
                        std::upper_bound(spa.rad.begin() + 1, spa.rad.begin() + imax, spb.rad[439] - d) - spa.rad.begin());
                    diff_slope[1] += s_full;
                    if (j_cut < imax) {
                        diff_slope[j_cut] -= s_half;
                        diff_const[j_cut] += c_off;
                    }
                } else {
                    const int j_lo = static_cast<int>(
                        std::lower_bound(spa.rad.begin() + 1, spa.rad.begin() + imax, d - spb.rad[439]) - spa.rad.begin());
                    if (j_lo < imax) {
                        diff_slope[j_lo] += s_half;
                        diff_const[j_lo] += c_off;
                    }
                }
                continue;
            }
            const double pref = static_cast<double>(nbr_mult[k]) / (2.0 * d);
            const double *brad = spb.rad.data();
            const double *brv = spb.snlo_rv.data();
            double r_tail = brad[439] - d;
            int j_start = 1;
            if (r_tail > 0.0) {
                j_start = static_cast<int>(
                    std::upper_bound(spa.rad.begin() + 1, spa.rad.begin() + imax, r_tail) - spa.rad.begin());
                if (j_start > 1 && spb.c_rv != 0.0) {
                    double s = spb.c_rv * static_cast<double>(nbr_mult[k]) / d;
                    diff_slope[1] += s;
                    diff_slope[j_start] -= s;
                }
            }
            if (j_start >= imax) continue;

            int j = j_start;
            double x_init_p = d + spa.rad[j];
            double x_init_m = std::abs(d - spa.rad[j]);
            int idx_p = (x_init_p >= brad[1] && x_init_p < brad[439]) ? minterp_find_idx(x_init_p, brad) : 1;
            int idx_m = (x_init_m >= brad[1] && x_init_m < brad[439]) ? minterp_find_idx(x_init_m, brad) : 1;
            const double rv_hi = brv[440];
#if defined(__AVX2__) && defined(__FMA__)
            const __m256d vd = _mm256_set1_pd(d);
            const __m256d vpref = _mm256_set1_pd(pref);
            const __m256d vabs_mask = _mm256_set1_pd(-0.0);
            for (; j + 4 <= imax; j += 4) {
                __m256d vrj = _mm256_loadu_pd(spa.rad.data() + j);
                __m256d vxp = _mm256_add_pd(vd, vrj);
                __m256d vxm = _mm256_andnot_pd(vabs_mask, _mm256_sub_pd(vd, vrj));
                double xp0 = d + spa.rad[j];
                double xm0 = std::abs(d - spa.rad[j]), xm3 = std::abs(d - spa.rad[j + 3]);
                double xm_lo = std::min(xm0, xm3), xm_hi = std::max(xm0, xm3);
                if (xp0 > brad[439] && xm_lo > brad[idx_m] && xm_hi < brad[idx_m + 1] &&
                    ((d >= spa.rad[j + 3]) || (d <= spa.rad[j]))) {
                    __m256d tm = _mm256_sub_pd(vxm, _mm256_set1_pd(spb.cubic_xref[idx_m]));
                    __m256d rvp = _mm256_set1_pd(rv_hi);
                    __m256d rvm = _mm256_fmadd_pd(tm, _mm256_fmadd_pd(tm, _mm256_fmadd_pd(tm,
                        _mm256_set1_pd(spb.rv_a3[idx_m]), _mm256_set1_pd(spb.rv_a2[idx_m])),
                        _mm256_set1_pd(spb.rv_a1[idx_m])), _mm256_set1_pd(spb.rv_a0[idx_m]));
                    _mm256_storeu_pd(acc_zp + j, _mm256_fmadd_pd(vpref, _mm256_sub_pd(rvp, rvm), _mm256_loadu_pd(acc_zp + j)));
                    (void)vxp;
                    continue;
                }
                (void)vxp;
                (void)vxm;
                for (int jj = j; jj < j + 4; ++jj) {
                    double rj = spa.rad[jj];
                    double xp = d + rj;
                    double xm = std::abs(d - rj);
                    double rv_p = minterp_cubic_single(xp, idx_p, brad, brv, spb.cubic_xref.data(),
                                                       spb.rv_a0.data(), spb.rv_a1.data(), spb.rv_a2.data(), spb.rv_a3.data());
                    double rv_m = minterp_cubic_single(xm, idx_m, brad, brv, spb.cubic_xref.data(),
                                                       spb.rv_a0.data(), spb.rv_a1.data(), spb.rv_a2.data(), spb.rv_a3.data());
                    acc_zp[jj] += pref * (rv_p - rv_m);
                }
            }
#endif
            for (; j < imax; ++j) {
                double rj = spa.rad[j];
                double xp = d + rj;
                double xm = std::abs(d - rj);
                double rv_p = minterp_cubic_single(xp, idx_p, brad, brv, spb.cubic_xref.data(),
                                                   spb.rv_a0.data(), spb.rv_a1.data(), spb.rv_a2.data(), spb.rv_a3.data());
                double rv_m = minterp_cubic_single(xm, idx_m, brad, brv, spb.cubic_xref.data(),
                                                   spb.rv_a0.data(), spb.rv_a1.data(), spb.rv_a2.data(), spb.rv_a3.data());
                acc_zp[j] += pref * (rv_p - rv_m);
            }
        }

        zp[0] = spa.rv[0];
        rt[0] = spa.ro[0];
        const double ts = env_tail_slope[e];
        double cur_slope = ts;
        double cur_const = 0.0;
        for (int j = 1; j < imax; ++j) {
            cur_slope += diff_slope[j];
            cur_const += diff_const[j];
            double rj = spa.rad[j];
            zp[j] = acc_zp[j] + cur_slope * rj + cur_const + spa.rv[j];
            rt[j] = acc_rt[j] * rj + spa.ro[j];
        }
    };

    auto post_molpot_env = [&](int e) {
        const SpeciesData &sp = species[env_sp[e]];
        const int imax = env_imax[e];
        const double *zp = zpalph_env.data() + static_cast<size_t>(e) * 441;
        const double *rt = rototl_env.data() + static_cast<size_t>(e) * 441;
        double *vc = vcoul_env.data() + static_cast<size_t>(e) * 441;
        double *bt = beta_env.data() + static_cast<size_t>(e) * 441;
        double *gm = gamma_env.data() + static_cast<size_t>(e) * 441;

        double q_buf[441]{};
        constexpr double pi4 = 4.0 * PI;
        const double fac2 = 6.0 * sp.alphap * std::cbrt(3.0 / (32.0 * PI * PI));
        q_buf[0] = 0.0;
        vc[0] = 0.0;
        for (int j = 1; j < imax; ++j) {
            double rj = sp.rad[j];
            q_buf[j] = pi4 * rj * zp[j];
            vc[j] = (zp[j] - fac2 * std::cbrt(rj * std::abs(rt[j]))) / rj;
        }
        mintegr(rt, gm, sp.rad.data(), imax);
        mintegr(q_buf, bt, sp.rad.data(), imax);

        double rsc_val = 0.5 * env_any_dist[e];
        if (env_z[e] != 0) {
            double zf = static_cast<double>(env_z[e]);
            for (int j = 0; j < imax; ++j) {
                double chpci = (zf - gm[j]) / zf;
                if (chpci <= CHPERC) {
                    rsc_val = sp.rad[j];
                    break;
                }
            }
        }
        rsc_env[e] = rsc_val;
    };

    if (gpu_csr_used) {
        #pragma omp parallel for schedule(dynamic, 4)
        for (int e = 0; e < n_envs; ++e) post_molpot_env(e);
    } else if (allow_gpu && backend_req_mode == 2) {
        int rc = phagen_gpu_molpot(
            n_species, sp_rad_flat.data(), sp_rv.data(), sp_ro.data(),
            sp_snlo_rv.data(), sp_snlo_roq.data(),
            n_envs, env_sp.data(), env_imax.data(), env_tail_slope.data(),
            env_nbr_off.data(), env_z1_end.data(),
            nbr_sp.get(), nbr_dist.get(), nbr_mult.get(),
            zpalph_env.data(), rototl_env.data(), gpu_vram_limit_bytes, precision_mode);
        if (rc == 0) {
            molpot_gpu_ok = true;
            molpot_gpu_envs_cnt = n_envs;
            #pragma omp parallel for schedule(dynamic, 4)
            for (int e = 0; e < n_envs; ++e) post_molpot_env(e);
        }
    } else if (allow_gpu && backend_req_mode == 3 && n_envs >= 2) {
        std::mutex q_mtx;
        int q_lo = 0;
        int q_hi = n_envs;
        const int max_chunk = std::max(1, std::min(128, (n_envs + 3) / 4));
        std::vector<std::pair<int, int>> gpu_ranges;

        std::thread gpu_thr([&]() {
            std::vector<int> sub_nbr_off;
            std::vector<int> sub_z1_end;
            while (true) {
                int beg = 0, end = 0;
                {
                    std::lock_guard<std::mutex> lk(q_mtx);
                    if (q_lo >= q_hi) break;
                    int rem = q_hi - q_lo;
                    int take = (rem > 1) ? std::min(max_chunk, std::max(1, rem / 2)) : 1;
                    beg = q_lo;
                    end = q_lo + take;
                    q_lo = end;
                }
                const int take = end - beg;
                const int base = env_nbr_off[beg];
                sub_nbr_off.resize(take + 1);
                sub_z1_end.resize(take);
                for (int i = 0; i <= take; ++i) sub_nbr_off[i] = env_nbr_off[beg + i] - base;
                for (int i = 0; i < take; ++i) sub_z1_end[i] = env_z1_end[beg + i] - base;
                int rc = phagen_gpu_molpot(
                    n_species, sp_rad_flat.data(), sp_rv.data(), sp_ro.data(),
                    sp_snlo_rv.data(), sp_snlo_roq.data(),
                    take, env_sp.data() + beg, env_imax.data() + beg, env_tail_slope.data() + beg,
                    sub_nbr_off.data(), sub_z1_end.data(),
                    nbr_sp.get() + base, nbr_dist.get() + base, nbr_mult.get() + base,
                    zpalph_env.data() + static_cast<size_t>(beg) * 441,
                    rototl_env.data() + static_cast<size_t>(beg) * 441,
                    gpu_vram_limit_bytes, precision_mode);
                if (rc == 0) {
                    molpot_gpu_envs_cnt += take;
                    molpot_gpu_ok = true;
                    gpu_ranges.push_back({beg, end});
                } else {
                    for (int e = beg; e < end; ++e) {
                        eval_molpot_env_cpu(e);
                        post_molpot_env(e);
                    }
                    std::lock_guard<std::mutex> lk(q_mtx);
                    molpot_cpu_envs_cnt += take;
                    break;
                }
            }
        });

        int cpu_local_total = 0;
        #pragma omp parallel reduction(+:cpu_local_total)
        {
            while (true) {
                int e = -1;
                {
                    std::lock_guard<std::mutex> lk(q_mtx);
                    if (q_lo < q_hi) {
                        --q_hi;
                        e = q_hi;
                    }
                }
                if (e < 0) break;
                eval_molpot_env_cpu(e);
                post_molpot_env(e);
                ++cpu_local_total;
            }
        }
        gpu_thr.join();
        molpot_cpu_envs_cnt += cpu_local_total;
        for (const auto &rng : gpu_ranges) {
            #pragma omp parallel for schedule(dynamic, 4)
            for (int e = rng.first; e < rng.second; ++e) post_molpot_env(e);
        }
    }

    if (molpot_gpu_envs_cnt + molpot_cpu_envs_cnt < n_envs) {
        #pragma omp parallel for schedule(dynamic, 1)
        for (int e = 0; e < n_envs; ++e) {
            eval_molpot_env_cpu(e);
            post_molpot_env(e);
        }
        molpot_cpu_envs_cnt = n_envs;
    }
    g_last_phagen_stats.molpot_gpu_envs.store(molpot_gpu_envs_cnt, std::memory_order_relaxed);
    g_last_phagen_stats.molpot_cpu_envs.store(molpot_cpu_envs_cnt, std::memory_order_relaxed);

    // Step 6: Stage B — exact GRPNEI RS_MT per physical atom & continuum prototype splitting
    const auto t_rs0 = prof_now();
    std::vector<double> rs_mt_atom(n_atoms, 0.0);
    if (cfg.norman == "extrad") {
        for (int a = 0; a < n_atoms; ++a) rs_mt_atom[a] = cfg.atoms[a].extra;
    } else if (cfg.noproto) {
        // Evaluate physical atoms in exact ascending j order (reusing env_rep's find_d_nn)
        #pragma omp parallel
        {
            FindDnnScratch scr;
            #pragma omp for schedule(dynamic, 16)
            for (int a = 0; a < n_atoms; ++a) {
                if (cfg.atoms[a].z == 0) continue;
                int e = atom_to_env[a];
                double dnn = 1e30;
                int mn = -1;
                if (a == env_rep[e]) {
                    dnn = env_dnn[e];
                    mn = env_mn_atom[e];
                } else {
                    find_d_nn(a, true, dnn, mn, scr);
                    if (mn < 0) find_d_nn(a, false, dnn, mn, scr);
                }
                int mn_e = (mn >= 0) ? atom_to_env[mn] : e;
                double r = dnn * (1.0 + cfg.ovlpfac) / (1.0 + rsc_env[mn_e] / rsc_env[e]);
                if (cfg.atoms[a].z == 1 && cfg.optrsh == "y") r = cfg.rsh;
                rs_mt_atom[a] = r;
            }
        }
        {
            FindDnnScratch scr;
            for (int a = 0; a < n_atoms; ++a) {
                if (cfg.atoms[a].z != 0) continue;
                int e = atom_to_env[a];
                double dnn_any = 1e30;
                int mn_any = -1;
                if (a == env_rep[e]) {
                    dnn_any = env_any_dist[e];
                    mn_any = env_any_atom[e];
                } else {
                    find_d_nn(a, false, dnn_any, mn_any, scr);
                }
                double r = (mn_any < 0 || cfg.atoms[mn_any].z == 0)
                               ? dnn_any * (1.0 + cfg.ovlpfac) * 0.5
                               : (dnn_any - rs_mt_atom[mn_any]) * (1.0 + cfg.ovlpfac);
                if (cfg.norman == "stdfac" || cfg.norman == "scaled") {
                    double redf = (cfg.norman == "stdfac") ? 0.8 : cfg.atoms[a].extra;
                    r = redf * rsc_env[e];
                }
                rs_mt_atom[a] = r;
            }
        }
    } else {
        // !cfg.noproto: assign per equivalence class env_rep[e] and propagate to members
        for (int e = 0; e < n_envs; ++e) {
            int a = env_rep[e];
            if (cfg.atoms[a].z == 0) continue;
            int mn_e = (env_mn_atom[e] >= 0) ? atom_to_env[env_mn_atom[e]] : e;
            double r = env_dnn[e] * (1.0 + cfg.ovlpfac) / (1.0 + rsc_env[mn_e] / rsc_env[e]);
            if (cfg.atoms[a].z == 1 && cfg.optrsh == "y") r = cfg.rsh;
            for (int m : env_members[e]) rs_mt_atom[m] = r;
        }
        for (int e = 0; e < n_envs; ++e) {
            int a = env_rep[e];
            if (cfg.atoms[a].z != 0) continue;
            int mn_any = env_any_atom[e];
            double r = (mn_any < 0 || cfg.atoms[mn_any].z == 0)
                           ? env_any_dist[e] * (1.0 + cfg.ovlpfac) * 0.5
                           : (env_any_dist[e] - rs_mt_atom[mn_any]) * (1.0 + cfg.ovlpfac);
            if (cfg.norman == "stdfac" || cfg.norman == "scaled") {
                double redf = (cfg.norman == "stdfac") ? 0.8 : cfg.atoms[a].extra;
                r = redf * rsc_env[e];
            }
            for (int m : env_members[e]) rs_mt_atom[m] = r;
        }
    }

    // Form final continuum prototypes c = 0 .. n_centers - 1 by splitting (env_id, rs_mt)
    std::vector<int> proto_rep;
    std::vector<int> atom_to_proto(n_atoms, -1);
    std::vector<std::vector<int>> proto_members;
    std::vector<int> center_env;
    std::vector<double> rs_mt;

    if (do_dedup && cfg.noproto) {
        proto_rep.reserve(n_envs);
        proto_members.reserve(n_envs);
        center_env.reserve(n_envs);
        rs_mt.reserve(n_envs);

        proto_rep.push_back(0);
        proto_members.push_back({0});
        atom_to_proto[0] = 0;
        center_env.push_back(0);
        rs_mt.push_back(rs_mt_atom[0]);

        std::unordered_map<uint64_t, std::vector<int>> split_map;
        split_map.reserve(n_envs * 2);
        for (int a = 1; a < n_atoms; ++a) {
            int e = atom_to_env[a];
            if (env_members[e].size() == 1) {
                int cid = static_cast<int>(proto_rep.size());
                proto_rep.push_back(a);
                proto_members.push_back({a});
                atom_to_proto[a] = cid;
                center_env.push_back(e);
                rs_mt.push_back(rs_mt_atom[a]);
                continue;
            }
            int64_t qrs = quant_dist(rs_mt_atom[a], 1e8);
            uint64_t key = splitmix64(static_cast<uint64_t>(e)) ^ splitmix64(static_cast<uint64_t>(qrs));
            auto &vec = split_map[key];
            int matched = -1;
            for (int cand_c : vec) {
                if (center_env[cand_c] == e && quant_dist(rs_mt[cand_c], 1e8) == qrs) {
                    matched = cand_c;
                    break;
                }
            }
            if (matched < 0) {
                matched = static_cast<int>(proto_rep.size());
                proto_rep.push_back(a);
                proto_members.push_back({a});
                center_env.push_back(e);
                rs_mt.push_back(rs_mt_atom[a]);
                vec.push_back(matched);
            } else {
                proto_members[matched].push_back(a);
            }
            atom_to_proto[a] = matched;
        }
    } else {
        proto_rep = std::move(env_rep);
        proto_members = std::move(env_members);
        atom_to_proto = std::move(atom_to_env);
        center_env.resize(n_envs);
        rs_mt.resize(n_envs);
        for (int c = 0; c < n_envs; ++c) {
            center_env[c] = c;
            rs_mt[c] = rs_mt_atom[proto_rep[c]];
        }
    }

    const int n_centers = static_cast<int>(proto_rep.size());
    std::vector<int> center_sp(n_centers);
    std::vector<int> center_z(n_centers);
    std::vector<int> kplace(n_centers, 0);
    std::vector<int> kmax_hs(n_centers, 0);
    std::vector<double> h_hs(n_centers, 0.0);
    std::vector<double> vint_c(n_centers, 0.0);
    std::vector<double> charge_c(n_centers, 0.0);

    for (int c = 0; c < n_centers; ++c) {
        int e = center_env[c];
        center_sp[c] = env_sp[e];
        center_z[c] = env_z[e];
        const SpeciesData &sp = species[center_sp[c]];
        const int imax = env_imax[e];
        int kpl = 1;
        double target = rs_mt[c];
        for (int j = 1; j < imax - 1; ++j) {
            if (sp.rad[j] >= target) {
                kpl = j;
                break;
            }
            kpl = j;
        }
        if (kpl > 1 && std::abs(sp.rad[kpl - 1] - target) <= std::abs(sp.rad[kpl] - target)) {
            kpl -= 1;
        }
        if (kpl < 4) kpl = 4;
        if (kpl > imax - 4) kpl = imax - 4;
        kplace[c] = kpl;
        kmax_hs[c] = kpl + 3;
        h_hs[c] = sp.rad[1];

        const double *bt = beta_env.data() + static_cast<size_t>(e) * 441;
        const double *gm = gamma_env.data() + static_cast<size_t>(e) * 441;
        vint_c[c] = dinterp(&sp.rad[kpl - 3], &bt[kpl - 3], 7, target);
        charge_c[c] = dinterp(&sp.rad[kpl - 3], &gm[kpl - 3], 7, target);
    }

    // Outer sphere (NOUT=1) at pos_osph: RS(1) = ANMAX + RS(NDAT)
    double anmax = 0.0;
    std::vector<double> d_osph(n_atoms);
    phagen_f_cand_dists_(&pos_osph.x, &pos_osph.y, &pos_osph.z, &n_atoms,
                          px_mol.data(), py_mol.data(), pz_mol.data(), d_osph.data());
    for (int i = 0; i < n_atoms; ++i) {
        if (d_osph[i] > anmax) anmax = d_osph[i];
    }
    double rs_os = anmax + (cfg.noproto ? rs_mt_atom[n_atoms - 1] : rs_mt[n_centers - 1]);

    // Evaluate outer sphere BETA_os and GAMMA_os at a 7-point stencil around rs_os
    std::array<double, 441> rad_os{};
    build_hs_mesh(0, rad_os.data());
    double r_st[7];
    if (rs_os <= rad_os[437]) {
        int kpl_os = 4;
        for (int j = 4; j < 438; ++j) {
            if (rad_os[j] >= rs_os) {
                kpl_os = j;
                break;
            }
        }
        if (kpl_os > 4 && std::abs(rad_os[kpl_os - 1] - rs_os) <= std::abs(rad_os[kpl_os] - rs_os)) {
            kpl_os -= 1;
        }
        for (int w = 0; w < 7; ++w) r_st[w] = rad_os[kpl_os - 3 + w];
    } else {
        double h_u = rs_os * 0.002;
        for (int w = 0; w < 7; ++w) r_st[w] = rs_os + static_cast<double>(w - 3) * h_u;
    }

    double beta_st[7]{}, gamma_st[7]{};
    #pragma omp parallel
    {
        double lb[7]{}, lg[7]{};
        #pragma omp for schedule(static) nowait
        for (int i = 0; i < n_atoms; ++i) {
            const SpeciesData &sp = species[atom_sp[i]];
            double d = d_osph[i];
            if (d < 1.0e-7) {
                for (int w = 0; w < 7; ++w) {
                    double rj = r_st[w];
                    double rv_v = minterp_o1(rj, sp.rv.data(), sp.rad.data());
                    double ro_v = minterp_o1(rj, sp.ro.data(), sp.rad.data());
                    double gm_v = minterp_o1(rj, sp.m1_ro.data(), sp.rad.data());
                    double bt_v = minterp_o1(rj, sp.xi_rv_r.data(), sp.rad.data());
                    double rot_w = ro_v / rj;
                    lb[w] += 4.0 * PI * (bt_v - 0.5 * rv_v * rj * rj + 0.5 * rv_v * rj * rj);
                    lg[w] += gm_v - 0.5 * ro_v * rj + 0.5 * (rot_w * rj) * rj;
                }
            } else {
                // Fast exact analytic tail when atom lies well inside r_st[0]
                if (r_st[0] - d > sp.rad[439]) {
                    for (int w = 0; w < 7; ++w) {
                        lb[w] += 4.0 * PI * sp.p_tot;
                        lg[w] += sp.q_tot;
                    }
                } else {
                    for (int w = 0; w < 7; ++w) {
                        double rj = r_st[w];
                        double xp = d + rj;
                        double xm = std::abs(d - rj);
                        double rmd = rj - d;

                        double a_rv = (minterp_o1(xp, sp.snlo_rv.data(), sp.rad.data()) -
                                       minterp_o1(xm, sp.snlo_rv.data(), sp.rad.data())) / (2.0 * d);
                        double a_ro = (minterp_o1(xp, sp.snlo_roq.data(), sp.rad.data()) -
                                       minterp_o1(xm, sp.snlo_roq.data(), sp.rad.data())) / (2.0 * d);

                        auto eval_ro_snlo = [&](double x) {
                            return -minterp_o1(x, sp.m2_ro.data(), sp.rad.data()) +
                                   2.0 * d * minterp_o1(x, sp.m1_ro.data(), sp.rad.data()) -
                                   d * d * minterp_o1(x, sp.m0_ro.data(), sp.rad.data());
                        };
                        auto eval_rv_snlo = [&](double x) {
                            return -minterp_o1(x, sp.m2_rv.data(), sp.rad.data()) +
                                   2.0 * d * minterp_o1(x, sp.m1_rv.data(), sp.rad.data()) -
                                   d * d * minterp_o1(x, sp.m0_rv.data(), sp.rad.data());
                        };

                        double q_ro = (eval_ro_snlo(xp) - eval_ro_snlo(xm)) / (2.0 * d);
                        double xv_ro = minterp_o1(rmd, sp.m1_ro.data(), sp.rad.data());
                        lg[w] += (xv_ro + 0.5 * q_ro) + 0.5 * (a_ro * rj) * rj;

                        double a_b = (eval_rv_snlo(xp) - eval_rv_snlo(xm)) / (2.0 * d);
                        double xv_rv = minterp_o1(rmd, sp.xi_rv_r.data(), sp.rad.data());
                        lb[w] += (xv_rv + 0.5 * a_b + 0.5 * a_rv * rj * rj) * (4.0 * PI);
                    }
                }
            }
        }
        #pragma omp critical
        {
            for (int w = 0; w < 7; ++w) {
                beta_st[w] += lb[w];
                gamma_st[w] += lg[w];
            }
        }
    }

    double vint_os = dinterp(r_st, beta_st, 7, rs_os);
    double charge_os = dinterp(r_st, gamma_st, 7, rs_os);

    double volume = rs_os * rs_os * rs_os;
    double vcon_acc = vint_os;
    double rocon_acc = charge_os;
    for (int c = 0; c < n_centers; ++c) {
        double mult = static_cast<double>(proto_members[c].size());
        double rsc3 = rs_mt[c] * rs_mt[c] * rs_mt[c];
        volume -= mult * rsc3;
        vcon_acc -= mult * vint_c[c];
        rocon_acc -= mult * charge_c[c];
    }
    volume *= (4.0 / 3.0) * PI;
    double vcon_raw = vcon_acc / volume;
    double rocon = rocon_acc / volume;
    double vcons = vcon_raw - 6.0 * exfac0 * std::cbrt(3.0 * rocon / (8.0 * PI));
    double rhoint = rocon;
    if (cfg.vinput_flag && cfg.rs0 > 0.0) {
        double rh0 = 3.0 / (4.0 * PI * cfg.rs0 * cfg.rs0 * cfg.rs0);
        vcons = cfg.vc0 - 6.0 * exfac0 * std::cbrt(3.0 * rh0 / (8.0 * PI));
        rhoint = rh0;
    }

    double eftr = 0.0;
    if (irho == 0) {
        eftr = vcons * 0.5;
    } else {
        double fmkf = std::cbrt(3.0 * PI * PI * rhoint);
        eftr = vcons + fmkf * (fmkf - 2.16 / PI);
    }
    if (cfg.eftri != 0.0) eftr = cfg.eftri;

    // Precompute rs(k, e) per unique potential environment for vxc and rsint
    std::vector<int> env_kmax_max(n_envs, 0);
    for (int c = 0; c < n_centers; ++c) {
        int e = center_env[c];
        if (kmax_hs[c] > env_kmax_max[e]) env_kmax_max[e] = kmax_hs[c];
    }
    std::vector<double> rs_vxc_env;
    double rs_min = 1e30, rs_max = 0.0;
    double rsint = std::cbrt(3.0 / (4.0 * PI * rhoint));
    if (irho != 0) {
        rs_vxc_env.resize(static_cast<size_t>(n_envs) * 441, 0.0);
        #pragma omp parallel for schedule(dynamic, 16) reduction(min:rs_min) reduction(max:rs_max)
        for (int e = 0; e < n_envs; ++e) {
            const auto &sp = species[env_sp[e]];
            const double *rt = rototl_env.data() + static_cast<size_t>(e) * 441;
            double *rsv = rs_vxc_env.data() + static_cast<size_t>(e) * 441;
            int km = env_kmax_max[e];
            for (int k = 1; k <= km; ++k) {
                double rj = sp.rad[k];
                double val = std::cbrt((3.0 * rj * rj) / rt[k]);
                rsv[k] = val;
                if (val < rs_min) rs_min = val;
                if (val > rs_max) rs_max = val;
            }
        }
        rs_min = std::max(rs_min, 1.0e-12);
    }

    // Step 7: Build Log-Linear mesh (llmesh) & absorber core wavefunction (corewf)
    const auto t_llmesh0 = prof_now();
    constexpr double llm_alpha = 0.5;
    constexpr double llm_beta = 1.0;
    std::vector<int> kmx_ll(n_centers);
    std::vector<int> kplx_ll(n_centers);
    std::vector<double> hx_ll(n_centers);

    int rx_stride = 0;
    for (int c = 0; c < n_centers; ++c) {
        double zat = static_cast<double>(center_z[c]);
        double x0 = (zat == 0.0) ? 9.0 : (9.0 + std::log(zat));
        double rkmx = species[center_sp[c]].rad[kmax_hs[c]];
        double dpas = std::min(0.02, 0.1 / rkmx);
        double xmax = llm_alpha * rs_mt[c] + llm_beta * std::log(rs_mt[c]);
        int km = static_cast<int>(std::llround((xmax + x0 + dpas) / dpas));
        kmx_ll[c] = km;
        kplx_ll[c] = km - 4;  // 0-based index of RS in rx (Fortran KMX - 3 - 1)
        double rho_1 = -llm_beta * x0;
        double rho_kp = llm_alpha * rs_mt[c] + llm_beta * std::log(rs_mt[c]);
        hx_ll[c] = (rho_kp - rho_1) / static_cast<double>(km - 4);
        if (km > rx_stride) rx_stride = km;
    }

    // Step 8: Determine lmax(ie, c) and allocate outputs across energies
    std::vector<int> lmax_ie_ia(kxe * n_centers, 0);
    int max_lmax = 0;
    for (int ie = 0; ie < kxe; ++ie) {
        double ee = e_ryd[ie];
        double esafe = (ee == 0.0) ? 1.0e-8 : ee;
        for (int c = 0; c < n_centers; ++c) {
            int lm = cfg.lmaxt;
            if (cfg.lmax_mode == 1) {
                lm = static_cast<int>(std::llround(rs_mt[c] * std::sqrt(std::max(0.0, cfg.emax)))) + 2;
            } else if (cfg.lmax_mode == 2) {
                lm = static_cast<int>(std::llround(rs_mt[c] * std::sqrt(std::max(0.0, esafe)))) + 2;
            }
            if (lm < 0) lm = 0;
            lmax_ie_ia[ie * n_centers + c] = lm;
            if (lm > max_lmax) max_lmax = lm;
        }
    }
    const int l_stride = max_lmax + 1;

    std::vector<std::complex<double>> xe_arr(kxe);
    std::vector<double> ev_re_arr(kxe);
    std::vector<std::complex<double>> tmat_p(static_cast<size_t>(kxe) * n_centers * l_stride, {0.0, 0.0});
    std::vector<std::complex<double>> tmat_a(
        (rel_mode == 2) ? static_cast<size_t>(kxe) * n_centers * l_stride : 1, {0.0, 0.0});
    std::vector<RadialResult> rad_results(kxe);

    // Optional fast spline mode (direct GAUSS eps=1e-3 is default for exact <1e-13 parity)
    const bool use_hl_spline = env_is_true("MSSPEC_PHAGEN_HL_SPLINE");
    const bool need_abs_pot = (cfg.calctype == "xpd" || cfg.calctype == "xas");

    auto compute_rpix_abs = [&](const double *rx_abs) -> std::vector<std::complex<double>> {
        std::vector<std::complex<double>> rpix_out;
        if (!need_abs_pot) return rpix_out;
        int kmx0 = kmx_ll[0];
        std::vector<double> cwfx(kmx0, 0.0);
        double es_core = 0.0;
        if (cfg.atoms[0].z > 0 && ihole > 0) {
            int zabs = cfg.atoms[0].z;
            bool cached_cwfx = false;
            {
                std::lock_guard<std::mutex> lk(g_corewf_cache_mutex);
                for (const auto &entry : g_corewf_cache) {
                    if (entry.zabs == zabs && entry.ihole == ihole && entry.kmx0 == kmx0 &&
                        std::memcmp(entry.rx.data(), rx_abs,
                                    static_cast<size_t>(kmx0) * sizeof(double)) == 0) {
                        cwfx = entry.cwfx;
                        cached_cwfx = true;
                        break;
                    }
                }
            }
            if (!cached_cwfx) {
                phagen_f_corewf_(&zabs, &ihole, &kmx0, const_cast<double *>(rx_abs), cwfx.data(), &es_core);
                std::lock_guard<std::mutex> lk(g_corewf_cache_mutex);
                bool dup = false;
                for (const auto &entry : g_corewf_cache) {
                    if (entry.zabs == zabs && entry.ihole == ihole && entry.kmx0 == kmx0 &&
                        std::memcmp(entry.rx.data(), rx_abs,
                                    static_cast<size_t>(kmx0) * sizeof(double)) == 0) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) {
                    if (g_corewf_cache.size() >= 64) {
                        g_corewf_cache.erase(g_corewf_cache.begin());
                    }
                    CoreWfCacheEntry entry;
                    entry.zabs = zabs;
                    entry.ihole = ihole;
                    entry.kmx0 = kmx0;
                    entry.rx.assign(rx_abs, rx_abs + kmx0);
                    entry.cwfx = cwfx;
                    g_corewf_cache.push_back(std::move(entry));
                }
            }
        }
        std::vector<std::complex<double>> ridx(kmx0);
        rpix_out.resize(kmx0);
        for (int k = 0; k < kmx0; ++k) {
            double rk = rx_abs[k];
            rpix_out[k] = std::complex<double>(cwfx[k], 0.0);
            ridx[k] = rpix_out[k] * rpix_out[k] * rk / (llm_alpha * rk + llm_beta);
        }
        std::complex<double> dx_norm(0.0, 0.0);
        defint0_c(ridx.data(), hx_ll[0], kmx0, dx_norm);
        double fnisx = std::sqrt(std::max(1.0e-30, dx_norm.real()));
        for (int k = 0; k < kmx0; ++k) {
            double rk = rx_abs[k];
            rpix_out[k] = (rk * rk) * rpix_out[k] / fnisx;
        }
        return rpix_out;
    };

    auto run_rad_energy = [&](int ie, const double *rx, const std::vector<std::complex<double>> &rpix,
                              const std::complex<double> *v_ptr, const std::complex<double> *b_ptr,
                              const std::complex<double> *vso_ptr) {
        using cd = std::complex<double>;
        double esafe = (e_ryd[ie] == 0.0) ? 1.0e-8 : e_ryd[ie];
        cd xe = xe_arr[ie];
        int kmx = kmx_ll[0];
        int kplx = kplx_ll[0];
        double h = hx_ll[0];
        double rs = rs_mt[0];
        int lm_abs = lmax_ie_ia[ie * n_centers + 0];
        int lmax_rad = std::min(5, lm_abs);
        int n_wf = std::max(lmax_rad + 1, 1);
        int ml = std::max(3, lm_abs + 1);

        std::vector<cd> sbf(ml), dsbf(ml), shf(ml), dshf(ml);
        cd arg_rs = xe * rs;
        csbf(arg_rs, xe, ml, sbf.data(), dsbf.data());
        cshf2(arg_rs, xe, ml, shf.data(), dshf.data());

        int kpp = kmx - 2;
        std::vector<cd> sbfx(ml), dsbfx(ml), shfx(ml), dshfx(ml);
        cd arg_p = xe * rx[kpp - 1];
        cd arg1_p = xe * rx[kpp - 2];
        cshf2(arg_p, xe, ml, sbfx.data(), dsbfx.data());
        cshf2(arg1_p, xe, ml, shfx.data(), dshfx.data());

        std::vector<cd> wf_p(NPSS * 2 * kmx, cd(0.0, 0.0));
        std::vector<cd> wf_a((rel_mode == 2) ? (NPSS * 2 * kmx) : 1, cd(0.0, 0.0));
        std::vector<cd> ramf_p(NPSS, cd(1.0, 0.0)), ramf_a(NPSS, cd(1.0, 0.0));
        std::vector<cd> bd_const;
        const double zfsc2 = (FSC * static_cast<double>(center_z[0])) *
                             (FSC * static_cast<double>(center_z[0]));

        if (rel_mode == 0) {
            bd_const.assign(kmx, cd(FSCS4, 0.0));
            const cd *vx = v_ptr;
            for (int l = 0; l < n_wf; ++l) {
                cd stm;
                pgenll1m_full(l, esafe, h, kmx, kplx, rs, llm_alpha, llm_beta, xe,
                              rx, vx, bd_const.data(), static_cast<double>(l + 1),
                              sbf[l], dsbf[l], shf[l], dshf[l],
                              &wf_p[l * kmx], ramf_p[l], stm);
                cd pkmx = sbfx[l] * arg_p / PI;
                cd pkmx1 = shfx[l] * arg1_p / PI;
                pgenll2(l, esafe, h, kpp, llm_alpha, llm_beta,
                        rx, vx, bd_const.data(), pkmx, pkmx1, &wf_p[(NPSS + l) * kmx]);
            }
        } else if (rel_mode == 1) {
            const cd *vxr = v_ptr;
            const cd *bx = b_ptr;
            for (int l = 0; l < n_wf; ++l) {
                cd stm;
                double expr = 0.5 + std::sqrt(static_cast<double>(l * (l + 1)) + 1.0 - zfsc2);
                pgenll1m_full(l, esafe, h, kmx, kplx, rs, llm_alpha, llm_beta, xe,
                              rx, vxr, bx, expr,
                              sbf[l], dsbf[l], shf[l], dshf[l],
                              &wf_p[l * kmx], ramf_p[l], stm);
                cd pkmx = sbfx[l] * arg_p / PI;
                cd pkmx1 = shfx[l] * arg1_p / PI;
                pgenll2(l, esafe, h, kpp, llm_alpha, llm_beta,
                        rx, vxr, bx, pkmx, pkmx1, &wf_p[(NPSS + l) * kmx]);
            }
        } else {
            const cd *vxr = v_ptr;
            const cd *bx = b_ptr;
            const cd *vxso = vso_ptr;
            std::vector<cd> vp(kmx), va(kmx);
            for (int l = 0; l < n_wf; ++l) {
                for (int i = 0; i < kmx; ++i) {
                    vp[i] = vxr[i] + static_cast<double>(l) * vxso[i];
                    va[i] = vxr[i] - static_cast<double>(l + 1) * vxso[i];
                }
                cd stm;
                double expr_p = 0.5 + std::sqrt(static_cast<double>((l + 1) * (l + 1)) - zfsc2);
                pgenll1m_full(l, esafe, h, kmx, kplx, rs, llm_alpha, llm_beta, xe,
                              rx, vp.data(), bx, expr_p,
                              sbf[l], dsbf[l], shf[l], dshf[l],
                              &wf_p[l * kmx], ramf_p[l], stm);
                cd pkmx = sbfx[l] * arg_p / PI;
                cd pkmx1 = shfx[l] * arg1_p / PI;
                pgenll2(l, esafe, h, kpp, llm_alpha, llm_beta,
                        rx, vp.data(), bx, pkmx, pkmx1, &wf_p[(NPSS + l) * kmx]);
                if (l >= 1) {
                    double expr_a = 0.5 + std::sqrt(static_cast<double>(l * l) - zfsc2);
                    pgenll1m_full(l, esafe, h, kmx, kplx, rs, llm_alpha, llm_beta, xe,
                                  rx, va.data(), bx, expr_a,
                                  sbf[l], dsbf[l], shf[l], dshf[l],
                                  &wf_a[l * kmx], ramf_a[l], stm);
                    pgenll2(l, esafe, h, kpp, llm_alpha, llm_beta,
                            rx, va.data(), bx, pkmx, pkmx1, &wf_a[(NPSS + l) * kmx]);
                }
            }
        }

        const int kx = kmx - 3;
        RadialResult rr;
        std::vector<cd> rpx_w(rpix.begin(), rpix.begin() + kx);
        std::vector<cd> rid(kx), cri(kx), cri1(kx);

        for (int i = 0; i < 2; ++i) {
            if (l0i == 0 && i == 0) continue;
            int np = l0i + (i == 0 ? -1 : 1);
            int mult_l = l0i - 1 + (i + 1);
            if (np + 1 >= NPSS || np > lmax_rad) continue;

            for (int k = 0; k < kx; ++k) {
                rid[k] = rpx_w[k] * wf_p[np * kmx + k] * rx[k] / (llm_alpha * rx[k] + llm_beta);
            }
            integrcm_c(rid.data(), h, kx, cri.data());
            rr.dmxx[i] = std::pow(cri[kx - 1] / ramf_p[np], 2) * static_cast<double>(mult_l);

            for (int k = 0; k < kx; ++k) {
                rid[k] = rpx_w[k] * wf_p[(NPSS + np) * kmx + k] * rx[k] / (llm_alpha * rx[k] + llm_beta);
            }
            integrcm_c(rid.data(), h, kx, cri1.data());
            for (int k = 0; k < kx; ++k) rid[k] *= cri[k];
            cd smx0(0.0, 0.0), smx1(0.0, 0.0);
            defint1_c(rid.data(), h, kx, smx0);
            int np_reg_col = (rel_mode == 2 && np > 0) ? (np - 1) : np;
            for (int k = 0; k < kx; ++k) {
                rid[k] = rpx_w[k] * wf_p[np_reg_col * kmx + k] * (cri1[kx - 1] - cri1[k]) *
                         rx[k] / (llm_alpha * rx[k] + llm_beta);
            }
            defint1_c(rid.data(), h, kx, smx1);
            rr.dmxx1[i] = (smx0 + smx1) * static_cast<double>(mult_l) / ramf_p[np];

            if (rel_mode == 2 && np >= 1) {
                for (int k = 0; k < kx; ++k) {
                    rid[k] = rpx_w[k] * wf_a[np * kmx + k] * rx[k] / (llm_alpha * rx[k] + llm_beta);
                }
                integrcm_c(rid.data(), h, kx, cri.data());
                rr.dmxxa[i] = std::pow(cri[kx - 1] / ramf_a[np], 2) * static_cast<double>(mult_l);
                for (int k = 0; k < kx; ++k) {
                    rid[k] = rpx_w[k] * wf_a[(NPSS + np) * kmx + k] * rx[k] / (llm_alpha * rx[k] + llm_beta);
                }
                integrcm_c(rid.data(), h, kx, cri1.data());
                for (int k = 0; k < kx; ++k) rid[k] *= cri[k];
                cd dx(0.0, 0.0), dx1(0.0, 0.0);
                defint1_c(rid.data(), h, kx, dx);
                for (int k = 0; k < kx; ++k) {
                    rid[k] = rpx_w[k] * wf_a[np * kmx + k] * (cri1[kx - 1] - cri1[k]) *
                             rx[k] / (llm_alpha * rx[k] + llm_beta);
                }
                defint1_c(rid.data(), h, kx, dx1);
                rr.dmxxa1[i] = (dx + dx1) * static_cast<double>(mult_l) / ramf_a[np];
            }
        }

        if (l0i <= lmax_rad && l0i < NPSS) {
            int np = l0i;
            for (int k = 0; k < kx; ++k) {
                rid[k] = rpx_w[k] * wf_p[np * kmx + k] / (llm_alpha * rx[k] + llm_beta);
            }
            integrcm_c(rid.data(), h, kx, cri.data());
            rr.mdxx = std::pow(cri[kx - 1] / ramf_p[np], 2);
            for (int k = 0; k < kx; ++k) {
                rid[k] = rpx_w[k] * wf_p[(NPSS + np) * kmx + k] / (llm_alpha * rx[k] + llm_beta);
            }
            integrcm_c(rid.data(), h, kx, cri1.data());
            for (int k = 0; k < kx; ++k) rid[k] *= cri[k];
            cd smx0(0.0, 0.0), smx1(0.0, 0.0);
            defint1_c(rid.data(), h, kx, smx0);
            int np_reg_col = (rel_mode == 2 && np > 0) ? (np - 1) : np;
            for (int k = 0; k < kx; ++k) {
                rid[k] = rpx_w[k] * wf_p[np_reg_col * kmx + k] * (cri1[kx - 1] - cri1[k]) /
                         (llm_alpha * rx[k] + llm_beta);
            }
            defint1_c(rid.data(), h, kx, smx1);
            rr.mdxx1 = (smx0 + smx1) / ramf_p[np];

            if (rel_mode == 2 && np >= 1) {
                for (int k = 0; k < kx; ++k) {
                    rid[k] = rpx_w[k] * wf_a[np * kmx + k] / (llm_alpha * rx[k] + llm_beta);
                }
                integrcm_c(rid.data(), h, kx, cri.data());
                rr.mdxxa = std::pow(cri[kx - 1] / ramf_a[np], 2);
                for (int k = 0; k < kx; ++k) {
                    rid[k] = rpx_w[k] * wf_a[(NPSS + np) * kmx + k] / (llm_alpha * rx[k] + llm_beta);
                }
                integrcm_c(rid.data(), h, kx, cri1.data());
                for (int k = 0; k < kx; ++k) rid[k] *= cri[k];
                cd dx(0.0, 0.0), dx1(0.0, 0.0);
                defint1_c(rid.data(), h, kx, dx);
                for (int k = 0; k < kx; ++k) {
                    rid[k] = rpx_w[k] * wf_a[np * kmx + k] * (cri1[kx - 1] - cri1[k]) /
                             (llm_alpha * rx[k] + llm_beta);
                }
                defint1_c(rid.data(), h, kx, dx1);
                rr.mdxxa1 = (dx + dx1) / ramf_a[np];
            }
        }

        for (int k = 0; k < kx; ++k) rpx_w[k] *= rx[k];
        for (int m = 0, step = -2; m < 3; ++m, step += 2) {
            int np = l0i + step;
            if (np < 0 || np > lmax_rad || np >= NPSS) continue;
            for (int k = 0; k < kx; ++k) {
                rid[k] = rpx_w[k] * wf_p[np * kmx + k] * rx[k] / (llm_alpha * rx[k] + llm_beta);
            }
            integrcm_c(rid.data(), h, kx, cri.data());
            rr.qmxx[m] = std::pow(cri[kx - 1] / ramf_p[np], 2);

            for (int k = 0; k < kx; ++k) {
                rid[k] = rpx_w[k] * wf_p[(NPSS + np) * kmx + k] * rx[k] / (llm_alpha * rx[k] + llm_beta);
            }
            integrcm_c(rid.data(), h, kx, cri1.data());
            for (int k = 0; k < kx; ++k) rid[k] *= cri[k];
            cd smx0(0.0, 0.0), smx1(0.0, 0.0);
            defint1_c(rid.data(), h, kx, smx0);
            int np_reg_col = (rel_mode == 2 && np > 0) ? (np - 1) : np;
            for (int k = 0; k < kx; ++k) {
                rid[k] = rpx_w[k] * wf_p[np_reg_col * kmx + k] * (cri1[kx - 1] - cri1[k]) *
                         rx[k] / (llm_alpha * rx[k] + llm_beta);
            }
            defint1_c(rid.data(), h, kx, smx1);
            rr.qmxx1[m] = (smx0 + smx1) / ramf_p[np];

            if (rel_mode == 2 && np >= 1) {
                for (int k = 0; k < kx; ++k) {
                    rid[k] = rpx_w[k] * wf_a[np * kmx + k] * rx[k] / (llm_alpha * rx[k] + llm_beta);
                }
                integrcm_c(rid.data(), h, kx, cri.data());
                rr.qmxxa[m] = std::pow(cri[kx - 1] / ramf_a[np], 2);
                for (int k = 0; k < kx; ++k) {
                    rid[k] = rpx_w[k] * wf_a[(NPSS + np) * kmx + k] * rx[k] / (llm_alpha * rx[k] + llm_beta);
                }
                integrcm_c(rid.data(), h, kx, cri1.data());
                for (int k = 0; k < kx; ++k) rid[k] *= cri[k];
                cd dx(0.0, 0.0), dx1(0.0, 0.0);
                defint1_c(rid.data(), h, kx, dx);
                for (int k = 0; k < kx; ++k) {
                    rid[k] = rpx_w[k] * wf_a[np * kmx + k] * (cri1[kx - 1] - cri1[k]) *
                             rx[k] / (llm_alpha * rx[k] + llm_beta);
                }
                defint1_c(rid.data(), h, kx, dx1);
                rr.qmxxa1[m] = (dx + dx1) * static_cast<double>(1) / ramf_a[np];
            }
        }

        if (cfg.version == "2.0") {
            for (int k = 0; k < kx; ++k) rpx_w[k] *= rx[k];
            for (int m = 0, step = -3; m < 4; ++m, step += 2) {
                int np = l0i + step;
                if (np < 0 || np > lmax_rad || np >= NPSS) continue;
                for (int k = 0; k < kx; ++k) {
                    rid[k] = rpx_w[k] * wf_p[np * kmx + k] * rx[k] / (llm_alpha * rx[k] + llm_beta);
                }
                integrcm_c(rid.data(), h, kx, cri.data());
                rr.omxx[m] = std::pow(cri[kx - 1] / ramf_p[np], 2);
                for (int k = 0; k < kx; ++k) {
                    rid[k] = rpx_w[k] * wf_p[(NPSS + np) * kmx + k] * rx[k] / (llm_alpha * rx[k] + llm_beta);
                }
                integrcm_c(rid.data(), h, kx, cri1.data());
                for (int k = 0; k < kx; ++k) rid[k] *= cri[k];
                cd smx0(0.0, 0.0), smx1(0.0, 0.0);
                defint1_c(rid.data(), h, kx, smx0);
                int np_reg_col = (rel_mode == 2 && np > 0) ? (np - 1) : np;
                for (int k = 0; k < kx; ++k) {
                    rid[k] = rpx_w[k] * wf_p[np_reg_col * kmx + k] * (cri1[kx - 1] - cri1[k]) *
                             rx[k] / (llm_alpha * rx[k] + llm_beta);
                }
                defint1_c(rid.data(), h, kx, smx1);
                rr.omxx1[m] = (smx0 + smx1) / ramf_p[np];

                if (rel_mode == 2 && np >= 1) {
                    for (int k = 0; k < kx; ++k) {
                        rid[k] = rpx_w[k] * wf_a[np * kmx + k] * rx[k] / (llm_alpha * rx[k] + llm_beta);
                    }
                    integrcm_c(rid.data(), h, kx, cri.data());
                    rr.omxxa[m] = std::pow(cri[kx - 1] / ramf_a[np], 2);
                    for (int k = 0; k < kx; ++k) {
                        rid[k] = rpx_w[k] * wf_a[(NPSS + np) * kmx + k] * rx[k] / (llm_alpha * rx[k] + llm_beta);
                    }
                    integrcm_c(rid.data(), h, kx, cri1.data());
                    for (int k = 0; k < kx; ++k) rid[k] *= cri[k];
                    cd dx(0.0, 0.0), dx1(0.0, 0.0);
                    defint1_c(rid.data(), h, kx, dx);
                    for (int k = 0; k < kx; ++k) {
                        rid[k] = rpx_w[k] * wf_a[np * kmx + k] * (cri1[kx - 1] - cri1[k]) *
                                 rx[k] / (llm_alpha * rx[k] + llm_beta);
                    }
                    defint1_c(rid.data(), h, kx, dx1);
                    rr.omxxa1[m] = (dx + dx1) / ramf_a[np];
                }
            }
            for (int k = 0; k < kx; ++k) rpx_w[k] /= (rx[k] * rx[k]);
        } else {
            for (int k = 0; k < kx; ++k) rpx_w[k] /= rx[k];
        }

        if (cfg.calctype == "xas") {
            for (int i = 0; i < 2; ++i) {
                if (l0i == 0 && i == 0) continue;
                int npd = l0i + (i == 0 ? -1 : 1);
                if (npd > lmax_rad || npd >= NPSS) continue;
                for (int m = 0, j = -2; m < 3; ++m, j += 2) {
                    int npq = l0i + j;
                    if (npq <= 0 || npq > lmax_rad || npq >= NPSS) continue;
                    for (int k = 0; k < kx; ++k) {
                        rid[k] = rpx_w[k] * wf_p[npq * kmx + k] * rx[k] * rx[k] /
                                 (llm_alpha * rx[k] + llm_beta) / ramf_p[npq];
                    }
                    integrcm_c(rid.data(), h, kx, cri.data());
                    for (int k = 0; k < kx; ++k) {
                        rid[k] = rpx_w[k] * wf_p[(NPSS + npd) * kmx + k] * rx[k] /
                                 (llm_alpha * rx[k] + llm_beta);
                    }
                    integrcm_c(rid.data(), h, kx, cri1.data());
                    for (int k = 0; k < kx; ++k) rid[k] *= cri[k];
                    cd smx0(0.0, 0.0), smx1(0.0, 0.0);
                    defint1_c(rid.data(), h, kx, smx0);

                    for (int k = 0; k < kx; ++k) {
                        rid[k] = rpx_w[k] * wf_p[(NPSS + npq) * kmx + k] * rx[k] * rx[k] /
                                 (llm_alpha * rx[k] + llm_beta);
                    }
                    integrcm_c(rid.data(), h, kx, cri1.data());
                    for (int k = 0; k < kx; ++k) {
                        rid[k] = rpx_w[k] * wf_p[npd * kmx + k] * (cri1[kx - 1] - cri1[k]) *
                                 rx[k] / (llm_alpha * rx[k] + llm_beta) / ramf_p[npd];
                    }
                    defint1_c(rid.data(), h, kx, smx1);
                    rr.dqxx1[i][m] = smx0 + smx1;
                }
            }
        }

        rad_results[ie] = rr;
    };

    double ms_vxc = 0.0, ms_vrel = 0.0, ms_cont = 0.0, ms_rad = 0.0;
    auto t_llmesh1 = prof_now();
    bool fused_gpu_ok = false;
    bool hybrid_cont_ok = false;

    if (allow_gpu && backend_req_mode == 2 && !use_hl_spline) {
        const auto tf0 = prof_now();
        const int kmx0 = kmx_ll[0];
        std::vector<double> abs_rx(need_abs_pot ? kmx0 : 0);
        std::vector<std::complex<double>> abs_v(need_abs_pot ? static_cast<size_t>(kxe) * kmx0 : 0);
        std::vector<std::complex<double>> abs_bx((need_abs_pot && rel_mode >= 1) ? static_cast<size_t>(kxe) * kmx0 : 0);
        std::vector<std::complex<double>> abs_vxso((need_abs_pot && rel_mode == 2) ? static_cast<size_t>(kxe) * kmx0 : 0);

        int rc = phagen_gpu_vxc_llmesh_vrel_continuum(
            rel_mode, n_species, sp_rad_flat.data(), n_envs,
            env_sp.data(), env_z.data(), env_kmax_max.data(),
            vcoul_env.data(), (irho != 0) ? rs_vxc_env.data() : nullptr,
            irho, imvhl, nedhlp, cfg.gamma, vcons, eftr, rsint,
            n_centers, center_sp.data(), center_env.data(), center_z.data(),
            kmax_hs.data(), rs_mt.data(), kmx_ll.data(), kplx_ll.data(),
            hx_ll.data(), rx_stride, llm_alpha, llm_beta,
            kxe, e_ryd.data(), lmax_ie_ia.data(), max_lmax,
            need_abs_pot ? 1 : 0,
            ev_re_arr.data(), reinterpret_cast<double *>(xe_arr.data()),
            reinterpret_cast<double *>(tmat_p.data()),
            (rel_mode == 2) ? reinterpret_cast<double *>(tmat_a.data()) : nullptr,
            need_abs_pot ? abs_rx.data() : nullptr,
            need_abs_pot ? reinterpret_cast<double *>(abs_v.data()) : nullptr,
            (need_abs_pot && rel_mode >= 1) ? reinterpret_cast<double *>(abs_bx.data()) : nullptr,
            (need_abs_pot && rel_mode == 2) ? reinterpret_cast<double *>(abs_vxso.data()) : nullptr,
            gpu_vram_limit_bytes, precision_mode);
        if (rc == 0) {
            fused_gpu_ok = true;
            g_last_phagen_stats.cont_gpu_units.fetch_add(kxe * n_centers, std::memory_order_relaxed);
            ms_cont = prof_ms(tf0, prof_now());
            if (need_abs_pot) {
                const auto tr0 = prof_now();
                std::vector<std::complex<double>> rpix = compute_rpix_abs(abs_rx.data());
                #pragma omp parallel for schedule(dynamic, 1)
                for (int ie = 0; ie < kxe; ++ie) {
                    const size_t off = static_cast<size_t>(ie) * kmx0;
                    run_rad_energy(
                        ie, abs_rx.data(), rpix,
                        abs_v.data() + off,
                        (rel_mode >= 1) ? (abs_bx.data() + off) : nullptr,
                        (rel_mode == 2) ? (abs_vxso.data() + off) : nullptr);
                }
                ms_rad = prof_ms(tr0, prof_now());
            }
        }
    }

    if (!fused_gpu_ok) {
    std::vector<double> rx_all(static_cast<size_t>(n_centers) * rx_stride, 0.0);
    #pragma omp parallel for schedule(dynamic, 4)
    for (int c = 0; c < n_centers; ++c) {
        double zat = static_cast<double>(center_z[c]);
        double x0 = (zat == 0.0) ? 9.0 : (9.0 + std::log(zat));
        double rho_1 = -llm_beta * x0;
        double r_sub = rs_mt[c];
        int km = kmx_ll[c];
        int kp = kplx_ll[c];
        double rho_kp = llm_alpha * r_sub + llm_beta * std::log(r_sub);
        double drho = hx_ll[c];

        double *rx = rx_all.data() + static_cast<size_t>(c) * rx_stride;
        rx[kp] = r_sub;
        double rn = (rho_kp - llm_beta * std::log(r_sub)) / llm_alpha;
        for (int i = kp - 1; i >= 0; --i) {
            double rho_i = rho_1 + static_cast<double>(i) * drho;
            int k_it = 0;
            while (true) {
                double eps = (llm_alpha * rn + llm_beta * std::log(rn) - rho_i) /
                             (llm_alpha * rn + llm_beta);
                rn = rn * (1.0 - eps);
                if (rn < 0.0) {
                    rn = rx[i + 1] * std::pow(0.1, k_it);
                    ++k_it;
                }
                if (std::abs(eps) <= 1.0e-6) break;
            }
            rx[i] = rn;
        }
        rn = (rho_kp - llm_beta * std::log(r_sub)) / llm_alpha;
        for (int i = kp + 1; i < km; ++i) {
            double rho_i = rho_1 + static_cast<double>(i) * drho;
            int k_it = 0;
            while (true) {
                double eps = (llm_alpha * rn + llm_beta * std::log(rn) - rho_i) /
                             (llm_alpha * rn + llm_beta);
                rn = rn * (1.0 - eps);
                if (rn < 0.0) {
                    rn = rx[i - 1] * std::pow(10.0, k_it);
                    ++k_it;
                }
                if (std::abs(eps) <= 1.0e-6) break;
            }
            rx[i] = rn;
        }
    }

    // Absorber normalized core wavefunction rpix(k) = rx(k)^2 * cwfx(k) / fnisx
    std::vector<std::complex<double>> rpix = compute_rpix_abs(rx_all.data());
    // Precompute VREL quadratic interpolation index ip1 once per (center, i) via monotonic jlo walk
    const size_t per_e_elems = static_cast<size_t>(n_centers) * rx_stride;
    std::vector<uint16_t> vrel_ip1(per_e_elems, 0);
    #pragma omp parallel for schedule(dynamic, 4)
    for (int c = 0; c < n_centers; ++c) {
        const SpeciesData &sp = species[center_sp[c]];
        const int km = kmax_hs[c];
        const double *rx = rx_all.data() + static_cast<size_t>(c) * rx_stride;
        const int kmx = kmx_ll[c];
        uint16_t *dst_ip1 = vrel_ip1.data() + static_cast<size_t>(c) * rx_stride;
        int jlo = 0;
        for (int i = 0; i < kmx; ++i) {
            double rxi = rx[i];
            while (jlo < km - 1 && sp.rad[jlo + 1] <= rxi) ++jlo;
            int ip1 = jlo;
            if (ip1 < 0) ip1 = 0;
            if (ip1 > km - 2) ip1 = km - 2;
            dst_ip1[i] = static_cast<uint16_t>(ip1);
        }
    }

    // Identify first reference environment per species for core rs(k) deduplication
    std::vector<int> sp_ref_env(n_species, -1);
    for (int e = 0; e < n_envs; ++e) {
        if (sp_ref_env[env_sp[e]] < 0) sp_ref_env[env_sp[e]] = e;
    }

    if (allow_gpu && backend_req_mode == 3 && !use_hl_spline && (kxe >= 2 || n_envs >= 2)) {
        const auto th0 = prof_now();
        std::vector<std::vector<int>> env_centers(n_envs);
        for (int c = 0; c < n_centers; ++c) {
            env_centers[center_env[c]].push_back(c);
        }

        std::vector<double> eken_all(kxe);
        for (int ie = 0; ie < kxe; ++ie) {
            double e_val = e_ryd[ie];
            double eken = e_val - eftr;
            eken_all[ie] = eken;
            double re_int = 0.0, im_int = 0.0;
            if (irho != 0) {
                eval_hl_real(rsint, eken, nedhlp, re_int);
                if (imvhl != 0) im_int = eval_hl_imag(rsint, eken);
            }
            std::complex<double> vcon_e(vcons + re_int, im_int + cfg.gamma);
            std::complex<double> ev_e = std::complex<double>(e_val, 0.0) - vcon_e;
            ev_re_arr[ie] = ev_e.real();
            xe_arr[ie] = std::sqrt(ev_e);
        }

        const bool h_vxc_fp32 = (precision_mode == PHAGEN_PRECISION_SINGLE) ||
                                (precision_mode == PHAGEN_PRECISION_MIXED &&
                                 static_cast<size_t>(kxe) * n_envs > 16);
        const bool h_guard_vxc = (precision_mode != PHAGEN_PRECISION_SINGLE);
        const bool h_pipe_fp32 = (precision_mode == PHAGEN_PRECISION_SINGLE);
        const bool h_use_cheb = (precision_mode != PHAGEN_PRECISION_SINGLE) && (irho != 0) &&
                                (nedhlp == 0) && (phagen_vxc_cheb_should_use(n_envs) != 0);

        std::vector<HlChebTable> cheb_all(h_use_cheb ? kxe : 0);
        if (h_use_cheb) {
            for (int ie = 0; ie < kxe; ++ie) {
                cheb_all[ie].build(eken_all[ie]);
            }
        }

        std::vector<double> ref_vxc_re, ref_vxc_im;
        if (irho != 0) {
            ref_vxc_re.assign(static_cast<size_t>(kxe) * n_species * 441, 0.0);
            ref_vxc_im.assign(static_cast<size_t>(kxe) * n_species * 441, 0.0);
            const int n_ref_tasks = kxe * n_species;
            #pragma omp parallel for schedule(dynamic, 1) if (n_ref_tasks > 1)
            for (int st = 0; st < n_ref_tasks; ++st) {
                int ie = st / n_species;
                int s = st % n_species;
                int ref_e = sp_ref_env[s];
                if (ref_e < 0) continue;
                double eken = eken_all[ie];
                int km = env_kmax_max[ref_e];
                const double *rsv = rs_vxc_env.data() + static_cast<size_t>(ref_e) * 441;
                double *dst_re = ref_vxc_re.data() + (static_cast<size_t>(ie) * n_species + s) * 441;
                double *dst_im = ref_vxc_im.data() + (static_cast<size_t>(ie) * n_species + s) * 441;
                #pragma omp parallel for schedule(static) if (n_ref_tasks == 1 && km >= 128)
                for (int k = 1; k <= km; ++k) {
                    double re_xc = 0.0;
                    if (h_pipe_fp32) {
                        eval_hl_real32_scalar(rsv[k], eken, nedhlp, re_xc, false);
                        dst_re[k] = re_xc;
                        if (imvhl != 0) dst_im[k] = eval_hl_imag32(rsv[k], eken);
                    } else {
                        eval_hl_real(rsv[k], eken, nedhlp, re_xc);
                        dst_re[k] = re_xc;
                        if (imvhl != 0) dst_im[k] = eval_hl_imag(rsv[k], eken);
                    }
                }
            }
        }

        struct CpuStageBScratch {
            std::vector<std::complex<double>> ztmp;
            std::vector<std::complex<double>> v_main, bx, vxso;
            ContCenterPrecomp pre64;
            ContCenterPrecompFp32 pre32;
            std::vector<std::complex<double>> sbf_dyn, dsbf_dyn, shf_dyn, dshf_dyn;
            explicit CpuStageBScratch(int stride)
                : ztmp(442), v_main(stride), bx(stride), vxso(stride) {}
        };

        auto solve_cpu_env_energy = [&](int ie, int e, CpuStageBScratch &scr) -> int {
            const auto &centers_in_e = env_centers[e];
            if (centers_in_e.empty()) return 0;

            const int s = env_sp[e];
            const SpeciesData &sp = species[s];
            const int km = env_kmax_max[e];
            const double eken = eken_all[ie];
            const double *vc = vcoul_env.data() + static_cast<size_t>(e) * 441;
            const double *rsv = (irho != 0) ? (rs_vxc_env.data() + static_cast<size_t>(e) * 441) : nullptr;
            const int ref_e = sp_ref_env[s];
            const double *rs_ref = (irho != 0 && ref_e >= 0) ? (rs_vxc_env.data() + static_cast<size_t>(ref_e) * 441) : nullptr;
            const double *re_ref = (irho != 0 && ref_e >= 0) ? (ref_vxc_re.data() + (static_cast<size_t>(ie) * n_species + s) * 441) : nullptr;
            const double *im_ref = (irho != 0 && ref_e >= 0) ? (ref_vxc_im.data() + (static_cast<size_t>(ie) * n_species + s) * 441) : nullptr;
            const int km_ref = (ref_e >= 0) ? env_kmax_max[ref_e] : 0;
            std::complex<double> *ztmp = scr.ztmp.data();

            ztmp[0] = std::complex<double>(2.0 * static_cast<double>(env_z[e]), 0.0);
            for (int k = 1; k <= km; ++k) {
                double vr = vc[k];
                double vi = cfg.gamma;
                if (irho != 0) {
                    double rsp = rsv[k];
                    double re_cheb = 0.0;
                    if (k <= km_ref && std::abs(rsp - rs_ref[k]) <= 1.0e-9 * rs_ref[k]) {
                        vr += re_ref[k];
                        if (imvhl != 0) vi += im_ref[k];
                    } else if (h_use_cheb && cheb_all[ie].eval(rsp, eken, re_cheb)) {
                        vr += re_cheb;
                        if (imvhl != 0) {
                            vi += h_vxc_fp32 ? eval_hl_imag32(rsp, eken) : eval_hl_imag(rsp, eken);
                        }
                    } else {
                        double re_xc = 0.0;
                        if (h_vxc_fp32) eval_hl_real32_scalar(rsp, eken, nedhlp, re_xc, h_guard_vxc);
                        else eval_hl_real(rsp, eken, nedhlp, re_xc);
                        vr += re_xc;
                        if (imvhl != 0) {
                            vi += h_vxc_fp32 ? eval_hl_imag32(rsp, eken) : eval_hl_imag(rsp, eken);
                        }
                    }
                }
                ztmp[k] = -std::complex<double>(vr, vi) * sp.rad[k];
            }

            const double e_val = e_ryd[ie];
            const double esafe = (e_val == 0.0) ? 1.0e-8 : e_val;
            const std::complex<double> xe = xe_arr[ie];
            int solved_cnt = 0;

            for (int c : centers_in_e) {
                const double *rx = rx_all.data() + static_cast<size_t>(c) * rx_stride;
                const uint16_t *ip1_arr = vrel_ip1.data() + static_cast<size_t>(c) * rx_stride;
                const int kmx = kmx_ll[c];

                if (h_pipe_fp32) {
                    constexpr float fscs4_f = static_cast<float>(FSCS4);
                    const float esafe_f = static_cast<float>(esafe);
                    for (int i = 0; i < kmx; ++i) {
                        const float rxi = static_cast<float>(rx[i]);
                        const int ip1 = ip1_arr[i];
                        const int ip2 = ip1 + 1;
                        const int ip3 = ip1 + 2;
                        std::complex<float> z1(static_cast<float>(ztmp[ip1].real()), static_cast<float>(ztmp[ip1].imag()));
                        std::complex<float> z2(static_cast<float>(ztmp[ip2].real()), static_cast<float>(ztmp[ip2].imag()));
                        std::complex<float> z3(static_cast<float>(ztmp[ip3].real()), static_cast<float>(ztmp[ip3].imag()));
                        std::complex<float> zx, dzx, d2zx;
                        cinterp_quad_f32(sp.rad_f[ip1], z1, sp.rad_f[ip2], z2, sp.rad_f[ip3], z3, rxi, zx, dzx, d2zx);
                        std::complex<float> vx_v = -zx / rxi;
                        if (rel_mode == 0) {
                            scr.v_main[i] = std::complex<double>(vx_v.real(), vx_v.imag());
                        } else {
                            std::complex<float> dfv = std::complex<float>(esafe_f, 0.0f) - vx_v;
                            std::complex<float> bx_v = fscs4_f / (1.0f + fscs4_f * dfv);
                            std::complex<float> dvx_v = -(dzx / rxi - zx / (rxi * rxi));
                            std::complex<float> vxr_v = vx_v - fscs4_f * (dfv * dfv) +
                                0.5f * bx_v * (-d2zx / rxi + 1.5f * bx_v * dvx_v * dvx_v);
                            scr.v_main[i] = std::complex<double>(vxr_v.real(), vxr_v.imag());
                            scr.bx[i] = std::complex<double>(bx_v.real(), bx_v.imag());
                            if (rel_mode == 2) {
                                std::complex<float> so_v = bx_v * dvx_v / rxi;
                                scr.vxso[i] = std::complex<double>(so_v.real(), so_v.imag());
                            }
                        }
                    }
                } else {
                    for (int i = 0; i < kmx; ++i) {
                        double rxi = rx[i];
                        int ip1 = ip1_arr[i];
                        int ip2 = ip1 + 1;
                        int ip3 = ip1 + 2;
                        std::complex<double> zx, dzx, d2zx;
                        cinterp_quad(sp.rad[ip1], ztmp[ip1], sp.rad[ip2], ztmp[ip2], sp.rad[ip3], ztmp[ip3],
                                     rxi, zx, dzx, d2zx);
                        std::complex<double> vx_v = -zx / rxi;
                        if (rel_mode == 0) {
                            scr.v_main[i] = vx_v;
                        } else {
                            std::complex<double> bx_v = FSCS4 / (1.0 + FSCS4 * (esafe - vx_v));
                            std::complex<double> dvx_v = -(dzx / rxi - zx / (rxi * rxi));
                            std::complex<double> vxr_v = vx_v - FSCS4 * (esafe - vx_v) * (esafe - vx_v) +
                                0.5 * bx_v * (-d2zx / rxi + 1.5 * bx_v * dvx_v * dvx_v);
                            scr.v_main[i] = vxr_v;
                            scr.bx[i] = bx_v;
                            if (rel_mode == 2) scr.vxso[i] = bx_v * dvx_v / rxi;
                        }
                    }
                }

                int lm = lmax_ie_ia[ie * n_centers + c];
                int ml = std::max(3, lm + 1);
                std::array<std::complex<double>, 64> sbf_st, dsbf_st, shf_st, dshf_st;
                std::complex<double> *sbf_p, *dsbf_p, *shf_p, *dshf_p;
                if (ml <= 64) {
                    sbf_p = sbf_st.data(); dsbf_p = dsbf_st.data();
                    shf_p = shf_st.data(); dshf_p = dshf_st.data();
                } else {
                    scr.sbf_dyn.resize(ml); scr.dsbf_dyn.resize(ml);
                    scr.shf_dyn.resize(ml); scr.dshf_dyn.resize(ml);
                    sbf_p = scr.sbf_dyn.data(); dsbf_p = scr.dsbf_dyn.data();
                    shf_p = scr.shf_dyn.data(); dshf_p = scr.dshf_dyn.data();
                }
                std::complex<double> arg = xe * rs_mt[c];
                csbf(arg, xe, ml, sbf_p, dsbf_p);
                cshf2(arg, xe, ml, shf_p, dshf_p);

                const int kplx = kplx_ll[c];
                const double h = hx_ll[c];
                const double rs = rs_mt[c];
                const double zfsc2 = (FSC * static_cast<double>(center_z[c])) *
                                     (FSC * static_cast<double>(center_z[c]));
                const size_t out_off = (static_cast<size_t>(ie) * n_centers + c) * l_stride;
                const std::complex<double> *b_ptr = (rel_mode != 0) ? scr.bx.data() : nullptr;
                const std::complex<double> *vso_ptr = (rel_mode == 2) ? scr.vxso.data() : nullptr;

                if (h_pipe_fp32) {
                    scr.pre32.prepare(esafe, h, kmx, kplx, rs, llm_alpha, llm_beta,
                                      rx, scr.v_main.data(), b_ptr, vso_ptr, rel_mode);
                    if (rel_mode == 0 || rel_mode == 1) {
                        int l = 0;
#if defined(__AVX2__) && defined(__FMA__)
                        for (; l + 7 <= lm; l += 8) {
                            float a_ll[8], expr_a[8], c_so[8]{};
                            for (int k = 0; k < 8; ++k) {
                                int lk = l + k;
                                a_ll[k] = static_cast<float>(lk) * static_cast<float>(lk + 1);
                                expr_a[k] = static_cast<float>((rel_mode == 0)
                                    ? static_cast<double>(lk + 1)
                                    : (0.5 + std::sqrt(static_cast<double>(lk * (lk + 1)) + 1.0 - zfsc2)));
                            }
                            std::complex<double> out8[8];
                            scr.pre32.solve_batch8(a_ll, expr_a, c_so, rel_mode,
                                                   sbf_p + l, dsbf_p + l, shf_p + l, dshf_p + l, out8);
                            for (int k = 0; k < 8; ++k) tmat_p[out_off + l + k] = out8[k];
                        }
#endif
                        for (; l <= lm; ++l) {
                            float a_ll = static_cast<float>(l) * static_cast<float>(l + 1);
                            float expr = static_cast<float>((rel_mode == 0)
                                ? static_cast<double>(l + 1)
                                : (0.5 + std::sqrt(static_cast<double>(l * (l + 1)) + 1.0 - zfsc2)));
                            tmat_p[out_off + l] = scr.pre32.solve_one(
                                a_ll, expr, 0.0f, rel_mode, sbf_p[l], dsbf_p[l], shf_p[l], dshf_p[l]);
                        }
                    } else {
                        for (int l = 0; l <= lm; ++l) {
                            float a_ll = static_cast<float>(l) * static_cast<float>(l + 1);
                            float expr_p = static_cast<float>(0.5 + std::sqrt(static_cast<double>((l + 1) * (l + 1)) - zfsc2));
                            tmat_p[out_off + l] = scr.pre32.solve_one(
                                a_ll, expr_p, static_cast<float>(l), 2,
                                sbf_p[l], dsbf_p[l], shf_p[l], dshf_p[l]);
                            if (l >= 1) {
                                float expr_a = static_cast<float>(0.5 + std::sqrt(static_cast<double>(l * l) - zfsc2));
                                tmat_a[out_off + l] = scr.pre32.solve_one(
                                    a_ll, expr_a, -static_cast<float>(l + 1), 2,
                                    sbf_p[l], dsbf_p[l], shf_p[l], dshf_p[l]);
                            }
                        }
                    }
                } else {
                    scr.pre64.prepare(esafe, h, kmx, kplx, rs, llm_alpha, llm_beta,
                                      rx, scr.v_main.data(), b_ptr, vso_ptr, rel_mode);
                    if (rel_mode == 0 || rel_mode == 1) {
                        int l = 0;
#if defined(__AVX2__) && defined(__FMA__)
                        for (; l + 3 <= lm; l += 4) {
                            double a_ll[4], expr_a[4], c_so[4] = {0.0, 0.0, 0.0, 0.0};
                            for (int k = 0; k < 4; ++k) {
                                int lk = l + k;
                                a_ll[k] = static_cast<double>(lk) * static_cast<double>(lk + 1);
                                expr_a[k] = (rel_mode == 0)
                                    ? static_cast<double>(lk + 1)
                                    : (0.5 + std::sqrt(static_cast<double>(lk * (lk + 1)) + 1.0 - zfsc2));
                            }
                            std::complex<double> out4[4];
                            scr.pre64.solve_batch4(a_ll, expr_a, c_so, rel_mode,
                                                   sbf_p + l, dsbf_p + l, shf_p + l, dshf_p + l, out4);
                            for (int k = 0; k < 4; ++k) tmat_p[out_off + l + k] = out4[k];
                        }
#endif
                        for (; l <= lm; ++l) {
                            double a_ll = static_cast<double>(l) * static_cast<double>(l + 1);
                            double expr = (rel_mode == 0)
                                ? static_cast<double>(l + 1)
                                : (0.5 + std::sqrt(static_cast<double>(l * (l + 1)) + 1.0 - zfsc2));
                            tmat_p[out_off + l] = scr.pre64.solve_one(
                                a_ll, expr, 0.0, rel_mode, sbf_p[l], dsbf_p[l], shf_p[l], dshf_p[l]);
                        }
                    } else {
                        for (int l = 0; l <= lm; ++l) {
                            double a_ll = static_cast<double>(l) * static_cast<double>(l + 1);
                            double expr_p = 0.5 + std::sqrt(static_cast<double>((l + 1) * (l + 1)) - zfsc2);
                            tmat_p[out_off + l] = scr.pre64.solve_one(
                                a_ll, expr_p, static_cast<double>(l), 2,
                                sbf_p[l], dsbf_p[l], shf_p[l], dshf_p[l]);
                            if (l >= 1) {
                                double expr_a = 0.5 + std::sqrt(static_cast<double>(l * l) - zfsc2);
                                tmat_a[out_off + l] = scr.pre64.solve_one(
                                    a_ll, expr_a, -static_cast<double>(l + 1), 2,
                                    sbf_p[l], dsbf_p[l], shf_p[l], dshf_p[l]);
                            }
                        }
                    }
                }

                if (need_abs_pot && c == 0) {
                    run_rad_energy(ie, rx_all.data(), rpix, scr.v_main.data(), b_ptr, vso_ptr);
                }
                ++solved_cnt;
            }
            return solved_cnt;
        };

        std::atomic<int> gpu_units{0};
        std::atomic<int> cpu_units{0};
        const bool energy_queue = (kxe >= 16) || (kxe >= 2 && n_envs < 4);

        if (energy_queue) {
            std::mutex q_mtx;
            int q_lo = 0;
            int q_hi = kxe;
            const int max_chunk = std::max(1, std::min(16, (kxe + 3) / 4));
            const int kmx0 = kmx_ll[0];

            std::thread gpu_thr([&]() {
                CpuStageBScratch fallback_scr(rx_stride);
                std::vector<double> sub_ev_re;
                std::vector<std::complex<double>> sub_xe;
                std::vector<double> abs_rx(need_abs_pot ? kmx0 : 0);
                std::vector<std::complex<double>> abs_v, abs_bx, abs_vxso;
                while (true) {
                    int beg = 0, end = 0;
                    {
                        std::lock_guard<std::mutex> lk(q_mtx);
                        if (q_lo >= q_hi) break;
                        int rem = q_hi - q_lo;
                        int take = (rem > 1) ? std::min(max_chunk, std::max(1, rem / 2)) : 1;
                        beg = q_lo;
                        end = q_lo + take;
                        q_lo = end;
                    }
                    const int bne = end - beg;
                    sub_ev_re.resize(bne);
                    sub_xe.resize(bne);
                    if (need_abs_pot) {
                        abs_v.resize(static_cast<size_t>(bne) * kmx0);
                        if (rel_mode >= 1) abs_bx.resize(static_cast<size_t>(bne) * kmx0);
                        if (rel_mode == 2) abs_vxso.resize(static_cast<size_t>(bne) * kmx0);
                    }
                    const size_t t_off = static_cast<size_t>(beg) * n_centers * l_stride;
                    int rc = phagen_gpu_vxc_llmesh_vrel_continuum(
                        rel_mode, n_species, sp_rad_flat.data(), n_envs,
                        env_sp.data(), env_z.data(), env_kmax_max.data(),
                        vcoul_env.data(), (irho != 0) ? rs_vxc_env.data() : nullptr,
                        irho, imvhl, nedhlp, cfg.gamma, vcons, eftr, rsint,
                        n_centers, center_sp.data(), center_env.data(), center_z.data(),
                        kmax_hs.data(), rs_mt.data(), kmx_ll.data(), kplx_ll.data(),
                        hx_ll.data(), rx_stride, llm_alpha, llm_beta,
                        bne, e_ryd.data() + beg,
                        lmax_ie_ia.data() + static_cast<size_t>(beg) * n_centers, max_lmax,
                        need_abs_pot ? 1 : 0,
                        sub_ev_re.data(), reinterpret_cast<double *>(sub_xe.data()),
                        reinterpret_cast<double *>(tmat_p.data() + t_off),
                        (rel_mode == 2) ? reinterpret_cast<double *>(tmat_a.data() + t_off) : nullptr,
                        need_abs_pot ? abs_rx.data() : nullptr,
                        need_abs_pot ? reinterpret_cast<double *>(abs_v.data()) : nullptr,
                        (need_abs_pot && rel_mode >= 1) ? reinterpret_cast<double *>(abs_bx.data()) : nullptr,
                        (need_abs_pot && rel_mode == 2) ? reinterpret_cast<double *>(abs_vxso.data()) : nullptr,
                        gpu_vram_limit_bytes, precision_mode);
                    if (rc == 0) {
                        if (need_abs_pot) {
                            for (int b = 0; b < bne; ++b) {
                                const size_t off = static_cast<size_t>(b) * kmx0;
                                run_rad_energy(
                                    beg + b, abs_rx.data(), rpix,
                                    abs_v.data() + off,
                                    (rel_mode >= 1) ? (abs_bx.data() + off) : nullptr,
                                    (rel_mode == 2) ? (abs_vxso.data() + off) : nullptr);
                            }
                        }
                        gpu_units.fetch_add(bne * n_centers, std::memory_order_relaxed);
                    } else {
                        int fb_cnt = 0;
                        for (int ie = beg; ie < end; ++ie) {
                            for (int e = 0; e < n_envs; ++e) fb_cnt += solve_cpu_env_energy(ie, e, fallback_scr);
                        }
                        cpu_units.fetch_add(fb_cnt, std::memory_order_relaxed);
                        break;
                    }
                }
            });

            int cpu_local = 0;
            #pragma omp parallel reduction(+:cpu_local)
            {
                CpuStageBScratch scr(rx_stride);
                while (true) {
                    int ie = -1;
                    {
                        std::lock_guard<std::mutex> lk(q_mtx);
                        if (q_lo < q_hi) {
                            --q_hi;
                            ie = q_hi;
                        }
                    }
                    if (ie < 0) break;
                    for (int e = 0; e < n_envs; ++e) {
                        cpu_local += solve_cpu_env_energy(ie, e, scr);
                    }
                }
            }
            gpu_thr.join();
            cpu_units.fetch_add(cpu_local, std::memory_order_relaxed);
        } else {
            // Small kxe (e.g. SE NE=1..15): reserve e=0 (absorber c=0 + RADIALX) for CPU,
            // and dynamically split environment range [1, n_envs) between GPU and CPU workers.
            std::mutex q_mtx;
            int q_lo = 1;
            int q_hi = n_envs;
            const int max_chunk = std::max(1, std::min(256, (n_envs - 1 + 3) / 4));

            std::thread gpu_thr([&]() {
                CpuStageBScratch fallback_scr(rx_stride);
                std::vector<int> orig_centers;
                std::vector<int> sub_center_sp, sub_center_env, sub_center_z;
                std::vector<int> sub_kmax_hs, sub_kmx_ll, sub_kplx_ll, sub_lmax_ie_ia;
                std::vector<double> sub_rs_mt, sub_hx_ll;
                std::vector<double> sub_ev_re(kxe);
                std::vector<std::complex<double>> sub_xe(kxe);
                std::vector<std::complex<double>> sub_tmat_p, sub_tmat_a;
                while (true) {
                    int beg = 0, end = 0;
                    {
                        std::lock_guard<std::mutex> lk(q_mtx);
                        if (q_lo >= q_hi) break;
                        int rem = q_hi - q_lo;
                        int take = (rem > 1) ? std::min(max_chunk, std::max(1, rem / 2)) : 1;
                        beg = q_lo;
                        end = q_lo + take;
                        q_lo = end;
                    }
                    orig_centers.clear();
                    for (int e = beg; e < end; ++e) {
                        for (int c : env_centers[e]) orig_centers.push_back(c);
                    }
                    const int sub_nc = static_cast<int>(orig_centers.size());
                    if (sub_nc == 0) continue;

                    const int sub_n_envs = end - beg;
                    sub_center_sp.resize(sub_nc);
                    sub_center_env.resize(sub_nc);
                    sub_center_z.resize(sub_nc);
                    sub_kmax_hs.resize(sub_nc);
                    sub_kmx_ll.resize(sub_nc);
                    sub_kplx_ll.resize(sub_nc);
                    sub_rs_mt.resize(sub_nc);
                    sub_hx_ll.resize(sub_nc);
                    for (int sc = 0; sc < sub_nc; ++sc) {
                        int oc = orig_centers[sc];
                        sub_center_sp[sc] = center_sp[oc];
                        sub_center_env[sc] = center_env[oc] - beg;
                        sub_center_z[sc] = center_z[oc];
                        sub_kmax_hs[sc] = kmax_hs[oc];
                        sub_kmx_ll[sc] = kmx_ll[oc];
                        sub_kplx_ll[sc] = kplx_ll[oc];
                        sub_rs_mt[sc] = rs_mt[oc];
                        sub_hx_ll[sc] = hx_ll[oc];
                    }

                    int sub_max_lmax = 0;
                    sub_lmax_ie_ia.resize(static_cast<size_t>(kxe) * sub_nc);
                    for (int ie = 0; ie < kxe; ++ie) {
                        for (int sc = 0; sc < sub_nc; ++sc) {
                            int lm = lmax_ie_ia[ie * n_centers + orig_centers[sc]];
                            sub_lmax_ie_ia[ie * sub_nc + sc] = lm;
                            if (lm > sub_max_lmax) sub_max_lmax = lm;
                        }
                    }
                    const int sub_l_stride = sub_max_lmax + 1;
                    sub_tmat_p.assign(static_cast<size_t>(kxe) * sub_nc * sub_l_stride, {0.0, 0.0});
                    if (rel_mode == 2) {
                        sub_tmat_a.assign(static_cast<size_t>(kxe) * sub_nc * sub_l_stride, {0.0, 0.0});
                    }

                    int rc = 0;
                    {
                        ScopedVxcChebOverride cheb_scope(h_use_cheb ? 1 : 0);
                        rc = phagen_gpu_vxc_llmesh_vrel_continuum(
                            rel_mode, n_species, sp_rad_flat.data(), sub_n_envs,
                            env_sp.data() + beg, env_z.data() + beg, env_kmax_max.data() + beg,
                            vcoul_env.data() + static_cast<size_t>(beg) * 441,
                            (irho != 0) ? (rs_vxc_env.data() + static_cast<size_t>(beg) * 441) : nullptr,
                            irho, imvhl, nedhlp, cfg.gamma, vcons, eftr, rsint,
                            sub_nc, sub_center_sp.data(), sub_center_env.data(), sub_center_z.data(),
                            sub_kmax_hs.data(), sub_rs_mt.data(), sub_kmx_ll.data(), sub_kplx_ll.data(),
                            sub_hx_ll.data(), rx_stride, llm_alpha, llm_beta,
                            kxe, e_ryd.data(), sub_lmax_ie_ia.data(), sub_max_lmax,
                            0,
                            sub_ev_re.data(), reinterpret_cast<double *>(sub_xe.data()),
                            reinterpret_cast<double *>(sub_tmat_p.data()),
                            (rel_mode == 2) ? reinterpret_cast<double *>(sub_tmat_a.data()) : nullptr,
                            nullptr, nullptr, nullptr, nullptr,
                            gpu_vram_limit_bytes, precision_mode);
                    }
                    if (rc == 0) {
                        for (int ie = 0; ie < kxe; ++ie) {
                            for (int sc = 0; sc < sub_nc; ++sc) {
                                int oc = orig_centers[sc];
                                int lm = sub_lmax_ie_ia[ie * sub_nc + sc];
                                const size_t src_off = (static_cast<size_t>(ie) * sub_nc + sc) * sub_l_stride;
                                const size_t dst_off = (static_cast<size_t>(ie) * n_centers + oc) * l_stride;
                                for (int l = 0; l <= lm; ++l) {
                                    tmat_p[dst_off + l] = sub_tmat_p[src_off + l];
                                    if (rel_mode == 2) tmat_a[dst_off + l] = sub_tmat_a[src_off + l];
                                }
                            }
                        }
                        gpu_units.fetch_add(kxe * sub_nc, std::memory_order_relaxed);
                    } else {
                        int fb_cnt = 0;
                        for (int ie = 0; ie < kxe; ++ie) {
                            for (int e = beg; e < end; ++e) fb_cnt += solve_cpu_env_energy(ie, e, fallback_scr);
                        }
                        cpu_units.fetch_add(fb_cnt, std::memory_order_relaxed);
                        break;
                    }
                }
            });

            int cpu_local = 0;
            #pragma omp parallel reduction(+:cpu_local)
            {
                CpuStageBScratch scr(rx_stride);
                if (omp_get_thread_num() == 0) {
                    for (int ie = 0; ie < kxe; ++ie) {
                        cpu_local += solve_cpu_env_energy(ie, 0, scr);
                    }
                }
                while (true) {
                    int e = -1;
                    {
                        std::lock_guard<std::mutex> lk(q_mtx);
                        if (q_lo < q_hi) {
                            --q_hi;
                            e = q_hi;
                        }
                    }
                    if (e < 0) break;
                    for (int ie = 0; ie < kxe; ++ie) {
                        cpu_local += solve_cpu_env_energy(ie, e, scr);
                    }
                }
            }
            gpu_thr.join();
            cpu_units.fetch_add(cpu_local, std::memory_order_relaxed);
        }

        const int g_u = gpu_units.load(std::memory_order_relaxed);
        const int c_u = cpu_units.load(std::memory_order_relaxed);
        g_last_phagen_stats.cont_gpu_units.fetch_add(g_u, std::memory_order_relaxed);
        g_last_phagen_stats.cont_cpu_units.fetch_add(c_u, std::memory_order_relaxed);
        hybrid_cont_ok = true;
        fused_gpu_ok = (g_u > 0);
        ms_cont = prof_ms(th0, prof_now());
    }

    if (!hybrid_cont_ok) {
    // Energy batching controls memory footprint cleanly for huge N_centers * kxe
    size_t max_e_batch = std::max<size_t>(1, (512ULL << 20) / (std::max<size_t>(1, per_e_elems) * sizeof(double) * 8));
    if (max_e_batch > static_cast<size_t>(kxe)) max_e_batch = kxe;

    // Uninitialized raw buffers avoid serial first-touch page-faulting on 226+ MB
    std::unique_ptr<double[]> vx_raw, vxr_raw, bx_raw, vxso_raw;
    std::complex<double> *vx_b = nullptr, *vxr_b = nullptr, *bx_b = nullptr, *vxso_b = nullptr;
    if (rel_mode == 0) {
        vx_raw.reset(new double[max_e_batch * per_e_elems * 2]);
        vx_b = reinterpret_cast<std::complex<double> *>(vx_raw.get());
    } else if (rel_mode == 1) {
        vxr_raw.reset(new double[max_e_batch * per_e_elems * 2]);
        bx_raw.reset(new double[max_e_batch * per_e_elems * 2]);
        vxr_b = reinterpret_cast<std::complex<double> *>(vxr_raw.get());
        bx_b = reinterpret_cast<std::complex<double> *>(bx_raw.get());
    } else {
        vxr_raw.reset(new double[max_e_batch * per_e_elems * 2]);
        bx_raw.reset(new double[max_e_batch * per_e_elems * 2]);
        vxso_raw.reset(new double[max_e_batch * per_e_elems * 2]);
        vxr_b = reinterpret_cast<std::complex<double> *>(vxr_raw.get());
        bx_b = reinterpret_cast<std::complex<double> *>(bx_raw.get());
        vxso_b = reinterpret_cast<std::complex<double> *>(vxso_raw.get());
    }

    const size_t ztmp_per_e_bytes = static_cast<size_t>(n_envs) * 442 * sizeof(std::complex<double>);
    size_t max_vxc_e = std::max<size_t>(1, (64ULL << 20) / std::max<size_t>(1, ztmp_per_e_bytes));
    if (max_vxc_e > max_e_batch) max_vxc_e = max_e_batch;
    std::vector<std::complex<double>> ztmp_batch(max_vxc_e * static_cast<size_t>(n_envs) * 442);
    std::vector<double> ref_vxc_re, ref_vxc_im;
    if (irho != 0) {
        ref_vxc_re.resize(max_vxc_e * static_cast<size_t>(n_species) * 441, 0.0);
        ref_vxc_im.resize(max_vxc_e * static_cast<size_t>(n_species) * 441, 0.0);
    }

    const bool guard_vxc = (precision_mode != PHAGEN_PRECISION_SINGLE);
    const bool pipe_fp32 = (precision_mode == PHAGEN_PRECISION_SINGLE);
    const bool use_vxc_cheb_cpu = !use_hl_spline && (irho != 0) && (nedhlp == 0) &&
                                  (phagen_vxc_cheb_should_use(n_envs) != 0);
    t_llmesh1 = prof_now();
    for (int e0 = 0; e0 < kxe; e0 += static_cast<int>(max_e_batch)) {
        int nb_e = std::min(kxe - e0, static_cast<int>(max_e_batch));
        const bool vxc_use_fp32 = !use_hl_spline &&
            ((precision_mode == PHAGEN_PRECISION_SINGLE) ||
             (precision_mode == PHAGEN_PRECISION_MIXED && static_cast<size_t>(nb_e) * n_envs > 16));

        // 8a. Flattened vxc (over (be, e)) + hoisted VREL (over (be, c)) across sub-batches
        for (int be0 = 0; be0 < nb_e; be0 += static_cast<int>(max_vxc_e)) {
            int sub_ne = std::min(nb_e - be0, static_cast<int>(max_vxc_e));
            const auto tv0 = prof_now();

            std::vector<double> eken_sub(sub_ne);
            std::vector<NaturalLogSpline> splines_sub(sub_ne);
            std::vector<HlChebTable> cheb_sub(use_vxc_cheb_cpu ? sub_ne : 0);
            for (int sb = 0; sb < sub_ne; ++sb) {
                int ie = e0 + be0 + sb;
                double e_val = e_ryd[ie];
                double eken = e_val - eftr;
                eken_sub[sb] = eken;
                double re_int = 0.0, im_int = 0.0;
                if (irho != 0) {
                    eval_hl_real(rsint, eken, nedhlp, re_int);
                    if (imvhl != 0) im_int = eval_hl_imag(rsint, eken);
                    if (use_hl_spline && nedhlp == 0 && rs_max > rs_min) {
                        splines_sub[sb].build(rs_min, rs_max, 512, eken, 0);
                    } else if (use_vxc_cheb_cpu) {
                        cheb_sub[sb].build(eken);
                    }
                }
                std::complex<double> vcon_e(vcons + re_int, im_int + cfg.gamma);
                std::complex<double> ev_e = std::complex<double>(e_val, 0.0) - vcon_e;
                ev_re_arr[ie] = ev_e.real();
                xe_arr[ie] = std::sqrt(ev_e);
            }

            // First compute reference core (re, im) for the 1st env of each species
            if (irho != 0 && !use_hl_spline) {
                int n_ref_tasks = sub_ne * n_species;
                #pragma omp parallel for schedule(dynamic, 1) if (n_ref_tasks > 1)
                for (int st = 0; st < n_ref_tasks; ++st) {
                    int sb = st / n_species;
                    int s = st % n_species;
                    int ref_e = sp_ref_env[s];
                    if (ref_e < 0) continue;
                    double eken = eken_sub[sb];
                    int km = env_kmax_max[ref_e];
                    const double *rsv = rs_vxc_env.data() + static_cast<size_t>(ref_e) * 441;
                    double *dst_re = ref_vxc_re.data() + (static_cast<size_t>(sb) * n_species + s) * 441;
                    double *dst_im = ref_vxc_im.data() + (static_cast<size_t>(sb) * n_species + s) * 441;
                    #pragma omp parallel for schedule(static) if (n_ref_tasks == 1 && km >= 128)
                    for (int k = 1; k <= km; ++k) {
                        double re_xc = 0.0;
                        if (pipe_fp32) {
                            eval_hl_real32_scalar(rsv[k], eken, nedhlp, re_xc, false);
                            dst_re[k] = re_xc;
                            if (imvhl != 0) dst_im[k] = eval_hl_imag32(rsv[k], eken);
                        } else {
                            eval_hl_real(rsv[k], eken, nedhlp, re_xc);
                            dst_re[k] = re_xc;
                            if (imvhl != 0) dst_im[k] = eval_hl_imag(rsv[k], eken);
                        }
                    }
                }
            }

            const size_t total_vxc_tasks = static_cast<size_t>(sub_ne) * n_envs;
            #pragma omp parallel for schedule(dynamic, 4)
            for (size_t task = 0; task < total_vxc_tasks; ++task) {
                int sb = static_cast<int>(task / n_envs);
                int e = static_cast<int>(task % n_envs);
                int s = env_sp[e];
                const SpeciesData &sp = species[s];
                const int km = env_kmax_max[e];
                const double eken = eken_sub[sb];
                const double *vc = vcoul_env.data() + static_cast<size_t>(e) * 441;
                const double *rsv = (irho != 0) ? (rs_vxc_env.data() + static_cast<size_t>(e) * 441) : nullptr;
                const int ref_e = sp_ref_env[s];
                const double *rs_ref = (irho != 0 && ref_e >= 0) ? (rs_vxc_env.data() + static_cast<size_t>(ref_e) * 441) : nullptr;
                const double *re_ref = (irho != 0 && ref_e >= 0) ? (ref_vxc_re.data() + (static_cast<size_t>(sb) * n_species + s) * 441) : nullptr;
                const double *im_ref = (irho != 0 && ref_e >= 0) ? (ref_vxc_im.data() + (static_cast<size_t>(sb) * n_species + s) * 441) : nullptr;
                const int km_ref = (ref_e >= 0) ? env_kmax_max[ref_e] : 0;
                std::complex<double> *ztmp = ztmp_batch.data() + (static_cast<size_t>(sb) * n_envs + e) * 442;

                ztmp[0] = std::complex<double>(2.0 * static_cast<double>(env_z[e]), 0.0);
                for (int k = 1; k <= km; ++k) {
                    double vr = vc[k];
                    double vi = cfg.gamma;
                    if (irho != 0) {
                        double rsp = rsv[k];
                        double re_cheb = 0.0;
                        if (use_hl_spline && nedhlp == 0 && rs_max > rs_min) {
                            vr += splines_sub[sb].eval(rsp);
                            if (imvhl != 0) vi += eval_hl_imag(rsp, eken);
                        } else if (k <= km_ref && std::abs(rsp - rs_ref[k]) <= 1.0e-9 * rs_ref[k]) {
                            vr += re_ref[k];
                            if (imvhl != 0) vi += im_ref[k];
                        } else if (use_vxc_cheb_cpu && cheb_sub[sb].eval(rsp, eken, re_cheb)) {
                            vr += re_cheb;
                            if (imvhl != 0) {
                                vi += vxc_use_fp32 ? eval_hl_imag32(rsp, eken) : eval_hl_imag(rsp, eken);
                            }
                        } else {
                            double re_xc = 0.0;
                            if (vxc_use_fp32) eval_hl_real32_scalar(rsp, eken, nedhlp, re_xc, guard_vxc);
                            else eval_hl_real(rsp, eken, nedhlp, re_xc);
                            vr += re_xc;
                            if (imvhl != 0) {
                                vi += vxc_use_fp32 ? eval_hl_imag32(rsp, eken) : eval_hl_imag(rsp, eken);
                            }
                        }
                    }
                    ztmp[k] = -std::complex<double>(vr, vi) * sp.rad[k];
                }
            }
            const auto tv1 = prof_now();
            ms_vxc += prof_ms(tv0, tv1);

            const size_t total_vrel_tasks = static_cast<size_t>(sub_ne) * n_centers;
            #pragma omp parallel for schedule(dynamic, 4)
            for (size_t task = 0; task < total_vrel_tasks; ++task) {
                int sb = static_cast<int>(task / n_centers);
                int c = static_cast<int>(task % n_centers);
                int be = be0 + sb;
                int ie = e0 + be;
                double e_val = e_ryd[ie];
                double esafe = (e_val == 0.0) ? 1.0e-8 : e_val;
                const SpeciesData &sp = species[center_sp[c]];
                const std::complex<double> *ztmp =
                    ztmp_batch.data() + (static_cast<size_t>(sb) * n_envs + center_env[c]) * 442;

                const double *rx = rx_all.data() + static_cast<size_t>(c) * rx_stride;
                const uint16_t *ip1_arr = vrel_ip1.data() + static_cast<size_t>(c) * rx_stride;
                const int kmx = kmx_ll[c];
                const size_t dst_off = static_cast<size_t>(be) * per_e_elems + static_cast<size_t>(c) * rx_stride;

                if (pipe_fp32) {
                    constexpr float fscs4_f = static_cast<float>(FSCS4);
                    const float esafe_f = static_cast<float>(esafe);
                    for (int i = 0; i < kmx; ++i) {
                        const float rxi = static_cast<float>(rx[i]);
                        const int ip1 = ip1_arr[i];
                        const int ip2 = ip1 + 1;
                        const int ip3 = ip1 + 2;
                        std::complex<float> z1(static_cast<float>(ztmp[ip1].real()), static_cast<float>(ztmp[ip1].imag()));
                        std::complex<float> z2(static_cast<float>(ztmp[ip2].real()), static_cast<float>(ztmp[ip2].imag()));
                        std::complex<float> z3(static_cast<float>(ztmp[ip3].real()), static_cast<float>(ztmp[ip3].imag()));
                        std::complex<float> zx, dzx, d2zx;
                        cinterp_quad_f32(sp.rad_f[ip1], z1, sp.rad_f[ip2], z2, sp.rad_f[ip3], z3, rxi, zx, dzx, d2zx);
                        std::complex<float> vx_v = -zx / rxi;
                        if (rel_mode == 0) {
                            vx_b[dst_off + i] = std::complex<double>(vx_v.real(), vx_v.imag());
                        } else {
                            std::complex<float> dfv = std::complex<float>(esafe_f, 0.0f) - vx_v;
                            std::complex<float> bx_v = fscs4_f / (1.0f + fscs4_f * dfv);
                            std::complex<float> dvx_v = -(dzx / rxi - zx / (rxi * rxi));
                            std::complex<float> vxr_v = vx_v - fscs4_f * (dfv * dfv) +
                                0.5f * bx_v * (-d2zx / rxi + 1.5f * bx_v * dvx_v * dvx_v);
                            vxr_b[dst_off + i] = std::complex<double>(vxr_v.real(), vxr_v.imag());
                            bx_b[dst_off + i] = std::complex<double>(bx_v.real(), bx_v.imag());
                            if (rel_mode == 2) {
                                std::complex<float> so_v = bx_v * dvx_v / rxi;
                                vxso_b[dst_off + i] = std::complex<double>(so_v.real(), so_v.imag());
                            }
                        }
                    }
                } else {
                    for (int i = 0; i < kmx; ++i) {
                        double rxi = rx[i];
                        int ip1 = ip1_arr[i];
                        int ip2 = ip1 + 1;
                        int ip3 = ip1 + 2;

                        std::complex<double> zx, dzx, d2zx;
                        cinterp_quad(sp.rad[ip1], ztmp[ip1], sp.rad[ip2], ztmp[ip2], sp.rad[ip3], ztmp[ip3],
                                     rxi, zx, dzx, d2zx);
                        std::complex<double> vx_v = -zx / rxi;
                        if (rel_mode == 0) {
                            vx_b[dst_off + i] = vx_v;
                        } else {
                            std::complex<double> bx_v = FSCS4 / (1.0 + FSCS4 * (esafe - vx_v));
                            std::complex<double> dvx_v = -(dzx / rxi - zx / (rxi * rxi));
                            std::complex<double> vxr_v = vx_v - FSCS4 * (esafe - vx_v) * (esafe - vx_v) +
                                0.5 * bx_v * (-d2zx / rxi + 1.5 * bx_v * dvx_v * dvx_v);
                            vxr_b[dst_off + i] = vxr_v;
                            bx_b[dst_off + i] = bx_v;
                            if (rel_mode == 2) {
                                vxso_b[dst_off + i] = bx_v * dvx_v / rxi;
                            }
                        }
                    }
                }
            }
            const auto tv2 = prof_now();
            ms_vrel += prof_ms(tv1, tv2);
        }

        // 8b. Compute scattering t_l across (nb_e x n_centers) via GPU or OpenMP CPU
        const auto tc0 = prof_now();
        bool cont_gpu_ok = false;
        if (allow_gpu && backend_req_mode == 2) {
            std::vector<double> e_batch(nb_e), ek_batch(2 * nb_e);
            for (int be = 0; be < nb_e; ++be) {
                e_batch[be] = e_ryd[e0 + be];
                ek_batch[2 * be + 0] = xe_arr[e0 + be].real();
                ek_batch[2 * be + 1] = xe_arr[e0 + be].imag();
            }
            int lmax_batch = 0;
            for (int be = 0; be < nb_e; ++be) {
                for (int c = 0; c < n_centers; ++c) {
                    lmax_batch = std::max(lmax_batch, lmax_ie_ia[(e0 + be) * n_centers + c]);
                }
            }
            int batch_l_stride = lmax_batch + 1;
            std::vector<double> gpu_tp(static_cast<size_t>(nb_e) * n_centers * batch_l_stride * 2, 0.0);
            std::vector<double> gpu_ta;
            if (rel_mode == 2) gpu_ta.assign(static_cast<size_t>(nb_e) * n_centers * batch_l_stride * 2, 0.0);

            int rc = phagen_gpu_continuum(
                rel_mode, nb_e, e_batch.data(), ek_batch.data(),
                n_centers, rx_stride, llm_alpha, llm_beta,
                center_z.data(), rs_mt.data(), hx_ll.data(), kmx_ll.data(), kplx_ll.data(),
                rx_all.data(), &lmax_ie_ia[e0 * n_centers], lmax_batch,
                (rel_mode == 0) ? reinterpret_cast<const double *>(vx_b) : nullptr,
                (rel_mode != 0) ? reinterpret_cast<const double *>(vxr_b) : nullptr,
                (rel_mode != 0) ? reinterpret_cast<const double *>(bx_b) : nullptr,
                (rel_mode == 2) ? reinterpret_cast<const double *>(vxso_b) : nullptr,
                gpu_tp.data(),
                (rel_mode == 2) ? gpu_ta.data() : nullptr,
                gpu_vram_limit_bytes, precision_mode);
            if (rc == 0) {
                cont_gpu_ok = true;
                g_last_phagen_stats.cont_gpu_units.fetch_add(nb_e * n_centers, std::memory_order_relaxed);
                for (int be = 0; be < nb_e; ++be) {
                    int ie = e0 + be;
                    for (int c = 0; c < n_centers; ++c) {
                        int lm = lmax_ie_ia[ie * n_centers + c];
                        size_t src_off = (static_cast<size_t>(be) * n_centers + c) * batch_l_stride * 2;
                        size_t dst_off = (static_cast<size_t>(ie) * n_centers + c) * l_stride;
                        for (int l = 0; l <= lm; ++l) {
                            tmat_p[dst_off + l] = {gpu_tp[src_off + 2 * l], gpu_tp[src_off + 2 * l + 1]};
                            if (rel_mode == 2) {
                                tmat_a[dst_off + l] = {gpu_ta[src_off + 2 * l], gpu_ta[src_off + 2 * l + 1]};
                            }
                        }
                    }
                }
            }
        }

        if (!cont_gpu_ok) {
            g_last_phagen_stats.cont_cpu_units.fetch_add(nb_e * n_centers, std::memory_order_relaxed);
            #pragma omp parallel
            {
                ContCenterPrecomp pre64;
                ContCenterPrecompFp32 pre32;
                std::vector<std::complex<double>> sbf_dyn, dsbf_dyn, shf_dyn, dshf_dyn;
                #pragma omp for schedule(dynamic, 1)
                for (int bc = 0; bc < nb_e * n_centers; ++bc) {
                    int be = bc / n_centers;
                    int c = bc % n_centers;
                    int ie = e0 + be;
                    double esafe = (e_ryd[ie] == 0.0) ? 1.0e-8 : e_ryd[ie];
                    std::complex<double> xe = xe_arr[ie];
                    int lm = lmax_ie_ia[ie * n_centers + c];
                    int ml = std::max(3, lm + 1);
                    std::array<std::complex<double>, 64> sbf_st, dsbf_st, shf_st, dshf_st;
                    std::complex<double> *sbf_p, *dsbf_p, *shf_p, *dshf_p;
                    if (ml <= 64) {
                        sbf_p = sbf_st.data(); dsbf_p = dsbf_st.data();
                        shf_p = shf_st.data(); dshf_p = dshf_st.data();
                    } else {
                        sbf_dyn.resize(ml); dsbf_dyn.resize(ml);
                        shf_dyn.resize(ml); dshf_dyn.resize(ml);
                        sbf_p = sbf_dyn.data(); dsbf_p = dsbf_dyn.data();
                        shf_p = shf_dyn.data(); dshf_p = dshf_dyn.data();
                    }
                    std::complex<double> arg = xe * rs_mt[c];
                    csbf(arg, xe, ml, sbf_p, dsbf_p);
                    cshf2(arg, xe, ml, shf_p, dshf_p);

                    const double *rx = rx_all.data() + static_cast<size_t>(c) * rx_stride;
                    const int kmx = kmx_ll[c];
                    const int kplx = kplx_ll[c];
                    const double h = hx_ll[c];
                    const double rs = rs_mt[c];
                    const double zfsc2 = (FSC * static_cast<double>(center_z[c])) *
                                         (FSC * static_cast<double>(center_z[c]));
                    const size_t pot_off = static_cast<size_t>(be) * per_e_elems + static_cast<size_t>(c) * rx_stride;
                    const size_t out_off = (static_cast<size_t>(ie) * n_centers + c) * l_stride;

                    const std::complex<double> *v_ptr = (rel_mode == 0) ? (vx_b + pot_off) : (vxr_b + pot_off);
                    const std::complex<double> *b_ptr = (rel_mode != 0) ? (bx_b + pot_off) : nullptr;
                    const std::complex<double> *vso_ptr = (rel_mode == 2) ? (vxso_b + pot_off) : nullptr;
                    if (pipe_fp32) {
                        pre32.prepare(esafe, h, kmx, kplx, rs, llm_alpha, llm_beta, rx, v_ptr, b_ptr, vso_ptr, rel_mode);
                        if (rel_mode == 0 || rel_mode == 1) {
                            int l = 0;
#if defined(__AVX2__) && defined(__FMA__)
                            for (; l + 7 <= lm; l += 8) {
                                float a_ll[8], expr_a[8], c_so[8]{};
                                for (int k = 0; k < 8; ++k) {
                                    int lk = l + k;
                                    a_ll[k] = static_cast<float>(lk) * static_cast<float>(lk + 1);
                                    expr_a[k] = static_cast<float>((rel_mode == 0)
                                        ? static_cast<double>(lk + 1)
                                        : (0.5 + std::sqrt(static_cast<double>(lk * (lk + 1)) + 1.0 - zfsc2)));
                                }
                                std::complex<double> out8[8];
                                pre32.solve_batch8(a_ll, expr_a, c_so, rel_mode,
                                                   sbf_p + l, dsbf_p + l, shf_p + l, dshf_p + l, out8);
                                for (int k = 0; k < 8; ++k) tmat_p[out_off + l + k] = out8[k];
                            }
#endif
                            for (; l <= lm; ++l) {
                                float a_ll = static_cast<float>(l) * static_cast<float>(l + 1);
                                float expr = static_cast<float>((rel_mode == 0)
                                    ? static_cast<double>(l + 1)
                                    : (0.5 + std::sqrt(static_cast<double>(l * (l + 1)) + 1.0 - zfsc2)));
                                tmat_p[out_off + l] = pre32.solve_one(
                                    a_ll, expr, 0.0f, rel_mode, sbf_p[l], dsbf_p[l], shf_p[l], dshf_p[l]);
                            }
                        } else {
                            for (int l = 0; l <= lm; ++l) {
                                float a_ll = static_cast<float>(l) * static_cast<float>(l + 1);
                                float expr_p = static_cast<float>(0.5 + std::sqrt(static_cast<double>((l + 1) * (l + 1)) - zfsc2));
                                tmat_p[out_off + l] = pre32.solve_one(
                                    a_ll, expr_p, static_cast<float>(l), 2,
                                    sbf_p[l], dsbf_p[l], shf_p[l], dshf_p[l]);
                                if (l >= 1) {
                                    float expr_a = static_cast<float>(0.5 + std::sqrt(static_cast<double>(l * l) - zfsc2));
                                    tmat_a[out_off + l] = pre32.solve_one(
                                        a_ll, expr_a, -static_cast<float>(l + 1), 2,
                                        sbf_p[l], dsbf_p[l], shf_p[l], dshf_p[l]);
                                }
                            }
                        }
                    } else {
                        pre64.prepare(esafe, h, kmx, kplx, rs, llm_alpha, llm_beta, rx, v_ptr, b_ptr, vso_ptr, rel_mode);
                        if (rel_mode == 0 || rel_mode == 1) {
                            int l = 0;
#if defined(__AVX2__) && defined(__FMA__)
                            for (; l + 3 <= lm; l += 4) {
                                double a_ll[4], expr_a[4], c_so[4] = {0.0, 0.0, 0.0, 0.0};
                                for (int k = 0; k < 4; ++k) {
                                    int lk = l + k;
                                    a_ll[k] = static_cast<double>(lk) * static_cast<double>(lk + 1);
                                    expr_a[k] = (rel_mode == 0)
                                        ? static_cast<double>(lk + 1)
                                        : (0.5 + std::sqrt(static_cast<double>(lk * (lk + 1)) + 1.0 - zfsc2));
                                }
                                std::complex<double> out4[4];
                                pre64.solve_batch4(a_ll, expr_a, c_so, rel_mode,
                                                   sbf_p + l, dsbf_p + l, shf_p + l, dshf_p + l, out4);
                                for (int k = 0; k < 4; ++k) tmat_p[out_off + l + k] = out4[k];
                            }
#endif
                            for (; l <= lm; ++l) {
                                double a_ll = static_cast<double>(l) * static_cast<double>(l + 1);
                                double expr = (rel_mode == 0)
                                    ? static_cast<double>(l + 1)
                                    : (0.5 + std::sqrt(static_cast<double>(l * (l + 1)) + 1.0 - zfsc2));
                                tmat_p[out_off + l] = pre64.solve_one(
                                    a_ll, expr, 0.0, rel_mode, sbf_p[l], dsbf_p[l], shf_p[l], dshf_p[l]);
                            }
                        } else {
                            for (int l = 0; l <= lm; ++l) {
                                double a_ll = static_cast<double>(l) * static_cast<double>(l + 1);
                                double expr_p = 0.5 + std::sqrt(static_cast<double>((l + 1) * (l + 1)) - zfsc2);
                                tmat_p[out_off + l] = pre64.solve_one(
                                    a_ll, expr_p, static_cast<double>(l), 2,
                                    sbf_p[l], dsbf_p[l], shf_p[l], dshf_p[l]);
                                if (l >= 1) {
                                    double expr_a = 0.5 + std::sqrt(static_cast<double>(l * l) - zfsc2);
                                    tmat_a[out_off + l] = pre64.solve_one(
                                        a_ll, expr_a, -static_cast<double>(l + 1), 2,
                                        sbf_p[l], dsbf_p[l], shf_p[l], dshf_p[l]);
                                }
                            }
                        }
                    }
                }
            }
        }

        // 8c. Single-absorber full px + irregular pgenll2 + RADIALX per energy (< 1 ms)
        ms_cont += prof_ms(tc0, prof_now());
        const auto tr0 = prof_now();
        if (need_abs_pot) {
            #pragma omp parallel for schedule(dynamic, 1)
            for (int be = 0; be < nb_e; ++be) {
                int ie = e0 + be;
                const size_t pot_off = static_cast<size_t>(be) * per_e_elems;
                run_rad_energy(
                    ie, rx_all.data(), rpix,
                    (rel_mode == 0) ? (vx_b + pot_off) : (vxr_b + pot_off),
                    (rel_mode != 0) ? (bx_b + pot_off) : nullptr,
                    (rel_mode == 2) ? (vxso_b + pot_off) : nullptr);
            }
        }
        ms_rad += prof_ms(tr0, prof_now());
    }
    }
    }

    if (allow_gpu) {
        g_last_phagen_stats.gpu_vram_bytes.store(
            phagen_gpu_get_last_vram_bytes(), std::memory_order_relaxed);
        phagen_gpu_session_end();
    }

    // Step 9: Write buffered required outputs
    const auto t_io0 = prof_now();
    // 9a. clus/clus.out
    {
        BufferedWriter cw("clus/clus.out");
        int coor_flag = (cfg.coor == "angs") ? 2 : 1;
        double coef_clus = (cfg.coor == "angs") ? CLUS_BOHR_TO_ANGS : 1.0;
        cw.printf("                              %d\n", coor_flag);
        int seq = 1;
        for (int c = 0; c < n_centers; ++c) {
            for (int a : proto_members[c]) {
                int zval = cfg.atoms[a].z;
                const char *sym = (zval >= 0 && zval <= 103) ? ELEMENT_SYMBOLS[zval] : "X ";
                double dx = (pos_mol[a].x - pos_mol[0].x) * coef_clus;
                double dy = (pos_mol[a].y - pos_mol[0].y) * coef_clus;
                double dz = (pos_mol[a].z - pos_mol[0].z) * coef_clus;
                // Keep cols 12-55 exact (11X,A2,5X,I2,3F10.4,I5) for spec/read_data.f
                cw.printf("%9d  %-2.2s     %2d%10.4f%10.4f%10.4f%5d\n",
                          seq++, sym, zval, dx, dy, dz, c + 1);
            }
        }
    }

    // 9b. div/molinpot3.out (compact fast summary with 1 header line + N+1 atom rows)
    {
        BufferedWriter mw("div/molinpot3.out");
        mw.printf(" Fast PHAGEN potential summary (%d centers, %d atoms)\n", n_centers, n_atoms);
        mw.printf("                            %3d%-6s%6d%10.4f%10.4f%10.4f%10.4f%6d\n",
                  1, "osph", 0, pos_osph.x, pos_osph.y, pos_osph.z, rs_os, 0);
        // Prototype centers first (1-based center index = c + 2), then equivalent copies
        int mol_idx = 2;
        for (int c = 0; c < n_centers; ++c) {
            int a = proto_rep[c];
            int zval = cfg.atoms[a].z;
            std::string tag = (zval >= 0 && zval <= 103) ? trim_raw(ELEMENT_SYMBOLS[zval]) : cfg.atoms[a].tag;
            if (zval == 0) tag = "ES";
            mw.printf("                            %3d%-6s%6d%10.4f%10.4f%10.4f%10.4f%6d\n",
                      mol_idx++, tag.c_str(), zval,
                      pos_mol[a].x, pos_mol[a].y, pos_mol[a].z, rs_mt[c], 0);
        }
        for (int c = 0; c < n_centers; ++c) {
            for (size_t k = 1; k < proto_members[c].size(); ++k) {
                int a = proto_members[c][k];
                int zval = cfg.atoms[a].z;
                std::string tag = (zval >= 0 && zval <= 103) ? trim_raw(ELEMENT_SYMBOLS[zval]) : cfg.atoms[a].tag;
                if (zval == 0) tag = "ES";
                mw.printf("                            %3d%-6s%6d%10.4f%10.4f%10.4f%10.4f%6d\n",
                          mol_idx++, tag.c_str(), zval,
                          pos_mol[a].x, pos_mol[a].y, pos_mol[a].z, rs_mt[c], c + 2);
            }
        }
    }

    // 9c. plot/plot_vc.dat (irho != 0) or plot/plot_v.dat (irho == 0), matching legacy cont_sub
    const auto t_plot0 = prof_now();
    if (!phagen_skip_plot_enabled()) {
        struct PlotEntry {
            int c;
            double dist;
        };
        std::vector<PlotEntry> entries(n_centers);
        for (int c = 0; c < n_centers; ++c) {
            int a = proto_rep[c];
            double dx = pos_mol[a].x - pos_mol[0].x;
            double dy = pos_mol[a].y - pos_mol[0].y;
            double dz = pos_mol[a].z - pos_mol[0].z;
            entries[c] = {c, std::sqrt(dx * dx + dy * dy + dz * dz)};
        }
        std::sort(entries.begin(), entries.end(), [](const PlotEntry &a, const PlotEntry &b) {
            if (std::abs(a.dist - b.dist) > 1.0e-5) return a.dist < b.dist;
            return a.c < b.c;
        });

        std::vector<PlotEntry> unique_entries;
        unique_entries.reserve(entries.size());
        double last_d = -1.0;
        for (const auto &e : entries) {
            if (last_d >= 0.0 && std::abs(e.dist - last_d) <= 1.0e-5) continue;
            last_d = e.dist;
            unique_entries.push_back(e);
        }

        const bool use_rad_cache = phagen_plot_cache_enabled() != 0;
        std::vector<std::vector<std::string>> sp_rad_prefix;
        if (use_rad_cache) {
            sp_rad_prefix.resize(n_species);
            for (int s = 0; s < n_species; ++s) {
                sp_rad_prefix[s].resize(441);
                for (int k = 1; k < 441; ++k) {
                    std::string &p = sp_rad_prefix[s][k];
                    p.reserve(28);
                    append_spaces(p, 2);
                    append_sci_upper(p, species[s].rad[k], 16, 24);
                    append_spaces(p, 2);
                }
            }
        }

        const int nu = static_cast<int>(unique_entries.size());
        std::vector<std::string> plot_chunks(nu);
        #pragma omp parallel for schedule(dynamic, 8) if (nu >= 32)
        for (int idx = 0; idx < nu; ++idx) {
            const auto &e = unique_entries[idx];
            int c = e.c;
            int a = proto_rep[c];
            int zval = cfg.atoms[a].z;
            const char *sym = (zval >= 0 && zval <= 103) ? ELEMENT_SYMBOLS[zval] : "X ";
            double rx_rel = pos_mol[a].x - pos_mol[0].x;
            double ry_rel = pos_mol[a].y - pos_mol[0].y;
            double rz_rel = pos_mol[a].z - pos_mol[0].z;

            int km = kmax_hs[c];
            std::string &s = plot_chunks[idx];
            s.reserve(80 + static_cast<size_t>(km) * 56);
            char hdr[160];
            int hlen = std::snprintf(hdr, sizeof(hdr),
                                     " atom %-3.2s dist = %9.5f  coord =  %10.5f %10.5f %10.5f\n",
                                     sym, e.dist, rx_rel, ry_rel, rz_rel);
            if (hlen > 0) s.append(hdr, static_cast<size_t>(hlen));

            const int sp_idx = center_sp[c];
            const auto &sp = species[sp_idx];
            const double *vc = vcoul_env.data() + static_cast<size_t>(center_env[c]) * 441;
            for (int k = 1; k <= km; ++k) {
                if (use_rad_cache) {
                    s.append(sp_rad_prefix[sp_idx][k]);
                } else {
                    append_spaces(s, 2);
                    append_sci_upper(s, sp.rad[k], 16, 24);
                    append_spaces(s, 2);
                }
                append_sci_upper(s, vc[k], 16, 24);
                s.push_back('\n');
            }
        }

        BufferedWriter pw((irho != 0) ? "plot/plot_vc.dat" : "plot/plot_v.dat");
        for (int idx = 0; idx < nu; ++idx) {
            pw.write_str(plot_chunks[idx]);
        }
    }

    // 9d. fort.35 (t-matrix elements)
    const auto t_f35_0 = prof_now();
    {
        BufferedWriter fw("fort.35");
        fw.printf("%9d%9d%9d%9d%9d\n", n_centers, kxe, 1, ipot, cfg.lmax_mode);
        const bool par_f35 = (static_cast<size_t>(kxe) * static_cast<size_t>(n_centers) >= 256);
        std::vector<std::string> atom_chunks;
        if (par_f35) atom_chunks.resize(n_centers);

        auto format_atom_f35 = [&](int c, int ie, double xek_re, double xek_im, std::string &s) {
            int lm = lmax_ie_ia[ie * n_centers + c];
            s.reserve(72 + static_cast<size_t>(lm + 1) * (rel_mode == 2 ? 104 : 64));
            char hdr[128];
            int hlen = 0;
            if (cfg.version == "1.1") {
                hlen = std::snprintf(hdr, sizeof(hdr),
                                     "--------------------------  ATOM %3d  -----------------------\n", c + 1);
            } else {
                hlen = std::snprintf(hdr, sizeof(hdr),
                                     "--------------------  ATOM %3d  --->  Z = %2d  -----------------\n",
                                     c + 1, center_z[c]);
            }
            if (hlen > 0) s.append(hdr, static_cast<size_t>(hlen));

            size_t off = (static_cast<size_t>(ie) * n_centers + c) * l_stride;
            for (int l = 0; l <= lm; ++l) {
                std::complex<double> tp = tmat_p[off + l];
                append_spaces(s, 3);
                append_fixed(s, xek_re, 4, 9);
                s.push_back(' ');
                append_fixed(s, xek_im, 4, 9);
                append_spaces(s, 5);
                append_sci_upper(s, safe_num(tp.real()), 6, 13);
                append_spaces(s, 5);
                append_sci_upper(s, safe_num(tp.imag()), 6, 13);
                if (rel_mode == 2) {
                    std::complex<double> ta = (l == 0) ? std::complex<double>(0.0, 0.0) : tmat_a[off + l];
                    append_spaces(s, 5);
                    append_sci_upper(s, safe_num(ta.real()), 6, 13);
                    append_spaces(s, 5);
                    append_sci_upper(s, safe_num(ta.imag()), 6, 13);
                }
                s.push_back('\n');
            }
        };

        std::string single_buf;
        for (int ie = 0; ie < kxe; ++ie) {
            if (cfg.version != "1.1") {
                fw.printf("++++++++++++++  KINETIC ENERGY POINT %4d : %8.2f eV ++++++++++++++\n",
                          ie + 1, ev_re_arr[ie] * 13.605693);
            }
            for (int c = 0; c < n_centers; ++c) {
                fw.printf("%9d", lmax_ie_ia[ie * n_centers + c]);
                if ((c % 4) == 3 || c + 1 == n_centers) fw.write_bytes("\n", 1);
            }
            double xek_re = safe_num(xe_arr[ie].real() / XE_BOHR_TO_ANGS);
            double xek_im = safe_num(xe_arr[ie].imag() / XE_BOHR_TO_ANGS);
            if (par_f35) {
                #pragma omp parallel for schedule(static)
                for (int c = 0; c < n_centers; ++c) {
                    atom_chunks[c].clear();
                    format_atom_f35(c, ie, xek_re, xek_im, atom_chunks[c]);
                }
                for (int c = 0; c < n_centers; ++c) {
                    fw.write_str(atom_chunks[c]);
                }
            } else {
                for (int c = 0; c < n_centers; ++c) {
                    single_buf.clear();
                    format_atom_f35(c, ie, xek_re, xek_im, single_buf);
                    fw.write_str(single_buf);
                }
            }
        }
    }

    // 9e. fort.55 (radial matrix elements)
    {
        BufferedWriter rw("fort.55");
        const char *spectro = (cfg.calctype == "xas") ? "XAS " : "PED ";
        std::string corr = "non-relativistic    ";
        if (rel_mode == 1) corr = "scalar relativistic ";
        else if (rel_mode == 2) corr = "spin-orbit          ";

        if (cfg.version == "1.1") {
            for (int i = 0; i < 138; ++i) rw.write_bytes("-", 1);
            rw.write_bytes("\n", 1);
            rw.printf("                                   matrix elements of %-4s with corrections of type: %-20s\n",
                      spectro, corr.c_str());
            for (int i = 0; i < 138; ++i) rw.write_bytes("-", 1);
            rw.write_bytes("\n", 1);
            if (cfg.calctype != "led") {
                rw.write_str("                electric dipole radial integrals       +                      electric quadrupole radial integrals\n");
                rw.write_str("-------------------------------------------------------+----------------------------------------------------------------------------------\n");
                rw.write_str("      R(li --> li - 1)           R(li --> li + 1)      +      R(li --> li - 2)           R(li --> li)               R(li --> li + 2)\n");
                rw.write_str("-------------------------------------------------------+----------------------------------------------------------------------------------\n");
            }
        } else {
            for (int i = 0; i < 278; ++i) rw.write_bytes("-", 1);
            rw.write_bytes("\n", 1);
            std::string pad143(143, ' ');
            rw.printf("                                                               radial integrals of %-4s with corrections of type: %-20s%s+\n",
                      spectro, corr.c_str(), pad143.c_str());
            rw.write_str("-------------------------------------------------------+----------------------------------------------------------------------------------+----------------------------+-------------------------------------------------------------------------------------------------------------+\n");
            if (cfg.calctype != "led") {
                std::string pad45(45, ' ');
                rw.printf("                    electric dipole                    +                               electric quadrupole                                +       magnetic dipole      +                                              electric octupole %s+   Type\n",
                          pad45.c_str());
                rw.write_str("-------------------------------------------------------+----------------------------------------------------------------------------------+----------------------------+-------------------------------------------------------------------------------------------------------------+\n");
                rw.write_str("      Rd(li --> li - 1)          Rd(li --> li + 1)     +      Rq(li --> li - 2)          Rq(li --> li)              Rq(li --> li + 2)     +      Rmd(li --> li)        +      Ro(li --> li - 3)          Ro(li --> li - 1)          Ro(li --> li + 1)          Ro(li --> li + 3)     +\n");
                rw.write_str("-------------------------------------------------------+----------------------------------------------------------------------------------+----------------------------+-------------------------------------------------------------------------------------------------------------+\n");
            }
        }

        if (cfg.calctype == "xpd" || cfg.calctype == "xas") {
            const double pai = static_cast<double>(3.1415927f);  // single-precision literal matching cont_sub
            for (int ie = 0; ie < kxe; ++ie) {
                std::complex<double> xe = xe_arr[ie];
                const RadialResult &rr = rad_results[ie];
                auto sq_val = [&](std::complex<double> v, double denom) {
                    if (denom <= 0.0 || v == std::complex<double>(0.0, 0.0)) return std::complex<double>(0.0, 0.0);
                    return std::sqrt(v * xe / (pai * denom));
                };
                std::string line55;
                line55.reserve(320);
                auto write_v11 = [&](std::complex<double> d0, std::complex<double> d1,
                                     std::complex<double> q0, std::complex<double> q1, std::complex<double> q2,
                                     const char *tag_str) {
                    line55.clear();
                    line55.push_back(' ');
                    append_fortran_e12_5(line55, safe_num(d0.real()));
                    line55.push_back(' ');
                    append_fortran_e12_5(line55, safe_num(d0.imag()));
                    line55.append("  ", 2);
                    append_fortran_e12_5(line55, safe_num(d1.real()));
                    line55.push_back(' ');
                    append_fortran_e12_5(line55, safe_num(d1.imag()));
                    line55.append("    ", 4);
                    append_fortran_e12_5(line55, safe_num(q0.real()));
                    line55.push_back(' ');
                    append_fortran_e12_5(line55, safe_num(q0.imag()));
                    line55.append("  ", 2);
                    append_fortran_e12_5(line55, safe_num(q1.real()));
                    line55.push_back(' ');
                    append_fortran_e12_5(line55, safe_num(q1.imag()));
                    line55.append("  ", 2);
                    append_fortran_e12_5(line55, safe_num(q2.real()));
                    line55.push_back(' ');
                    append_fortran_e12_5(line55, safe_num(q2.imag()));
                    line55.append("    ", 4);
                    line55.append(tag_str);
                    line55.push_back('\n');
                    rw.write_str(line55);
                };
                auto write_v20 = [&](std::complex<double> d0, std::complex<double> d1,
                                     std::complex<double> q0, std::complex<double> q1, std::complex<double> q2,
                                     std::complex<double> md,
                                     std::complex<double> o0, std::complex<double> o1, std::complex<double> o2, std::complex<double> o3,
                                     const char *tag_str) {
                    line55.clear();
                    line55.push_back(' ');
                    append_fortran_e12_5(line55, safe_num(d0.real()));
                    line55.push_back(' ');
                    append_fortran_e12_5(line55, safe_num(d0.imag()));
                    line55.append("  ", 2);
                    append_fortran_e12_5(line55, safe_num(d1.real()));
                    line55.push_back(' ');
                    append_fortran_e12_5(line55, safe_num(d1.imag()));
                    line55.append("  + ", 4);
                    append_fortran_e12_5(line55, safe_num(q0.real()));
                    line55.push_back(' ');
                    append_fortran_e12_5(line55, safe_num(q0.imag()));
                    line55.append("  ", 2);
                    append_fortran_e12_5(line55, safe_num(q1.real()));
                    line55.push_back(' ');
                    append_fortran_e12_5(line55, safe_num(q1.imag()));
                    line55.append("  ", 2);
                    append_fortran_e12_5(line55, safe_num(q2.real()));
                    line55.push_back(' ');
                    append_fortran_e12_5(line55, safe_num(q2.imag()));
                    line55.append("  + ", 4);
                    append_fortran_e12_5(line55, safe_num(md.real()));
                    line55.push_back(' ');
                    append_fortran_e12_5(line55, safe_num(md.imag()));
                    line55.append("  + ", 4);
                    append_fortran_e12_5(line55, safe_num(o0.real()));
                    line55.push_back(' ');
                    append_fortran_e12_5(line55, safe_num(o0.imag()));
                    line55.append("  ", 2);
                    append_fortran_e12_5(line55, safe_num(o1.real()));
                    line55.push_back(' ');
                    append_fortran_e12_5(line55, safe_num(o1.imag()));
                    line55.append("  ", 2);
                    append_fortran_e12_5(line55, safe_num(o2.real()));
                    line55.push_back(' ');
                    append_fortran_e12_5(line55, safe_num(o2.imag()));
                    line55.append("  ", 2);
                    append_fortran_e12_5(line55, safe_num(o3.real()));
                    line55.push_back(' ');
                    append_fortran_e12_5(line55, safe_num(o3.imag()));
                    line55.append("  +  ", 5);
                    line55.append(tag_str);
                    line55.push_back('\n');
                    rw.write_str(line55);
                };

                if (cfg.version == "1.1") {
                    std::complex<double> d0 = (l0i == 0) ? std::complex<double>(0.0, 0.0) : sq_val(rr.dmxx[0], static_cast<double>(l0i));
                    std::complex<double> d1 = sq_val(rr.dmxx[1], (l0i == 0) ? 1.0 : static_cast<double>(l0i + 1));
                    std::complex<double> q0 = (l0i <= 1) ? std::complex<double>(0.0, 0.0) : sq_val(rr.qmxx[0], 1.0);
                    std::complex<double> q1 = (l0i == 0) ? std::complex<double>(0.0, 0.0) : sq_val(rr.qmxx[1], 1.0);
                    std::complex<double> q2 = sq_val(rr.qmxx[2], 1.0);
                    write_v11(d0, d1, q0, q1, q2, "regular  ");
                    if (rel_mode == 2) {
                        rw.write_str("  second component of so matrix element \n");
                        std::complex<double> da0 = (l0i == 0) ? std::complex<double>(0.0, 0.0) : sq_val(rr.dmxxa[0], static_cast<double>(l0i));
                        std::complex<double> da1 = sq_val(rr.dmxxa[1], (l0i == 0) ? 1.0 : static_cast<double>(l0i + 1));
                        std::complex<double> qa0 = (l0i <= 1) ? std::complex<double>(0.0, 0.0) : sq_val(rr.qmxxa[0], 1.0);
                        std::complex<double> qa1 = (l0i == 0) ? std::complex<double>(0.0, 0.0) : sq_val(rr.qmxxa[1], 1.0);
                        std::complex<double> qa2 = sq_val(rr.qmxxa[2], 1.0);
                        write_v11(da0, da1, qa0, qa1, qa2, "         ");
                    }
                    if (cfg.calctype == "xas") {
                        std::complex<double> di0 = (l0i == 0) ? std::complex<double>(0.0, 0.0) : (rr.dmxx1[0] / static_cast<double>(l0i));
                        std::complex<double> di1 = rr.dmxx1[1] / static_cast<double>(l0i + 1);
                        write_v11(di0, di1, rr.qmxx1[0], rr.qmxx1[1], rr.qmxx1[2], "irregular");
                    }
                } else {
                    std::complex<double> d0 = (l0i == 0) ? std::complex<double>(0.0, 0.0) : sq_val(rr.dmxx[0], static_cast<double>(l0i));
                    std::complex<double> d1 = sq_val(rr.dmxx[1], static_cast<double>(l0i + 1));
                    write_v20(d0, d1,
                              sq_val(rr.qmxx[0], 1.0), sq_val(rr.qmxx[1], 1.0), sq_val(rr.qmxx[2], 1.0),
                              sq_val(rr.mdxx, 1.0),
                              sq_val(rr.omxx[0], 1.0), sq_val(rr.omxx[1], 1.0), sq_val(rr.omxx[2], 1.0), sq_val(rr.omxx[3], 1.0),
                              "regular  ");
                    if (rel_mode == 2) {
                        rw.write_str("  second component of so matrix element \n");
                        std::complex<double> da0 = (l0i == 0) ? std::complex<double>(0.0, 0.0) : sq_val(rr.dmxxa[0], static_cast<double>(l0i));
                        std::complex<double> da1 = sq_val(rr.dmxxa[1], static_cast<double>(l0i + 1));
                        write_v20(da0, da1,
                                  sq_val(rr.qmxxa[0], 1.0), sq_val(rr.qmxxa[1], 1.0), sq_val(rr.qmxxa[2], 1.0),
                                  sq_val(rr.mdxxa, 1.0),
                                  sq_val(rr.omxxa[0], 1.0), sq_val(rr.omxxa[1], 1.0), sq_val(rr.omxxa[2], 1.0), sq_val(rr.omxxa[3], 1.0),
                                  "regular  ");
                    }
                    if (cfg.calctype == "xas") {
                        std::complex<double> di0 = (l0i == 0) ? std::complex<double>(0.0, 0.0) : (rr.dmxx1[0] / static_cast<double>(l0i));
                        std::complex<double> di1 = rr.dmxx1[1] / static_cast<double>(l0i + 1);
                        write_v20(di0, di1,
                                  rr.qmxx1[0], rr.qmxx1[1], rr.qmxx1[2],
                                  rr.mdxx1,
                                  rr.omxx1[0], rr.omxx1[1], rr.omxx1[2], rr.omxx1[3],
                                  "irregular");
                    }
                }

                if (cfg.calctype == "xas") {
                    rw.write_str("                             +++++++++++++++++++++++++++++++++++++++++++++++++++++\n");
                    rw.write_str("                             +  off-diagonal irregular E1-E2 interference terms  +\n");
                    rw.write_str("                             +   l_E1   +   l_E2   +           E1-E2             +\n");
                    rw.write_str("                             +++++++++++++++++++++++++++++++++++++++++++++++++++++\n");
                    for (int i = 0; i < 2; ++i) {
                        int ld = l0i + (i == 0 ? -1 : 1);
                        for (int m = 0, j = -2; m < 3; ++m, j += 2) {
                            int lq = l0i + j;
                            line55.clear();
                            line55.append("                             +   ", 33);
                            append_int(line55, ld, 3);
                            line55.append("    +   ", 8);
                            append_int(line55, lq, 3);
                            line55.append("    +  ", 7);
                            append_fortran_e12_5(line55, safe_num(rr.dqxx1[i][m].real()));
                            line55.push_back(' ');
                            append_fortran_e12_5(line55, safe_num(rr.dqxx1[i][m].imag()));
                            line55.append("  +\n", 4);
                            rw.write_str(line55);
                        }
                    }
                    rw.write_str("                             +++++++++++++++++++++++++++++++++++++++++++++++++++++\n");
                }
            }
        }
    }

    const int tot_gpu_work = g_last_phagen_stats.molpot_gpu_envs.load(std::memory_order_relaxed) +
                             g_last_phagen_stats.cont_gpu_units.load(std::memory_order_relaxed);
    const int tot_cpu_work = g_last_phagen_stats.molpot_cpu_envs.load(std::memory_order_relaxed) +
                             g_last_phagen_stats.cont_cpu_units.load(std::memory_order_relaxed);
    int final_backend = 1;
    if (tot_gpu_work > 0 && tot_cpu_work > 0) final_backend = 3;
    else if (tot_gpu_work > 0) final_backend = 2;
    g_last_phagen_stats.backend_used.store(final_backend, std::memory_order_relaxed);
    g_last_phagen_stats.precision_used.store(precision_mode, std::memory_order_relaxed);

    const auto t_end = prof_now();
    if (do_profile) {
        const double ms_csr = prof_ms(t_csr0, t_molpot0) + gpu_csr_extra_ms;
        const double ms_molpot = std::max(0.0, prof_ms(t_molpot0, t_rs0) - gpu_csr_extra_ms);
        std::fprintf(stderr,
                     "[phagen_profile] N=%d M_env=%d C_proto=%d E=%d gpu=%d "
                     "mode=%d prec=%d molpot_g=%d/%d cont_g=%d/%d "
                     "parse=%.1f atom=%.1f grid=%.1f dedup=%.1f csr=%.1f molpot=%.1f "
                     "rs_inpot=%.1f llmesh=%.1f vxc=%.1f vrel=%.1f cont=%.1f rad=%.1f "
                     "io_cm=%.1f io_plot=%.1f io_f35_55=%.1f total=%.1f ms\n",
                     n_atoms, n_envs, n_centers, kxe, ((molpot_gpu_ok || fused_gpu_ok) ? 1 : 0),
                     final_backend, precision_mode,
                     g_last_phagen_stats.molpot_gpu_envs.load(std::memory_order_relaxed), n_envs,
                     g_last_phagen_stats.cont_gpu_units.load(std::memory_order_relaxed), kxe * n_centers,
                     prof_ms(t_start, t_atom0), prof_ms(t_atom0, t_grid0),
                     prof_ms(t_grid0, t_dedup0), prof_ms(t_dedup0, t_csr0),
                     ms_csr, ms_molpot,
                     prof_ms(t_rs0, t_llmesh0), prof_ms(t_llmesh0, t_llmesh1),
                     ms_vxc, ms_vrel, ms_cont, ms_rad,
                     prof_ms(t_io0, t_plot0), prof_ms(t_plot0, t_f35_0), prof_ms(t_f35_0, t_end),
                     prof_ms(t_start, t_end));
    }

    *ifast_handled = 1;
}
