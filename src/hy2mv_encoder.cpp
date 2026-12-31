#include "hy2mv_encoder.h"
#include "trellis_model.h"
#include "trellis_sched.h"

#include "ggml.h"
#include "gguf.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "stb_image.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace trellis {
namespace {

using T = ggml_tensor;

constexpr const char* kEncPrefix = "conditioner.main_image_encoder.model.";
constexpr float kFaVScale = 1.0f / 256.0f;
constexpr int64_t kFaKvPad = 256;
constexpr int64_t kFaQPad = 64;
constexpr int64_t kFaMinTokens = 1024;
constexpr int64_t kDenseAttnTileBytes = 256ll * 1024 * 1024;
constexpr float kAngleTolDeg = 0.5f;

constexpr float kImageNetMean[3] = { 0.485f, 0.456f, 0.406f };
constexpr float kImageNetStd[3]  = { 0.229f, 0.224f, 0.225f };

bool env_flag_set(const char* name) {
    const char* v = std::getenv(name);
    return v && v[0] != '\0' && v[0] != '0';
}

// --- Minimal brace-scoped JSON extractors ---

std::string extract_json_object(const std::string& json, const std::string& key) {
    const std::string pat = "\"" + key + "\"";
    size_t pos = json.find(pat);
    while (pos != std::string::npos) {
        size_t p = pos + pat.size();
        while (p < json.size() && std::isspace((unsigned char)json[p])) ++p;
        if (p < json.size() && json[p] == ':') {
            ++p;
            while (p < json.size() && std::isspace((unsigned char)json[p])) ++p;
            if (p < json.size() && json[p] == '{') {
                const size_t start = p;
                int depth = 0;
                bool in_str = false;
                bool esc = false;
                for (; p < json.size(); ++p) {
                    const char ch = json[p];
                    if (in_str) {
                        if (esc) esc = false;
                        else if (ch == '\\') esc = true;
                        else if (ch == '"') in_str = false;
                        continue;
                    }
                    if (ch == '"') in_str = true;
                    else if (ch == '{') ++depth;
                    else if (ch == '}') {
                        --depth;
                        if (depth == 0) return json.substr(start, p - start + 1);
                    }
                }
                return {};
            }
        }
        pos = json.find(pat, pos + pat.size());
    }
    return {};
}

bool extract_json_double(const std::string& obj, const std::string& key, double& out) {
    const std::string pat = "\"" + key + "\"";
    size_t pos = obj.find(pat);
    while (pos != std::string::npos) {
        size_t p = pos + pat.size();
        while (p < obj.size() && std::isspace((unsigned char)obj[p])) ++p;
        if (p < obj.size() && obj[p] == ':') {
            ++p;
            while (p < obj.size() && std::isspace((unsigned char)obj[p])) ++p;
            if (p < obj.size()) {
                const char* beg = obj.c_str() + p;
                char* end = nullptr;
                const double val = std::strtod(beg, &end);
                if (end != beg && std::isfinite(val)) {
                    out = val;
                    return true;
                }
            }
        }
        pos = obj.find(pat, pos + pat.size());
    }
    return false;
}

bool extract_json_int(const std::string& obj, const std::string& key, int& out) {
    double v = 0.0;
    if (!extract_json_double(obj, key, v)) return false;
    out = (int)std::llround(v);
    return true;
}

std::string get_gguf_str(gguf_context* gguf, const char* key) {
    if (!gguf) return {};
    const int64_t k = gguf_find_key(gguf, key);
    if (k < 0 || gguf_get_kv_type(gguf, k) != GGUF_TYPE_STRING) return {};
    const char* s = gguf_get_val_str(gguf, k);
    return s ? std::string(s) : std::string{};
}

// --- Image resizing helpers matching OpenCV INTER_AREA / INTER_CUBIC and torchvision BILINEAR ---

struct StbiDeleter {
    void operator()(unsigned char* p) const { if (p) stbi_image_free(p); }
};

std::vector<uint8_t> resize_area_or_bilinear_rgba(
    const uint8_t* src, int src_w, int src_h,
    int y0, int x0, int crop_h, int crop_w,
    int dst_w, int dst_h) {
    std::vector<uint8_t> dst((size_t)dst_w * (size_t)dst_h * 4, 0);
    const bool downscale = (dst_w <= crop_w && dst_h <= crop_h);

    if (downscale) {
        // Exact box-area integration matching cv2.INTER_AREA for downsampling.
        const double scale_x = (double)crop_w / (double)dst_w;
        const double scale_y = (double)crop_h / (double)dst_h;
        for (int dy = 0; dy < dst_h; ++dy) {
            const double sy0 = dy * scale_y;
            const double sy1 = (dy + 1) * scale_y;
            const int iy0 = std::max(0, (int)std::floor(sy0));
            const int iy1 = std::min(crop_h, (int)std::ceil(sy1));
            for (int dx = 0; dx < dst_w; ++dx) {
                const double sx0 = dx * scale_x;
                const double sx1 = (dx + 1) * scale_x;
                const int ix0 = std::max(0, (int)std::floor(sx0));
                const int ix1 = std::min(crop_w, (int)std::ceil(sx1));
                double acc[4] = { 0.0, 0.0, 0.0, 0.0 };
                double wsum = 0.0;
                for (int sy = iy0; sy < iy1; ++sy) {
                    const double wy = std::min((double)(sy + 1), sy1) - std::max((double)sy, sy0);
                    const int ry = y0 + sy;
                    for (int sx = ix0; sx < ix1; ++sx) {
                        const double wx = std::min((double)(sx + 1), sx1) - std::max((double)sx, sx0);
                        const double wt = wx * wy;
                        const size_t si = ((size_t)ry * (size_t)src_w + (size_t)(x0 + sx)) * 4;
                        acc[0] += wt * src[si + 0];
                        acc[1] += wt * src[si + 1];
                        acc[2] += wt * src[si + 2];
                        acc[3] += wt * src[si + 3];
                        wsum += wt;
                    }
                }
                const size_t di = ((size_t)dy * (size_t)dst_w + (size_t)dx) * 4;
                const double inv = wsum > 0.0 ? 1.0 / wsum : 0.0;
                for (int c = 0; c < 4; ++c) {
                    const int v = (int)std::lround(acc[c] * inv);
                    dst[di + c] = (uint8_t)std::max(0, std::min(255, v));
                }
            }
        }
    } else {
        // Bilinear fallback when cropping smaller than target.
        for (int dy = 0; dy < dst_h; ++dy) {
            const double fy = ((dy + 0.5) * (double)crop_h / (double)dst_h) - 0.5;
            const int iy0 = std::max(0, std::min(crop_h - 1, (int)std::floor(fy)));
            const int iy1 = std::min(crop_h - 1, iy0 + 1);
            const double wy = std::max(0.0, std::min(1.0, fy - iy0));
            for (int dx = 0; dx < dst_w; ++dx) {
                const double fx = ((dx + 0.5) * (double)crop_w / (double)dst_w) - 0.5;
                const int ix0 = std::max(0, std::min(crop_w - 1, (int)std::floor(fx)));
                const int ix1 = std::min(crop_w - 1, ix0 + 1);
                const double wx = std::max(0.0, std::min(1.0, fx - ix0));
                const size_t i00 = ((size_t)(y0 + iy0) * src_w + (x0 + ix0)) * 4;
                const size_t i01 = ((size_t)(y0 + iy0) * src_w + (x0 + ix1)) * 4;
                const size_t i10 = ((size_t)(y0 + iy1) * src_w + (x0 + ix0)) * 4;
                const size_t i11 = ((size_t)(y0 + iy1) * src_w + (x0 + ix1)) * 4;
                const size_t di = ((size_t)dy * dst_w + dx) * 4;
                for (int c = 0; c < 4; ++c) {
                    const double top = src[i00 + c] * (1.0 - wx) + src[i01 + c] * wx;
                    const double bot = src[i10 + c] * (1.0 - wx) + src[i11 + c] * wx;
                    const int v = (int)std::lround(top * (1.0 - wy) + bot * wy);
                    dst[di + c] = (uint8_t)std::max(0, std::min(255, v));
                }
            }
        }
    }
    return dst;
}

inline double cubic_kernel_cv(double x) {
    // OpenCV INTER_CUBIC uses Keys cubic with A = -0.75.
    constexpr double A = -0.75;
    x = std::fabs(x);
    if (x <= 1.0) return ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0;
    if (x < 2.0)  return ((A * x - 5.0 * A) * x + 8.0 * A) * x - 4.0 * A;
    return 0.0;
}

// Separable bicubic resize for RGB uint8 matching cv2.INTER_CUBIC.
std::vector<uint8_t> resize_bicubic_rgb(
    const std::vector<uint8_t>& src, int src_w, int src_h, int dst_w, int dst_h) {
    if (src_w == dst_w && src_h == dst_h) return src;
    std::vector<float> tmp((size_t)src_h * (size_t)dst_w * 3, 0.0f);

    // Horizontal pass.
    const double sx_ratio = (double)src_w / (double)dst_w;
    std::vector<std::array<int, 4>> x_idx((size_t)dst_w);
    std::vector<std::array<double, 4>> x_wt((size_t)dst_w);
    for (int dx = 0; dx < dst_w; ++dx) {
        const double fx = (dx + 0.5) * sx_ratio - 0.5;
        const int base = (int)std::floor(fx);
        double wsum = 0.0;
        for (int k = 0; k < 4; ++k) {
            const int ix = std::max(0, std::min(src_w - 1, base - 1 + k));
            const double w = cubic_kernel_cv(fx - (base - 1 + k));
            x_idx[(size_t)dx][k] = ix;
            x_wt[(size_t)dx][k] = w;
            wsum += w;
        }
        const double inv = wsum != 0.0 ? 1.0 / wsum : 0.0;
        for (int k = 0; k < 4; ++k) x_wt[(size_t)dx][k] *= inv;
    }

    for (int y = 0; y < src_h; ++y) {
        const uint8_t* row = src.data() + (size_t)y * (size_t)src_w * 3;
        float* drow = tmp.data() + (size_t)y * (size_t)dst_w * 3;
        for (int dx = 0; dx < dst_w; ++dx) {
            double acc[3] = { 0.0, 0.0, 0.0 };
            for (int k = 0; k < 4; ++k) {
                const int ix = x_idx[(size_t)dx][k];
                const double w = x_wt[(size_t)dx][k];
                acc[0] += w * row[ix * 3 + 0];
                acc[1] += w * row[ix * 3 + 1];
                acc[2] += w * row[ix * 3 + 2];
            }
            drow[dx * 3 + 0] = (float)acc[0];
            drow[dx * 3 + 1] = (float)acc[1];
            drow[dx * 3 + 2] = (float)acc[2];
        }
    }

    // Vertical pass.
    std::vector<uint8_t> dst((size_t)dst_h * (size_t)dst_w * 3, 0);
    const double sy_ratio = (double)src_h / (double)dst_h;
    for (int dy = 0; dy < dst_h; ++dy) {
        const double fy = (dy + 0.5) * sy_ratio - 0.5;
        const int base = (int)std::floor(fy);
        int y_idx[4];
        double y_wt[4];
        double wsum = 0.0;
        for (int k = 0; k < 4; ++k) {
            y_idx[k] = std::max(0, std::min(src_h - 1, base - 1 + k));
            y_wt[k] = cubic_kernel_cv(fy - (base - 1 + k));
            wsum += y_wt[k];
        }
        const double inv = wsum != 0.0 ? 1.0 / wsum : 0.0;
        for (int k = 0; k < 4; ++k) y_wt[k] *= inv;

        uint8_t* drow = dst.data() + (size_t)dy * (size_t)dst_w * 3;
        for (int dx = 0; dx < dst_w; ++dx) {
            double acc[3] = { 0.0, 0.0, 0.0 };
            for (int k = 0; k < 4; ++k) {
                const float* srow = tmp.data() + ((size_t)y_idx[k] * (size_t)dst_w + (size_t)dx) * 3;
                const double w = y_wt[k];
                acc[0] += w * srow[0];
                acc[1] += w * srow[1];
                acc[2] += w * srow[2];
            }
            for (int c = 0; c < 3; ++c) {
                const int v = (int)std::lround(acc[c]);
                drow[dx * 3 + c] = (uint8_t)std::max(0, std::min(255, v));
            }
        }
    }
    return dst;
}

// Bilinear resize with antialias support when downsampling, matching torchvision Resize(BILINEAR).
std::vector<float> resize_bilinear_chw(
    const std::vector<float>& src_rgb_hwc, int src_w, int src_h, int dst_w, int dst_h) {
    std::vector<float> dst((size_t)3 * (size_t)dst_h * (size_t)dst_w, 0.0f);
    const double scale_x = (double)src_w / (double)dst_w;
    const double scale_y = (double)src_h / (double)dst_h;
    const double support_x = scale_x > 1.0 ? scale_x : 1.0;
    const double support_y = scale_y > 1.0 ? scale_y : 1.0;
    const double inv_sup_x = 1.0 / support_x;
    const double inv_sup_y = 1.0 / support_y;

    for (int dy = 0; dy < dst_h; ++dy) {
        const double cy = (dy + 0.5) * scale_y - 0.5;
        const int iy0 = std::max(0, (int)std::ceil(cy - support_y));
        const int iy1 = std::min(src_h - 1, (int)std::floor(cy + support_y));
        for (int dx = 0; dx < dst_w; ++dx) {
            const double cx = (dx + 0.5) * scale_x - 0.5;
            const int ix0 = std::max(0, (int)std::ceil(cx - support_x));
            const int ix1 = std::min(src_w - 1, (int)std::floor(cx + support_x));
            double acc[3] = { 0.0, 0.0, 0.0 };
            double wsum = 0.0;
            for (int sy = iy0; sy <= iy1; ++sy) {
                const double wy = std::max(0.0, 1.0 - std::fabs((sy - cy) * inv_sup_y));
                for (int sx = ix0; sx <= ix1; ++sx) {
                    const double wx = std::max(0.0, 1.0 - std::fabs((sx - cx) * inv_sup_x));
                    const double w = wx * wy;
                    const size_t si = ((size_t)sy * (size_t)src_w + (size_t)sx) * 3;
                    acc[0] += w * src_rgb_hwc[si + 0];
                    acc[1] += w * src_rgb_hwc[si + 1];
                    acc[2] += w * src_rgb_hwc[si + 2];
                    wsum += w;
                }
            }
            const double inv = wsum > 0.0 ? 1.0 / wsum : 0.0;
            for (int c = 0; c < 3; ++c) {
                const double v = acc[c] * inv;
                dst[((size_t)c * (size_t)dst_h + (size_t)dy) * (size_t)dst_w + (size_t)dx] =
                    (float)((v - kImageNetMean[c]) / kImageNetStd[c]);
            }
        }
    }
    return dst;
}

// --- GGML graph primitives ---

T* linear(ggml_context* c, const Model& m, const std::string& name, T* x) {
    T* w = m.get(name + ".weight");
    if (w->ne[0] != x->ne[0]) {
        throw std::runtime_error(
            "hy2mv_encoder: " + name + ".weight expects input width " +
            std::to_string(w->ne[0]) + ", got " + std::to_string(x->ne[0]));
    }
    T* y = ggml_mul_mat(c, w, x);
    if (T* b = m.try_get(name + ".bias")) y = ggml_add(c, y, b);
    return y;
}

T* layernorm_affine(ggml_context* c, const Model& m, const std::string& name, T* x, float eps) {
    T* n = ggml_norm(c, x, eps);
    n = ggml_mul(c, n, m.get(name + ".weight"));
    return ggml_add(c, n, m.get(name + ".bias"));
}

T* build_fa_pad_mask(ggml_context* c, int64_t L) {
    const int64_t Lk_pad = ((L + kFaKvPad - 1) / kFaKvPad) * kFaKvPad;
    if (Lk_pad == L) return nullptr;
    const int64_t Lq_pad = ((L + kFaQPad - 1) / kFaQPad) * kFaQPad;
    T* sh = ggml_arange(c, 0.5f - (float)L, (float)Lk_pad - (float)L + 0.5f, 1.0f);
    T* col = ggml_scale(c, ggml_step(c, sh), -30000.0f);
    T* col_f16 = ggml_cast(c, ggml_reshape_2d(c, col, Lk_pad, 1), GGML_TYPE_F16);
    return ggml_repeat(c, col_f16, ggml_new_tensor_2d(c, GGML_TYPE_F16, Lk_pad, Lq_pad));
}

// q, k, v: [HD, NH, L] -> [D, L]
T* sdpa_dense(ggml_context* c, T* q, T* k, T* v, int64_t D, int64_t NH, int64_t HD) {
    const int64_t L = q->ne[2];
    const float scale = 1.0f / std::sqrt((float)HD);
    T* q2 = ggml_cont(c, ggml_permute(c, q, 0, 2, 1, 3)); // [HD, L, NH]
    T* k2 = ggml_cont(c, ggml_permute(c, k, 0, 2, 1, 3)); // [HD, L, NH]
    T* v2 = ggml_cont(c, ggml_permute(c, v, 1, 2, 0, 3)); // [L, HD, NH]

    const int64_t row_bytes = L * NH * (int64_t)sizeof(float);
    const int64_t max_q = std::max<int64_t>(1, kDenseAttnTileBytes / std::max<int64_t>(1, row_bytes));
    T* o = nullptr;
    if (L <= max_q) {
        T* kq = ggml_soft_max_ext(c, ggml_mul_mat(c, k2, q2), nullptr, scale, 0.0f);
        o = ggml_mul_mat(c, v2, kq);
    } else {
        for (int64_t q0 = 0; q0 < L; q0 += max_q) {
            const int64_t nq = std::min(max_q, L - q0);
            T* qc = ggml_cont(c, ggml_view_3d(c, q2, HD, nq, NH,
                                              q2->nb[1], q2->nb[2],
                                              (size_t)q0 * q2->nb[1]));
            T* kq = ggml_soft_max_ext(c, ggml_mul_mat(c, k2, qc), nullptr, scale, 0.0f);
            T* oc = ggml_mul_mat(c, v2, kq);
            o = o ? ggml_concat(c, o, oc, 1) : oc;
        }
    }
    o = ggml_cont(c, ggml_permute(c, o, 0, 2, 1, 3));
    return ggml_reshape_2d(c, o, D, L);
}

T* sdpa_fa(ggml_context* c, T* q, T* k, T* v, int64_t D, int64_t HD, T* fa_mask) {
    const int64_t L = q->ne[2];
    const float scale = 1.0f / std::sqrt((float)HD);
    const int64_t pad = (kFaKvPad - (L % kFaKvPad)) % kFaKvPad;
    auto prep_kv = [&](T* x) -> T* {
        T* p = ggml_cont(c, ggml_permute(c, x, 0, 2, 1, 3));
        if (pad) p = ggml_pad(c, p, 0, (int)pad, 0, 0);
        return ggml_cast(c, p, GGML_TYPE_BF16);
    };
    T* qf = ggml_cont(c, ggml_permute(c, q, 0, 2, 1, 3));
    if (qf->type != GGML_TYPE_F32) qf = ggml_cast(c, qf, GGML_TYPE_F32);
    T* kf = prep_kv(k);
    T* vf = prep_kv(ggml_scale(c, v, kFaVScale));
    T* out = ggml_flash_attn_ext(c, qf, kf, vf, fa_mask, scale, 0.0f, 0.0f);
    ggml_prec_set_acc(out, GGML_PREC_F32);
    out = ggml_scale(c, out, 1.0f / kFaVScale);
    return ggml_reshape_2d(c, out, D, L);
}

struct EncGraph {
    ggml_context* ctx = nullptr;
    ggml_cgraph* graph = nullptr;
    T* img_in = nullptr;
    T* output = nullptr;
    GraphExec exec;

    explicit EncGraph(const Model& m) : exec(m) {}
    ~EncGraph() {
        if (ctx) ggml_free(ctx);
    }
    EncGraph(const EncGraph&) = delete;
    EncGraph& operator=(const EncGraph&) = delete;
};

std::unique_ptr<EncGraph> build_encoder_graph(const Model& m, const HY2MVEncoderConfig& cfg, int S) {
    if (S <= 0 || S % cfg.patch_size != 0) {
        throw std::invalid_argument("hy2mv_encoder: image_size must be a positive multiple of patch_size");
    }
    if (cfg.hidden_size <= 0 || cfg.num_heads <= 0 || cfg.hidden_size % cfg.num_heads != 0) {
        throw std::invalid_argument("hy2mv_encoder: invalid hidden_size / num_heads");
    }
    const int64_t D = cfg.hidden_size;
    const int64_t M = cfg.mlp_hidden_dim;
    const int64_t NH = cfg.num_heads;
    const int64_t HD = D / NH;
    const int64_t grid = S / cfg.patch_size;
    const int64_t n_patches = grid * grid;
    const int64_t n_tok = n_patches + 1; // CLS + patches
    const int n_layers = cfg.max_layers >= 0
                             ? std::min(cfg.max_layers, cfg.num_hidden_layers)
                             : cfg.num_hidden_layers;

    T* pos_full = m.get(std::string(kEncPrefix) + "embeddings.position_embeddings");
    if (n_tok > pos_full->ne[1]) {
        throw std::invalid_argument("hy2mv_encoder: image produces more tokens than position_embeddings");
    }

    // On CPU, ggml_compute_forward_flash_attn_ext takes the un-tiled scalar fallback for
    // BF16 K/V (slow, and where trellis-cli hit SIGSEGV error 14/15 at 0xa84d0 in DiT and
    // ShapeVAE). Use tiled F32 sdpa_dense on CPU; keep FlashAttention on GPU unchanged.
    const bool no_fa = env_flag_set("TRELLIS_NOFA") || ggml_backend_is_cpu(m.backend);
    const bool use_fa = !no_fa && (n_tok > kFaMinTokens);

    int64_t attn_chunks = 1;
    if (!use_fa) {
        const int64_t row_bytes = n_tok * NH * (int64_t)sizeof(float);
        const int64_t max_q = std::max<int64_t>(1, kDenseAttnTileBytes / std::max<int64_t>(1, row_bytes));
        attn_chunks = (n_tok + max_q - 1) / max_q;
    }
    const size_t est_tensors = 512 + (size_t)n_layers * (80 + (size_t)attn_chunks * 10);
    const size_t max_nodes = std::max<size_t>(16384, est_tensors * 2);
    const size_t meta_bytes =
        ggml_tensor_overhead() * est_tensors +
        ggml_graph_overhead_custom(max_nodes, false) +
        (1u << 20);

    std::unique_ptr<EncGraph> eg(new EncGraph(m));
    eg->ctx = ggml_init({ meta_bytes, nullptr, true });
    if (!eg->ctx) throw std::runtime_error("hy2mv_encoder: failed to allocate ggml context");
    ggml_context* c = eg->ctx;

    eg->img_in = ggml_new_tensor_4d(c, GGML_TYPE_F32, S, S, 3, 1);
    ggml_set_input(eg->img_in);
    T* fa_mask = use_fa ? build_fa_pad_mask(c, n_tok) : nullptr;

    // Patch embedding conv2d: [S,S,3,1] * [14,14,3,1536] -> [grid,grid,1536,1] -> [1536, n_patches]
    const std::string ep = std::string(kEncPrefix) + "embeddings.";
    T* pe = ggml_conv_2d(c, m.get(ep + "patch_embeddings.projection.weight"),
                         eg->img_in, cfg.patch_size, cfg.patch_size, 0, 0, 1, 1);
    pe = ggml_cont(c, ggml_permute(c, pe, 1, 2, 0, 3));
    pe = ggml_reshape_2d(c, pe, D, n_patches);
    pe = ggml_add(c, pe, m.get(ep + "patch_embeddings.projection.bias"));

    T* cls = ggml_cast(c, ggml_reshape_2d(c, m.get(ep + "cls_token"), D, 1), GGML_TYPE_F32);
    T* x = ggml_concat(c, cls, pe, 1); // [D, n_tok]

    T* pos = ggml_reshape_2d(c, pos_full, D, pos_full->ne[1]);
    if (n_tok < pos_full->ne[1]) {
        pos = ggml_cont(c, ggml_view_2d(c, pos, D, n_tok, pos->nb[1], 0));
    }
    pos = ggml_cast(c, pos, GGML_TYPE_F32);
    x = ggml_add(c, x, pos);

    for (int i = 0; i < n_layers; ++i) {
        const std::string b = std::string(kEncPrefix) + "encoder.layer." + std::to_string(i);
        T* h = layernorm_affine(c, m, b + ".norm1", x, cfg.layer_norm_eps);

        T* q = ggml_reshape_3d(c, linear(c, m, b + ".attention.attention.query", h), HD, NH, n_tok);
        T* k = ggml_reshape_3d(c, linear(c, m, b + ".attention.attention.key", h), HD, NH, n_tok);
        T* v = ggml_reshape_3d(c, linear(c, m, b + ".attention.attention.value", h), HD, NH, n_tok);

        T* attn = use_fa ? sdpa_fa(c, q, k, v, D, HD, fa_mask)
                         : sdpa_dense(c, q, k, v, D, NH, HD);
        T* o = linear(c, m, b + ".attention.output.dense", attn);
        o = ggml_mul(c, o, m.get(b + ".layer_scale1.lambda1"));
        x = ggml_add(c, x, o);

        h = layernorm_affine(c, m, b + ".norm2", x, cfg.layer_norm_eps);
        // HuggingFace Dinov2SwiGLUFFN: x1, x2 = weights_in(h).chunk(2, -1); weights_out(silu(x1) * x2)
        T* x12 = linear(c, m, b + ".mlp.weights_in", h);
        T* x1 = ggml_cont(c, ggml_view_2d(c, x12, M, n_tok, x12->nb[1], 0));
        T* x2 = ggml_cont(c, ggml_view_2d(c, x12, M, n_tok, x12->nb[1], (size_t)M * x12->nb[0]));
        T* mlp = linear(c, m, b + ".mlp.weights_out", ggml_mul(c, ggml_silu(c, x1), x2));
        mlp = ggml_mul(c, mlp, m.get(b + ".layer_scale2.lambda1"));
        x = ggml_add(c, x, mlp);
    }

    x = layernorm_affine(c, m, std::string(kEncPrefix) + "layernorm", x, cfg.layer_norm_eps);
    if (!cfg.use_cls_token) {
        x = ggml_cont(c, ggml_view_2d(c, x, D, n_patches, x->nb[1], x->nb[1]));
    }
    eg->output = x;
    ggml_set_output(eg->output);

    eg->graph = ggml_new_graph_custom(c, max_nodes, false);
    ggml_build_forward_expand(eg->graph, eg->output);
    if (!eg->exec.alloc(eg->graph)) {
        throw std::runtime_error("hy2mv_encoder: graph alloc failed: " +
                                 describe_alloc_failure(m.backend, eg->graph));
    }
    return eg;
}

} // namespace

HY2MVEncoderConfig hy2mv_parse_encoder_config(const Model& model) {
    HY2MVEncoderConfig cfg;
    const std::string comp_json = get_gguf_str(model.gguf, "hy2mv.component_config_json");
    const std::string full_json = get_gguf_str(model.gguf, "hy2mv.config_json");

    if (!comp_json.empty()) {
        std::string enc_cfg = extract_json_object(comp_json, "config");
        if (!enc_cfg.empty()) {
            extract_json_int(enc_cfg, "hidden_size", cfg.hidden_size);
            extract_json_int(enc_cfg, "num_attention_heads", cfg.num_heads);
            extract_json_int(enc_cfg, "num_hidden_layers", cfg.num_hidden_layers);
            extract_json_int(enc_cfg, "patch_size", cfg.patch_size);
            extract_json_int(enc_cfg, "image_size", cfg.image_size);
            double eps = 0.0;
            if (extract_json_double(enc_cfg, "layer_norm_eps", eps) && eps > 0.0) {
                cfg.layer_norm_eps = (float)eps;
            }
        }
    }
    if (!full_json.empty()) {
        const std::string ip = extract_json_object(full_json, "image_processor");
        if (!ip.empty()) {
            std::string ip_params = extract_json_object(ip, "params");
            if (ip_params.empty()) ip_params = ip;
            extract_json_int(ip_params, "size", cfg.proc_size);
            double br = 0.0;
            if (extract_json_double(ip_params, "border_ratio", br) && br >= 0.0 && br < 1.0) {
                cfg.border_ratio = (float)br;
            }
        }
    }

    // Derive SwiGLU inner width directly from the loaded tensor when available.
    if (T* w_out = model.try_get(std::string(kEncPrefix) + "encoder.layer.0.mlp.weights_out.weight")) {
        cfg.mlp_hidden_dim = (int)w_out->ne[0];
    }
    return cfg;
}

int hy2mv_view_index(const ViewSpec& view) {
    if (!std::isfinite(view.az_deg) || !std::isfinite(view.el_deg)) {
        throw std::invalid_argument("hy2mv_encoder: non-finite view angles");
    }
    if (std::fabs(view.el_deg) > kAngleTolDeg) {
        throw std::invalid_argument(
            "hy2mv_encoder: unsupported elevation " + std::to_string(view.el_deg) +
            " deg (HY2MV only supports el=0)");
    }
    float az = std::fmod(view.az_deg, 360.0f);
    if (az < 0.0f) az += 360.0f;

    // TRELLIS convention: 0=front, 90=right, 180=back, 270=left.
    // HY2MV MVImageProcessorV2 view2idx: 0=front, 1=left, 2=back, 3=right.
    if (std::fabs(az - 0.0f) <= kAngleTolDeg || std::fabs(az - 360.0f) <= kAngleTolDeg) return 0; // front
    if (std::fabs(az - 270.0f) <= kAngleTolDeg) return 1; // left
    if (std::fabs(az - 180.0f) <= kAngleTolDeg) return 2; // back
    if (std::fabs(az - 90.0f) <= kAngleTolDeg) return 3;  // right

    throw std::invalid_argument(
        "hy2mv_encoder: unsupported azimuth " + std::to_string(view.az_deg) +
        " deg (expected 0=front, 90=right, 180=back, 270=left)");
}

std::vector<std::pair<int, ViewSpec>> hy2mv_order_views(const std::vector<ViewSpec>& views) {
    if (views.empty()) {
        throw std::invalid_argument("hy2mv_encoder: views list is empty");
    }
    if (views.size() > 4) {
        throw std::invalid_argument(
            "hy2mv_encoder: at most 4 views supported, got " + std::to_string(views.size()));
    }

    bool seen[4] = { false, false, false, false };
    std::vector<std::pair<int, ViewSpec>> ordered;
    ordered.reserve(views.size());
    for (const ViewSpec& v : views) {
        const int idx = hy2mv_view_index(v);
        if (seen[idx]) {
            throw std::invalid_argument(
                "hy2mv_encoder: duplicate view index " + std::to_string(idx));
        }
        seen[idx] = true;
        ordered.emplace_back(idx, v);
    }
    std::sort(ordered.begin(), ordered.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    return ordered;
}

std::vector<float> hy2mv_view_embeddings(int hidden_size, int view_num) {
    if (hidden_size <= 0 || hidden_size % 2 != 0 || view_num <= 0) {
        throw std::invalid_argument("hy2mv_view_embeddings: invalid dimensions");
    }
    const int half = hidden_size / 2;
    std::vector<double> omega((size_t)half);
    for (int d = 0; d < half; ++d) {
        omega[(size_t)d] = 1.0 / std::pow(10000.0, (double)d / (double)half);
    }
    std::vector<float> out((size_t)view_num * (size_t)hidden_size, 0.0f);
    for (int v = 0; v < view_num; ++v) {
        const double pos = (double)v;
        float* row = out.data() + (size_t)v * (size_t)hidden_size;
        // DinoImageEncoderMV uses [sin, cos] ordering (opposite of DiT timestep_embedding).
        for (int d = 0; d < half; ++d) {
            const double ang = pos * omega[(size_t)d];
            row[d] = (float)std::sin(ang);
            row[half + d] = (float)std::cos(ang);
        }
    }
    return out;
}

std::vector<float> hy2mv_preprocess_image(
    const std::string& path,
    int proc_size,
    int image_size,
    float border_ratio, const ViewCanvas* canvas) {
    if (path.empty()) throw std::invalid_argument("hy2mv_preprocess_image: empty image path");
    if (proc_size <= 0 || image_size <= 0) {
        throw std::invalid_argument("hy2mv_preprocess_image: invalid target size");
    }
    if (border_ratio < 0.0f || border_ratio >= 1.0f) {
        throw std::invalid_argument("hy2mv_preprocess_image: border_ratio must be in [0, 1)");
    }

    int W = 0, H = 0, ch = 0;
    std::unique_ptr<unsigned char, StbiDeleter> file;
    if (canvas) W = H = canvas->side;
    else file.reset(stbi_load(path.c_str(), &W, &H, &ch, 4));
    const auto* raw = canvas ? canvas->rgba.data() : file.get();
    if (!raw || W <= 0 || H <= 0) {
        throw std::runtime_error("hy2mv_preprocess_image: failed to load image '" + path + "'");
    }

    // Bounding box of non-zero alpha (matches ImageProcessorV2.recenter).
    int r_min = H, r_max = -1, c_min = W, c_max = -1;
    for (int y = 0; y < H; ++y) {
        const uint8_t* row = raw + (size_t)y * (size_t)W * 4;
        for (int x = 0; x < W; ++x) {
            if (row[x * 4 + 3] > 0) {
                r_min = std::min(r_min, y);
                r_max = std::max(r_max, y);
                c_min = std::min(c_min, x);
                c_max = std::max(c_max, x);
            }
        }
    }
    if (r_max < r_min || c_max < c_min) {
        throw std::invalid_argument("hy2mv_preprocess_image: input image is empty (all alpha=0): " + path);
    }

    const int h = r_max - r_min;
    const int w = c_max - c_min;
    if (h <= 0 || w <= 0) {
        throw std::invalid_argument("hy2mv_preprocess_image: input image bounding box is empty: " + path);
    }

    const int size = std::max(H, W);
    const int desired_size = std::max(1, (int)((double)size * (1.0 - (double)border_ratio)));
    const double scale = (double)desired_size / (double)std::max(h, w);
    const int h2 = std::max(1, std::min(size, (int)((double)h * scale)));
    const int w2 = std::max(1, std::min(size, (int)((double)w * scale)));
    const int y2_min = (size - h2) / 2;
    const int x2_min = (size - w2) / 2;

    const std::vector<uint8_t> cropped =
        resize_area_or_bilinear_rgba(raw, W, H, r_min, c_min, h, w, w2, h2);

    // Composite centered crop over white background (255, 255, 255).
    std::vector<uint8_t> canvas_rgb((size_t)size * (size_t)size * 3, 255);
    for (int y = 0; y < h2; ++y) {
        const uint8_t* srow = cropped.data() + (size_t)y * (size_t)w2 * 4;
        uint8_t* drow = canvas_rgb.data() + ((size_t)(y2_min + y) * (size_t)size + (size_t)x2_min) * 3;
        for (int x = 0; x < w2; ++x) {
            const float a = (float)srow[x * 4 + 3] / 255.0f;
            for (int c = 0; c < 3; ++c) {
                const float val = (float)srow[x * 4 + c] * a + 255.0f * (1.0f - a);
                const int iv = (int)std::lround(val);
                drow[x * 3 + c] = (uint8_t)std::max(0, std::min(255, iv));
            }
        }
    }

    // Match MVImageProcessorV2 (bicubic -> proc_size) then DinoImageEncoder (bilinear -> image_size + Normalize).
    const std::vector<uint8_t> rgb_proc = resize_bicubic_rgb(canvas_rgb, size, size, proc_size, proc_size);
    std::vector<float> rgb_f32(rgb_proc.size());
    for (size_t i = 0; i < rgb_proc.size(); ++i) rgb_f32[i] = (float)rgb_proc[i] / 255.0f;
    return resize_bilinear_chw(rgb_f32, proc_size, proc_size, image_size, image_size);
}

std::vector<float> hy2mv_encode_chw(
    const Model& model,
    const std::vector<float>& chw,
    int image_size,
    const HY2MVEncoderConfig* cfg_override) {
    const HY2MVEncoderConfig cfg = cfg_override ? *cfg_override : hy2mv_parse_encoder_config(model);
    if (chw.size() != (size_t)3 * (size_t)image_size * (size_t)image_size) {
        throw std::invalid_argument("hy2mv_encode_chw: input CHW buffer size mismatch");
    }

    std::unique_ptr<EncGraph> eg = build_encoder_graph(model, cfg, image_size);
    ggml_backend_tensor_set(eg->img_in, chw.data(), 0, chw.size() * sizeof(float));
    if (eg->exec.compute(eg->graph, "hy2mv_dinov2") != GGML_STATUS_SUCCESS) {
        throw std::runtime_error("hy2mv_encode_chw: compute failed");
    }
    return tensor_to_f32(eg->output);
}

std::vector<float> hy2mv_encode(
    const Model& model,
    const std::vector<ViewSpec>& views) {
    const HY2MVEncoderConfig cfg = hy2mv_parse_encoder_config(model);
    const std::vector<std::pair<int, ViewSpec>> ordered = hy2mv_order_views(views);
    const std::vector<float> view_emb = hy2mv_view_embeddings(cfg.hidden_size, cfg.view_num);

    const int S = cfg.image_size;
    const int n_patches = (S / cfg.patch_size) * (S / cfg.patch_size);
    const int n_tok = cfg.use_cls_token ? (n_patches + 1) : n_patches;
    const int D = cfg.hidden_size;

    std::unique_ptr<EncGraph> eg = build_encoder_graph(model, cfg, S);
    std::vector<float> out;
    out.reserve(ordered.size() * (size_t)n_tok * (size_t)D);

    for (const auto& entry : ordered) {
        const int v_idx = entry.first;
        const ViewSpec& spec = entry.second;
        if (v_idx < 0 || v_idx >= cfg.view_num) {
            throw std::invalid_argument("hy2mv_encode: view index out of range");
        }
        const std::vector<float> chw =
            hy2mv_preprocess_image(spec.image, cfg.proc_size, S, cfg.border_ratio, spec.canvas.get());
        ggml_backend_tensor_set(eg->img_in, chw.data(), 0, chw.size() * sizeof(float));
        if (eg->exec.compute(eg->graph, "hy2mv_dinov2") != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("hy2mv_encode: compute failed for view '" + spec.image + "'");
        }
        std::vector<float> feat = tensor_to_f32(eg->output);
        if (feat.size() != (size_t)n_tok * (size_t)D) {
            throw std::runtime_error("hy2mv_encode: unexpected output tensor size");
        }
        const float* ve = view_emb.data() + (size_t)v_idx * (size_t)D;
        for (int t = 0; t < n_tok; ++t) {
            float* row = feat.data() + (size_t)t * (size_t)D;
            for (int d = 0; d < D; ++d) row[d] += ve[d];
        }
        out.insert(out.end(), feat.begin(), feat.end());
    }
    return out;
}

} // namespace trellis
