#include "hy2mv_dit.h"
#include "trellis_model.h"
#include "trellis_sched.h"

#include "ggml.h"
#include "gguf.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace trellis {
namespace {

using T = ggml_tensor;

constexpr float kNormEps = 1e-6f;
constexpr float kFaVScale = 1.0f / 256.0f;
constexpr int64_t kFaKvPad = 256;
constexpr int64_t kFaQPad = 64;
constexpr int64_t kFaMinTokens = 1024;
constexpr int64_t kDenseAttnTileBytes = 256ll * 1024 * 1024;
constexpr const char* kPrefix = "model.";

std::string shape_str(const T* t) {
    std::string s = "[";
    for (int i = 0; i < GGML_MAX_DIMS && (i == 0 || t->ne[i] > 1); ++i) {
        if (i) s += ", ";
        s += std::to_string(t->ne[i]);
    }
    return s + "]";
}

bool env_flag_set(const char* name) {
    const char* v = std::getenv(name);
    return v && v[0] != '\0' && v[0] != '0';
}

// --- Minimal brace-scoped JSON value extractors (no external dependency) ---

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
                        if (esc) {
                            esc = false;
                        } else if (ch == '\\') {
                            esc = true;
                        } else if (ch == '"') {
                            in_str = false;
                        }
                        continue;
                    }
                    if (ch == '"') {
                        in_str = true;
                    } else if (ch == '{') {
                        ++depth;
                    } else if (ch == '}') {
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

bool extract_json_bool(const std::string& obj, const std::string& key, bool& out) {
    const std::string pat = "\"" + key + "\"";
    size_t pos = obj.find(pat);
    while (pos != std::string::npos) {
        size_t p = pos + pat.size();
        while (p < obj.size() && std::isspace((unsigned char)obj[p])) ++p;
        if (p < obj.size() && obj[p] == ':') {
            ++p;
            while (p < obj.size() && std::isspace((unsigned char)obj[p])) ++p;
            if (obj.compare(p, 4, "true") == 0) { out = true; return true; }
            if (obj.compare(p, 5, "false") == 0) { out = false; return true; }
        }
        pos = obj.find(pat, pos + pat.size());
    }
    return false;
}

std::string get_gguf_str(gguf_context* gguf, const char* key) {
    if (!gguf) return {};
    const int64_t k = gguf_find_key(gguf, key);
    if (k < 0 || gguf_get_kv_type(gguf, k) != GGUF_TYPE_STRING) return {};
    const char* s = gguf_get_val_str(gguf, k);
    return s ? std::string(s) : std::string{};
}

// --- GGML graph building primitives ---

T* linear(ggml_context* c, const Model& m, const std::string& name, T* x) {
    T* w = m.get(name + ".weight");
    if (w->ne[0] != x->ne[0]) {
        throw std::runtime_error(
            "hy2mv_dit: " + name + ".weight expects input width " +
            std::to_string(w->ne[0]) + ", got " + std::to_string(x->ne[0]) +
            " (weight ne=" + shape_str(w) + ", input ne=" + shape_str(x) + ")");
    }
    T* y = ggml_mul_mat(c, w, x);
    if (T* b = m.try_get(name + ".bias")) {
        y = ggml_add(c, y, b);
    }
    return y;
}

T* rms_norm_scaled(ggml_context* c, T* x, const Model& m, const std::string& scale_name) {
    T* n = ggml_rms_norm(c, x, kNormEps);
    return ggml_mul(c, n, m.get(scale_name));
}

T* ada_modulate(ggml_context* c, T* x, T* shift, T* scale) {
    // Computes (1 + scale) * LayerNorm(x) + shift without extra constant tensors.
    T* n = ggml_norm(c, x, kNormEps);
    T* modulated = ggml_add(c, n, ggml_mul(c, n, scale));
    return ggml_add(c, modulated, shift);
}

T* chunk_1d(ggml_context* c, T* vec, int idx, int64_t width) {
    T* v = ggml_view_1d(c, vec, width, (size_t)idx * (size_t)width * vec->nb[0]);
    return ggml_reshape_2d(c, ggml_cont(c, v), width, 1);
}

T* mlp_embedder(ggml_context* c, const Model& m, const std::string& name, T* x) {
    T* h = linear(c, m, name + ".in_layer", x);
    h = ggml_silu(c, h);
    return linear(c, m, name + ".out_layer", h);
}

struct Mod3 {
    T* shift;
    T* scale;
    T* gate;
};

struct Mod6 {
    Mod3 attn;
    Mod3 mlp;
};

Mod6 modulation_double(ggml_context* c, const Model& m, const std::string& name, T* vec, int64_t D) {
    T* out = linear(c, m, name + ".lin", ggml_silu(c, vec));
    return {
        { chunk_1d(c, out, 0, D), chunk_1d(c, out, 1, D), chunk_1d(c, out, 2, D) },
        { chunk_1d(c, out, 3, D), chunk_1d(c, out, 4, D), chunk_1d(c, out, 5, D) }
    };
}

Mod3 modulation_single(ggml_context* c, const Model& m, const std::string& name, T* vec, int64_t D) {
    T* out = linear(c, m, name + ".lin", ggml_silu(c, vec));
    return { chunk_1d(c, out, 0, D), chunk_1d(c, out, 1, D), chunk_1d(c, out, 2, D) };
}

struct QKV {
    T* q; // [HD, NH, L]
    T* k; // [HD, NH, L]
    T* v; // [HD, NH, L]
};

// Packed linear output qkv[3*D, L] has PyTorch layout (K=3, H=NH, D=HD) in the last dim,
// which maps to GGML ne=[HD, NH, 3, L].
QKV split_and_norm_qkv(ggml_context* c, const Model& m, const std::string& norm_prefix,
                       T* qkv, int64_t HD, int64_t NH, int64_t L) {
    T* qkv4 = ggml_reshape_4d(c, qkv, HD, NH, 3, L);
    auto slice_k = [&](int s) -> T* {
        T* view = ggml_view_4d(c, qkv4, HD, NH, 1, L,
                               qkv4->nb[1], qkv4->nb[2], qkv4->nb[3],
                               (size_t)s * qkv4->nb[2]);
        return ggml_reshape_3d(c, ggml_cont(c, view), HD, NH, L);
    };
    T* q = rms_norm_scaled(c, slice_k(0), m, norm_prefix + ".query_norm.scale");
    T* k = rms_norm_scaled(c, slice_k(1), m, norm_prefix + ".key_norm.scale");
    T* v = slice_k(2);
    return { q, k, v };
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
        o = ggml_mul_mat(c, v2, kq); // [HD, L, NH]
    } else {
        for (int64_t q0 = 0; q0 < L; q0 += max_q) {
            const int64_t nq = std::min(max_q, L - q0);
            T* qc = ggml_cont(c, ggml_view_3d(c, q2, HD, nq, NH,
                                              q2->nb[1], q2->nb[2],
                                              (size_t)q0 * q2->nb[1]));
            T* kq = ggml_soft_max_ext(c, ggml_mul_mat(c, k2, qc), nullptr, scale, 0.0f);
            T* oc = ggml_mul_mat(c, v2, kq); // [HD, nq, NH]
            o = o ? ggml_concat(c, o, oc, 1) : oc;
        }
    }
    o = ggml_cont(c, ggml_permute(c, o, 0, 2, 1, 3)); // [HD, NH, L]
    return ggml_reshape_2d(c, o, D, L);
}

// q, k, v: [HD, NH, L] -> [D, L] using ggml FlashAttention with BF16 K/V and F32 accumulation.
T* sdpa_fa(ggml_context* c, T* q, T* k, T* v, int64_t D, int64_t HD, T* fa_mask) {
    const int64_t L = q->ne[2];
    const float scale = 1.0f / std::sqrt((float)HD);
    const int64_t pad = (kFaKvPad - (L % kFaKvPad)) % kFaKvPad;

    auto prep_kv = [&](T* x) -> T* {
        T* p = ggml_cont(c, ggml_permute(c, x, 0, 2, 1, 3)); // [HD, L, NH]
        if (pad) p = ggml_pad(c, p, 0, (int)pad, 0, 0);
        return ggml_cast(c, p, GGML_TYPE_BF16);
    };

    T* qf = ggml_cont(c, ggml_permute(c, q, 0, 2, 1, 3)); // [HD, L, NH]
    if (qf->type != GGML_TYPE_F32) qf = ggml_cast(c, qf, GGML_TYPE_F32);
    T* kf = prep_kv(k);
    T* vf = prep_kv(ggml_scale(c, v, kFaVScale));
    T* out = ggml_flash_attn_ext(c, qf, kf, vf, fa_mask, scale, 0.0f, 0.0f); // [HD, NH, L]
    ggml_prec_set_acc(out, GGML_PREC_F32);
    out = ggml_scale(c, out, 1.0f / kFaVScale);
    return ggml_reshape_2d(c, out, D, L);
}

T* sdpa(ggml_context* c, T* q, T* k, T* v, int64_t D, int64_t NH, int64_t HD,
        bool use_fa, T* fa_mask) {
    if (use_fa) return sdpa_fa(c, q, k, v, D, HD, fa_mask);
    return sdpa_dense(c, q, k, v, D, NH, HD);
}

T* gelu_mlp(ggml_context* c, const Model& m, const std::string& name, T* x) {
    T* h = linear(c, m, name + ".0", x);
    h = ggml_gelu(c, h); // tanh approximation in ggml
    return linear(c, m, name + ".2", h);
}

void validate_config(const HY2MVConfig& cfg) {
    if (cfg.in_channels <= 0 || cfg.out_channels <= 0 || cfg.context_in_dim <= 0) {
        throw std::invalid_argument("hy2mv_dit: invalid channel dimensions in config");
    }
    if (cfg.hidden_size <= 0 || cfg.mlp_hidden_dim <= 0 || cfg.num_heads <= 0) {
        throw std::invalid_argument("hy2mv_dit: invalid transformer dimensions in config");
    }
    if (cfg.hidden_size % cfg.num_heads != 0) {
        throw std::invalid_argument("hy2mv_dit: hidden_size must be divisible by num_heads");
    }
    if (cfg.depth < 0 || cfg.depth_single_blocks < 0 || cfg.num_latents <= 0) {
        throw std::invalid_argument("hy2mv_dit: invalid depth or num_latents in config");
    }
    if (cfg.num_train_timesteps < 2 || cfg.pcm_timesteps < 1 ||
        cfg.num_train_timesteps < cfg.pcm_timesteps) {
        throw std::invalid_argument("hy2mv_dit: invalid scheduler parameters in config");
    }
}

struct HY2MVGraph {
    // Persistent inputs that survive across sampling steps without gallocr aliasing.
    ggml_context* persist_ctx = nullptr;
    ggml_backend_buffer* persist_buf = nullptr;
    T* context_in = nullptr;
    T* g_emb_in = nullptr;

    ggml_context* ctx = nullptr;
    ggml_cgraph* graph = nullptr;
    T* latents_in = nullptr;
    T* t_emb_in = nullptr;
    T* output = nullptr;
    GraphExec exec;

    explicit HY2MVGraph(const Model& m) : exec(m) {}
    ~HY2MVGraph() {
        if (ctx) ggml_free(ctx);
        if (persist_buf) ggml_backend_buffer_free(persist_buf);
        if (persist_ctx) ggml_free(persist_ctx);
    }

    HY2MVGraph(const HY2MVGraph&) = delete;
    HY2MVGraph& operator=(const HY2MVGraph&) = delete;
};

std::unique_ptr<HY2MVGraph> build_graph(const Model& m, const HY2MVConfig& cfg, int n_lat, int n_ctx) {
    validate_config(cfg);
    if (n_lat <= 0 || n_ctx <= 0) {
        throw std::invalid_argument("hy2mv_dit: n_lat and n_ctx must be positive");
    }

    const int n_double = cfg.max_double_blocks >= 0
                             ? std::min(cfg.max_double_blocks, cfg.depth)
                             : cfg.depth;
    const int n_single = cfg.max_single_blocks >= 0
                             ? std::min(cfg.max_single_blocks, cfg.depth_single_blocks)
                             : cfg.depth_single_blocks;

    const int64_t D = cfg.hidden_size;
    const int64_t M = cfg.mlp_hidden_dim;
    const int64_t NH = cfg.num_heads;
    const int64_t HD = D / NH;
    const int64_t L_tot = (int64_t)n_ctx + (int64_t)n_lat;

    // On CPU, ggml_compute_forward_flash_attn_ext takes the un-tiled scalar fallback for
    // BF16 K/V (slow, and where trellis-cli hit SIGSEGV error 14/15 at 0xa84d0 in both DiT
    // and ShapeVAE). Use tiled F32 sdpa_dense on CPU; keep FlashAttention on GPU unchanged.
    const bool no_fa = env_flag_set("TRELLIS_NOFA") || ggml_backend_is_cpu(m.backend);
    const bool use_fa = !no_fa && (L_tot > kFaMinTokens);

    // Estimate extra nodes if query-chunked dense SDPA is active.
    int64_t attn_chunks = 1;
    if (!use_fa) {
        const int64_t row_bytes = L_tot * NH * (int64_t)sizeof(float);
        const int64_t max_q = std::max<int64_t>(1, kDenseAttnTileBytes / std::max<int64_t>(1, row_bytes));
        attn_chunks = (L_tot + max_q - 1) / max_q;
    }
    const size_t n_blocks = (size_t)n_double + (size_t)n_single;
    const size_t est_tensors = 1024 + n_blocks * (160 + (size_t)attn_chunks * 10);
    const size_t max_nodes = std::max<size_t>(16384, est_tensors * 2);
    const size_t meta_bytes =
        ggml_tensor_overhead() * est_tensors +
        ggml_graph_overhead_custom(max_nodes, false) +
        (1u << 20);

    std::unique_ptr<HY2MVGraph> hg(new HY2MVGraph(m));
    hg->ctx = ggml_init({ meta_bytes, nullptr, true });
    if (!hg->ctx) {
        throw std::runtime_error("hy2mv_dit: failed to allocate ggml context");
    }
    ggml_context* c = hg->ctx;

    hg->persist_ctx = ggml_init({ ggml_tensor_overhead() * 8, nullptr, true });
    if (!hg->persist_ctx) {
        throw std::runtime_error("hy2mv_dit: failed to allocate persistent ggml context");
    }
    hg->context_in = ggml_new_tensor_2d(hg->persist_ctx, GGML_TYPE_F32, cfg.context_in_dim, n_ctx);
    if (cfg.guidance_embed) {
        hg->g_emb_in = ggml_new_tensor_1d(hg->persist_ctx, GGML_TYPE_F32, 256);
    }
    hg->persist_buf = ggml_backend_alloc_ctx_tensors(hg->persist_ctx, m.backend);
    if (!hg->persist_buf) {
        throw std::runtime_error("hy2mv_dit: failed to allocate persistent input buffer");
    }

    hg->latents_in = ggml_new_tensor_2d(c, GGML_TYPE_F32, cfg.in_channels, n_lat);
    ggml_set_input(hg->latents_in);
    hg->t_emb_in = ggml_new_tensor_1d(c, GGML_TYPE_F32, 256);
    ggml_set_input(hg->t_emb_in);

    T* fa_mask = use_fa ? build_fa_pad_mask(c, L_tot) : nullptr;

    T* img = linear(c, m, std::string(kPrefix) + "latent_in", hg->latents_in);
    T* txt = linear(c, m, std::string(kPrefix) + "cond_in", hg->context_in);
    T* vec = mlp_embedder(c, m, std::string(kPrefix) + "time_in", hg->t_emb_in);
    if (cfg.guidance_embed) {
        vec = ggml_add(c, vec, mlp_embedder(c, m, std::string(kPrefix) + "guidance_in", hg->g_emb_in));
    }

    // Double-stream blocks (joint self-attention with txt tokens first, img tokens second).
    for (int i = 0; i < n_double; ++i) {
        const std::string b = std::string(kPrefix) + "double_blocks." + std::to_string(i);
        const Mod6 img_mod = modulation_double(c, m, b + ".img_mod", vec, D);
        const Mod6 txt_mod = modulation_double(c, m, b + ".txt_mod", vec, D);

        T* img_h = ada_modulate(c, img, img_mod.attn.shift, img_mod.attn.scale);
        T* txt_h = ada_modulate(c, txt, txt_mod.attn.shift, txt_mod.attn.scale);

        T* img_qkv = linear(c, m, b + ".img_attn.qkv", img_h);
        T* txt_qkv = linear(c, m, b + ".txt_attn.qkv", txt_h);

        const QKV iq = split_and_norm_qkv(c, m, b + ".img_attn.norm", img_qkv, HD, NH, n_lat);
        const QKV tq = split_and_norm_qkv(c, m, b + ".txt_attn.norm", txt_qkv, HD, NH, n_ctx);

        T* q = ggml_concat(c, tq.q, iq.q, 2); // [HD, NH, n_ctx + n_lat]
        T* k = ggml_concat(c, tq.k, iq.k, 2);
        T* v = ggml_concat(c, tq.v, iq.v, 2);

        T* attn = sdpa(c, q, k, v, D, NH, HD, use_fa, fa_mask); // [D, n_ctx + n_lat]
        T* txt_attn = ggml_cont(c, ggml_view_2d(c, attn, D, n_ctx, attn->nb[1], 0));
        T* img_attn = ggml_cont(c, ggml_view_2d(c, attn, D, n_lat, attn->nb[1], (size_t)n_ctx * attn->nb[1]));

        img = ggml_add(c, img, ggml_mul(c, linear(c, m, b + ".img_attn.proj", img_attn), img_mod.attn.gate));
        T* img_mlp_in = ada_modulate(c, img, img_mod.mlp.shift, img_mod.mlp.scale);
        img = ggml_add(c, img, ggml_mul(c, gelu_mlp(c, m, b + ".img_mlp", img_mlp_in), img_mod.mlp.gate));

        txt = ggml_add(c, txt, ggml_mul(c, linear(c, m, b + ".txt_attn.proj", txt_attn), txt_mod.attn.gate));
        T* txt_mlp_in = ada_modulate(c, txt, txt_mod.mlp.shift, txt_mod.mlp.scale);
        txt = ggml_add(c, txt, ggml_mul(c, gelu_mlp(c, m, b + ".txt_mlp", txt_mlp_in), txt_mod.mlp.gate));
    }

    // Concatenate conditioning tokens before latent tokens for the single-stream trunk.
    T* x = ggml_concat(c, txt, img, 1); // [D, n_ctx + n_lat]

    for (int i = 0; i < n_single; ++i) {
        const std::string b = std::string(kPrefix) + "single_blocks." + std::to_string(i);
        const Mod3 mod = modulation_single(c, m, b + ".modulation", vec, D);

        T* x_mod = ada_modulate(c, x, mod.shift, mod.scale);
        T* l1 = linear(c, m, b + ".linear1", x_mod); // [3*D + M, L_tot]

        T* qkv = ggml_cont(c, ggml_view_2d(c, l1, 3 * D, L_tot, l1->nb[1], 0));
        T* mlp = ggml_cont(c, ggml_view_2d(c, l1, M, L_tot, l1->nb[1], (size_t)(3 * D) * l1->nb[0]));

        const QKV qk = split_and_norm_qkv(c, m, b + ".norm", qkv, HD, NH, L_tot);
        T* attn = sdpa(c, qk.q, qk.k, qk.v, D, NH, HD, use_fa, fa_mask); // [D, L_tot]
        T* mlp_act = ggml_gelu(c, mlp); // [M, L_tot]
        T* merged = ggml_concat(c, attn, mlp_act, 0); // [D + M, L_tot]
        T* proj = linear(c, m, b + ".linear2", merged); // [D, L_tot]

        x = ggml_add(c, x, ggml_mul(c, proj, mod.gate));
    }

    // Slice back only the latent tokens and apply final AdaLN projection.
    T* lat = ggml_cont(c, ggml_view_2d(c, x, D, n_lat, x->nb[1], (size_t)n_ctx * x->nb[1]));
    T* final_ada = linear(c, m, std::string(kPrefix) + "final_layer.adaLN_modulation.1", ggml_silu(c, vec));
    T* final_shift = chunk_1d(c, final_ada, 0, D);
    T* final_scale = chunk_1d(c, final_ada, 1, D);
    lat = ada_modulate(c, lat, final_shift, final_scale);
    hg->output = linear(c, m, std::string(kPrefix) + "final_layer.linear", lat);
    ggml_set_output(hg->output);

    hg->graph = ggml_new_graph_custom(c, max_nodes, false);
    ggml_build_forward_expand(hg->graph, hg->output);
    if (!hg->exec.alloc(hg->graph)) {
        throw std::runtime_error("hy2mv_dit: graph alloc failed: " +
                                 describe_alloc_failure(m.backend, hg->graph));
    }
    return hg;
}

} // namespace

HY2MVConfig hy2mv_parse_config(const Model& model) {
    HY2MVConfig cfg;
    std::string json = get_gguf_str(model.gguf, "hy2mv.config_json");
    if (json.empty()) json = get_gguf_str(model.gguf, "hy2mv.component_config_json");
    if (json.empty()) json = model.config_json;
    if (json.empty()) return cfg;

    // Parse scoped sections so keys like hidden_size / num_heads inside `conditioner`
    // do not collide with the denoiser's own parameters.
    std::string model_obj = extract_json_object(json, "model");
    if (model_obj.empty()) model_obj = json;
    std::string model_params = extract_json_object(model_obj, "params");
    if (model_params.empty()) model_params = model_obj;

    extract_json_int(model_params, "in_channels", cfg.in_channels);
    cfg.out_channels = cfg.in_channels;
    extract_json_int(model_params, "out_channels", cfg.out_channels);
    extract_json_int(model_params, "context_in_dim", cfg.context_in_dim);
    extract_json_int(model_params, "hidden_size", cfg.hidden_size);
    extract_json_int(model_params, "num_heads", cfg.num_heads);
    extract_json_int(model_params, "depth", cfg.depth);
    extract_json_int(model_params, "depth_single_blocks", cfg.depth_single_blocks);
    extract_json_bool(model_params, "guidance_embed", cfg.guidance_embed);

    double mlp_ratio = 0.0;
    if (extract_json_double(model_params, "mlp_ratio", mlp_ratio) && mlp_ratio > 0.0) {
        cfg.mlp_hidden_dim = (int)((double)cfg.hidden_size * mlp_ratio);
    }
    double time_factor = 0.0;
    if (extract_json_double(model_params, "time_factor", time_factor) && time_factor > 0.0) {
        cfg.max_period = (float)time_factor;
    }

    const std::string vae_obj = extract_json_object(json, "vae");
    if (!vae_obj.empty()) {
        std::string vae_params = extract_json_object(vae_obj, "params");
        if (vae_params.empty()) vae_params = vae_obj;
        extract_json_int(vae_params, "num_latents", cfg.num_latents);
    }

    const std::string sched_obj = extract_json_object(json, "scheduler");
    if (!sched_obj.empty()) {
        std::string sched_params = extract_json_object(sched_obj, "params");
        if (sched_params.empty()) sched_params = sched_obj;
        extract_json_int(sched_params, "num_train_timesteps", cfg.num_train_timesteps);
        extract_json_int(sched_params, "pcm_timesteps", cfg.pcm_timesteps);
    }

    return cfg;
}

std::vector<float> hy2mv_consistency_sigmas(int steps, int num_train_timesteps, int pcm_timesteps) {
    if (steps <= 0) {
        throw std::invalid_argument("hy2mv_consistency_sigmas: steps must be >= 1");
    }
    if (num_train_timesteps < 2 || pcm_timesteps < 1 || num_train_timesteps < pcm_timesteps) {
        throw std::invalid_argument("hy2mv_consistency_sigmas: invalid timestep grid");
    }

    const int step_ratio = num_train_timesteps / pcm_timesteps;
    std::vector<float> pcm_sigmas((size_t)pcm_timesteps, 0.0f);
    pcm_sigmas[0] = 0.0f;
    for (int i = 1; i < pcm_timesteps; ++i) {
        int64_t idx = (int64_t)std::llround((double)i * (double)step_ratio) - 1;
        idx = std::max<int64_t>(0, std::min<int64_t>(num_train_timesteps - 1, idx));
        pcm_sigmas[(size_t)i] = (float)((double)idx / (double)(num_train_timesteps - 1));
    }

    std::vector<float> sigmas;
    sigmas.reserve((size_t)steps + 1);
    const double stride = (double)pcm_timesteps / (double)steps;
    for (int i = 0; i < steps; ++i) {
        int64_t idx = (int64_t)std::floor((double)i * stride);
        idx = std::max<int64_t>(0, std::min<int64_t>(pcm_timesteps - 1, idx));
        sigmas.push_back(pcm_sigmas[(size_t)idx]);
    }
    sigmas.push_back(1.0f);
    return sigmas;
}

std::vector<float> hy2mv_timestep_embedding(float value, int dim, float max_period, float time_scale) {
    if (dim <= 0) {
        throw std::invalid_argument("hy2mv_timestep_embedding: dim must be > 0");
    }
    std::vector<float> emb((size_t)dim, 0.0f);
    const int half = dim / 2;
    const double scaled = (double)time_scale * (double)value;
    const double log_max = std::log((double)max_period);
    for (int i = 0; i < half; ++i) {
        const double freq = std::exp(-log_max * (double)i / (double)half);
        const double arg = scaled * freq;
        emb[(size_t)i] = (float)std::cos(arg);
        emb[(size_t)(half + i)] = (float)std::sin(arg);
    }
    return emb;
}

std::vector<float> hy2mv_forward(
    const Model& model,
    const std::vector<float>& latents,
    int n_lat,
    const std::vector<float>& context,
    int n_ctx,
    float t,
    float guidance,
    const HY2MVConfig* cfg_override) {
    const HY2MVConfig cfg = cfg_override ? *cfg_override : hy2mv_parse_config(model);
    if (n_lat <= 0 || n_ctx <= 0) {
        throw std::invalid_argument("hy2mv_forward: n_lat and n_ctx must be positive");
    }
    if (latents.size() != (size_t)n_lat * (size_t)cfg.in_channels) {
        throw std::invalid_argument("hy2mv_forward: latents size mismatch");
    }
    if (context.size() != (size_t)n_ctx * (size_t)cfg.context_in_dim) {
        throw std::invalid_argument("hy2mv_forward: context size mismatch");
    }

    std::unique_ptr<HY2MVGraph> hg = build_graph(model, cfg, n_lat, n_ctx);

    const std::vector<float> t_emb =
        hy2mv_timestep_embedding(t, 256, cfg.max_period, cfg.time_scale);
    ggml_backend_tensor_set(hg->latents_in, latents.data(), 0, latents.size() * sizeof(float));
    ggml_backend_tensor_set(hg->context_in, context.data(), 0, context.size() * sizeof(float));
    ggml_backend_tensor_set(hg->t_emb_in, t_emb.data(), 0, t_emb.size() * sizeof(float));
    if (cfg.guidance_embed) {
        const std::vector<float> g_emb =
            hy2mv_timestep_embedding(guidance, 256, cfg.max_period, cfg.time_scale);
        ggml_backend_tensor_set(hg->g_emb_in, g_emb.data(), 0, g_emb.size() * sizeof(float));
    }

    if (hg->exec.compute(hg->graph, "hy2mv_dit") != GGML_STATUS_SUCCESS) {
        throw std::runtime_error("hy2mv_forward: compute failed");
    }
    return tensor_to_f32(hg->output);
}

std::vector<float> hy2mv_sample(
    const Model& model,
    const std::vector<float>& context,
    int steps,
    float guidance,
    uint32_t seed) {
    const HY2MVConfig cfg = hy2mv_parse_config(model);
    if (steps <= 0) {
        throw std::invalid_argument("hy2mv_sample: steps must be >= 1");
    }
    if (context.empty() || context.size() % (size_t)cfg.context_in_dim != 0) {
        throw std::invalid_argument(
            "hy2mv_sample: context size must be a positive multiple of " +
            std::to_string(cfg.context_in_dim));
    }
    if (cfg.in_channels != cfg.out_channels) {
        throw std::invalid_argument("hy2mv_sample: in_channels and out_channels must match");
    }

    const int n_lat = cfg.num_latents;
    const int n_ctx = (int)(context.size() / (size_t)cfg.context_in_dim);
    const std::vector<float> sigmas =
        hy2mv_consistency_sigmas(steps, cfg.num_train_timesteps, cfg.pcm_timesteps);

    std::mt19937 rng(seed);
    std::normal_distribution<float> randn(0.0f, 1.0f);
    std::vector<float> latents((size_t)n_lat * (size_t)cfg.in_channels);
    for (float& v : latents) v = randn(rng);

    std::unique_ptr<HY2MVGraph> hg = build_graph(model, cfg, n_lat, n_ctx);
    ggml_backend_tensor_set(hg->context_in, context.data(), 0, context.size() * sizeof(float));
    if (cfg.guidance_embed) {
        const std::vector<float> g_emb =
            hy2mv_timestep_embedding(guidance, 256, cfg.max_period, cfg.time_scale);
        ggml_backend_tensor_set(hg->g_emb_in, g_emb.data(), 0, g_emb.size() * sizeof(float));
    }

    for (int i = 0; i < steps; ++i) {
        const float sigma = sigmas[(size_t)i];
        const float sigma_next = sigmas[(size_t)(i + 1)];
        const float dt = sigma_next - sigma;

        const std::vector<float> t_emb =
            hy2mv_timestep_embedding(sigma, 256, cfg.max_period, cfg.time_scale);
        ggml_backend_tensor_set(hg->latents_in, latents.data(), 0, latents.size() * sizeof(float));
        ggml_backend_tensor_set(hg->t_emb_in, t_emb.data(), 0, t_emb.size() * sizeof(float));

        if (hg->exec.compute(hg->graph, "hy2mv_dit") != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("hy2mv_sample: compute failed at step " + std::to_string(i));
        }
        const std::vector<float> vel = tensor_to_f32(hg->output);
        if (vel.size() != latents.size()) {
            throw std::runtime_error("hy2mv_sample: unexpected output tensor size");
        }
        for (size_t k = 0; k < latents.size(); ++k) {
            latents[k] += dt * vel[k];
        }
    }

    return latents;
}

} // namespace trellis
