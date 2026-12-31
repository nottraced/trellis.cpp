#include "hy2mv_vae.h"
#include "mc_cases_classic.h"
#include "trellis_model.h"
#include "trellis_sched.h"

#include "ggml.h"
#include "gguf.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace trellis {
namespace {

using T = ggml_tensor;

constexpr const char* kVaePrefix = "vae.";
constexpr float kAttnLnEps = 1e-6f;
constexpr float kPostLnEps = 1e-5f; // PyTorch nn.LayerNorm default in CrossAttentionDecoder.ln_post
constexpr float kFaVScale = 1.0f / 256.0f;
constexpr int64_t kFaKvPad = 256;
constexpr int64_t kFaQPad = 64;
constexpr int64_t kFaMinTokens = 1024;
constexpr int64_t kDenseAttnTileBytes = 256ll * 1024 * 1024;
constexpr double kPi = 3.14159265358979323846;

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

// --- GGML primitives ---

T* linear(ggml_context* c, const Model& m, const std::string& name, T* x) {
    T* w = m.get(name + ".weight");
    if (w->ne[0] != x->ne[0]) {
        throw std::runtime_error(
            "hy2mv_vae: " + name + ".weight expects input width " +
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

T* build_fa_pad_mask(ggml_context* c, int64_t Lk, int64_t Lq) {
    const int64_t Lk_pad = ((Lk + kFaKvPad - 1) / kFaKvPad) * kFaKvPad;
    if (Lk_pad == Lk) return nullptr;
    const int64_t Lq_pad = ((Lq + kFaQPad - 1) / kFaQPad) * kFaQPad;
    T* sh = ggml_arange(c, 0.5f - (float)Lk, (float)Lk_pad - (float)Lk + 0.5f, 1.0f);
    T* col = ggml_scale(c, ggml_step(c, sh), -30000.0f);
    T* col_f16 = ggml_cast(c, ggml_reshape_2d(c, col, Lk_pad, 1), GGML_TYPE_F16);
    return ggml_repeat(c, col_f16, ggml_new_tensor_2d(c, GGML_TYPE_F16, Lk_pad, Lq_pad));
}

// q: [HD, NH, Lq], k/v: [HD, NH, Lk] -> [D, Lq]
T* sdpa_dense(ggml_context* c, T* q, T* k, T* v, int64_t D, int64_t NH, int64_t HD) {
    const int64_t Lq = q->ne[2];
    const int64_t Lk = k->ne[2];
    const float scale = 1.0f / std::sqrt((float)HD);
    T* q2 = ggml_cont(c, ggml_permute(c, q, 0, 2, 1, 3)); // [HD, Lq, NH]
    T* k2 = ggml_cont(c, ggml_permute(c, k, 0, 2, 1, 3)); // [HD, Lk, NH]
    T* v2 = ggml_cont(c, ggml_permute(c, v, 1, 2, 0, 3)); // [Lk, HD, NH]

    const int64_t row_bytes = Lk * NH * (int64_t)sizeof(float);
    const int64_t max_q = std::max<int64_t>(1, kDenseAttnTileBytes / std::max<int64_t>(1, row_bytes));
    T* o = nullptr;
    if (Lq <= max_q) {
        T* kq = ggml_soft_max_ext(c, ggml_mul_mat(c, k2, q2), nullptr, scale, 0.0f);
        o = ggml_mul_mat(c, v2, kq);
    } else {
        for (int64_t q0 = 0; q0 < Lq; q0 += max_q) {
            const int64_t nq = std::min(max_q, Lq - q0);
            T* qc = ggml_cont(c, ggml_view_3d(c, q2, HD, nq, NH,
                                              q2->nb[1], q2->nb[2],
                                              (size_t)q0 * q2->nb[1]));
            T* kq = ggml_soft_max_ext(c, ggml_mul_mat(c, k2, qc), nullptr, scale, 0.0f);
            T* oc = ggml_mul_mat(c, v2, kq);
            o = o ? ggml_concat(c, o, oc, 1) : oc;
        }
    }
    o = ggml_cont(c, ggml_permute(c, o, 0, 2, 1, 3)); // [HD, NH, Lq]
    return ggml_reshape_2d(c, o, D, Lq);
}

T* sdpa_fa(ggml_context* c, T* q, T* k, T* v, int64_t D, int64_t HD, T* fa_mask) {
    const int64_t Lq = q->ne[2];
    const int64_t Lk = k->ne[2];
    const float scale = 1.0f / std::sqrt((float)HD);
    const int64_t pad = (kFaKvPad - (Lk % kFaKvPad)) % kFaKvPad;
    auto prep_kv = [&](T* x) -> T* {
        T* p = ggml_cont(c, ggml_permute(c, x, 0, 2, 1, 3)); // [HD, Lk, NH]
        if (pad) p = ggml_pad(c, p, 0, (int)pad, 0, 0);
        return ggml_cast(c, p, GGML_TYPE_BF16);
    };
    T* qf = ggml_cont(c, ggml_permute(c, q, 0, 2, 1, 3)); // [HD, Lq, NH]
    if (qf->type != GGML_TYPE_F32) qf = ggml_cast(c, qf, GGML_TYPE_F32);
    T* kf = prep_kv(k);
    T* vf = prep_kv(ggml_scale(c, v, kFaVScale));
    T* out = ggml_flash_attn_ext(c, qf, kf, vf, fa_mask, scale, 0.0f, 0.0f);
    ggml_prec_set_acc(out, GGML_PREC_F32);
    out = ggml_scale(c, out, 1.0f / kFaVScale);
    return ggml_reshape_2d(c, out, D, Lq);
}

// ShapeVAE MLP uses nn.GELU() default (exact erf).
T* gelu_mlp_exact(ggml_context* c, const Model& m, const std::string& name, T* x) {
    T* h = linear(c, m, name + ".c_fc", x);
    h = ggml_gelu_erf(c, h);
    return linear(c, m, name + ".c_proj", h);
}

// --- Sparse hierarchical grid & Marching Cubes helpers ---

inline uint64_t grid_key(int x, int y, int z, int64_t G) {
    return ((uint64_t)x * (uint64_t)G + (uint64_t)y) * (uint64_t)G + (uint64_t)z;
}

void dilate_mask_3d(const std::vector<uint8_t>& src, std::vector<uint8_t>& dst, int G) {
    const int64_t G2 = (int64_t)G * G;
    dst.assign((size_t)G2 * G, 0);
    for (int x = 0; x < G; ++x) {
        const int x0 = std::max(0, x - 1), x1 = std::min(G - 1, x + 1);
        for (int y = 0; y < G; ++y) {
            const int y0 = std::max(0, y - 1), y1 = std::min(G - 1, y + 1);
            for (int z = 0; z < G; ++z) {
                if (!src[(size_t)((int64_t)x * G2 + (int64_t)y * G + z)]) continue;
                const int z0 = std::max(0, z - 1), z1 = std::min(G - 1, z + 1);
                for (int nx = x0; nx <= x1; ++nx) {
                    const size_t bx = (size_t)nx * (size_t)G2;
                    for (int ny = y0; ny <= y1; ++ny) {
                        const size_t by = bx + (size_t)ny * (size_t)G;
                        for (int nz = z0; nz <= z1; ++nz) {
                            dst[by + (size_t)nz] = 1;
                        }
                    }
                }
            }
        }
    }
}

struct SparseSample {
    uint64_t key;
    float sdf; // negative inside, positive outside (matches MC_CASES_CLASSIC)
};

Mesh sparse_mc_extract(std::vector<SparseSample>& samples, int G, int resolution, float bounds) {
    Mesh mesh;
    if (samples.empty()) return mesh;
    std::sort(samples.begin(), samples.end(),
              [](const SparseSample& a, const SparseSample& b) { return a.key < b.key; });

    const size_t M = samples.size();
    const int64_t G2 = (int64_t)G * G;
    const uint64_t corner_off[8] = {
        0, 1, (uint64_t)(G + 1), (uint64_t)G,
        (uint64_t)G2, (uint64_t)(G2 + 1), (uint64_t)(G2 + G + 1), (uint64_t)(G2 + G)
    };
    static constexpr int EDGES[12][2] = {
        {0, 1}, {1, 2}, {2, 3}, {3, 0},
        {4, 5}, {5, 6}, {6, 7}, {7, 4},
        {0, 4}, {1, 5}, {2, 6}, {3, 7},
    };

    auto find_key = [&](uint64_t k) -> int64_t {
        size_t lo = 0, hi = M;
        while (lo < hi) {
            const size_t mid = lo + ((hi - lo) >> 1);
            if (samples[mid].key < k) lo = mid + 1;
            else hi = mid;
        }
        return (lo < M && samples[lo].key == k) ? (int64_t)lo : -1;
    };

    const float step = (2.0f * bounds) / (float)resolution;
    std::unordered_map<uint64_t, int32_t> edge_vert;
    edge_vert.reserve(M / 4);

    auto get_edge_vert = [&](int64_t ia, int64_t ib) -> int32_t {
        const int64_t a = std::min(ia, ib), b = std::max(ia, ib);
        const uint64_t pk = ((uint64_t)a << 32) | (uint64_t)(uint32_t)b;
        auto it = edge_vert.find(pk);
        if (it != edge_vert.end()) return it->second;

        const uint64_t ka = samples[(size_t)a].key;
        const uint64_t kb = samples[(size_t)b].key;
        const float ax = (float)(ka / (uint64_t)G2);
        const float ay = (float)((ka / (uint64_t)G) % (uint64_t)G);
        const float az = (float)(ka % (uint64_t)G);
        const float bx = (float)(kb / (uint64_t)G2);
        const float by = (float)((kb / (uint64_t)G) % (uint64_t)G);
        const float bz = (float)(kb % (uint64_t)G);

        const float sa = samples[(size_t)a].sdf;
        const float sb = samples[(size_t)b].sdf;
        const float denom = sa - sb;
        const float t = std::fabs(denom) > 1e-20f ? (sa / denom) : 0.5f;

        const int32_t vid = (int32_t)mesh.V();
        mesh.verts.push_back((ax + t * (bx - ax)) * step - bounds);
        mesh.verts.push_back((ay + t * (by - ay)) * step - bounds);
        mesh.verts.push_back((az + t * (bz - az)) * step - bounds);
        edge_vert.emplace(pk, vid);
        return vid;
    };

    for (size_t i = 0; i < M; ++i) {
        const uint64_t base_k = samples[i].key;
        const int gx = (int)(base_k / (uint64_t)G2);
        const int gy = (int)((base_k / (uint64_t)G) % (uint64_t)G);
        const int gz = (int)(base_k % (uint64_t)G);
        if (gx >= resolution || gy >= resolution || gz >= resolution) continue;

        int64_t cidx[8];
        cidx[0] = (int64_t)i;
        int cid = (samples[i].sdf < 0.0f) ? 1 : 0;
        bool ok = true;
        for (int c = 1; c < 8; ++c) {
            const int64_t j = find_key(base_k + corner_off[c]);
            if (j < 0) { ok = false; break; }
            cidx[c] = j;
            if (samples[(size_t)j].sdf < 0.0f) cid |= (1 << c);
        }
        if (!ok || cid == 0 || cid == 255) continue;

        const int8_t* row = MC_CASES_CLASSIC[cid];
        for (int s = 0; s < 16 && row[s] >= 0; s += 3) {
            const int e0 = row[s], e1 = row[s + 1], e2 = row[s + 2];
            if (e1 < 0 || e2 < 0) break;
            // Match MC_CASES_CLASSIC outward winding (verified by analytic sphere signed volume).
            mesh.faces.push_back(get_edge_vert(cidx[EDGES[e0][0]], cidx[EDGES[e0][1]]));
            mesh.faces.push_back(get_edge_vert(cidx[EDGES[e1][0]], cidx[EDGES[e1][1]]));
            mesh.faces.push_back(get_edge_vert(cidx[EDGES[e2][0]], cidx[EDGES[e2][1]]));
        }
    }
    return mesh;
}

} // namespace

struct HY2MVVAEDecoder::State {
    // Persistent backend-resident K/V cache (never aliased by gallocr across query chunks).
    ggml_context* kv_ctx = nullptr;
    ggml_backend_buffer* kv_buf = nullptr;
    T* k_in = nullptr;
    T* v_in = nullptr;

    // Reusable query graph (built once for chunk_size_ and reused across batches).
    ggml_context* q_ctx = nullptr;
    ggml_cgraph* q_graph = nullptr;
    T* emb_in = nullptr;
    T* q_out = nullptr;
    std::unique_ptr<GraphExec> q_exec;

    ~State() {
        q_exec.reset();
        if (q_ctx) ggml_free(q_ctx);
        if (kv_buf) ggml_backend_buffer_free(kv_buf);
        if (kv_ctx) ggml_free(kv_ctx);
    }
};

HY2MVVAEConfig hy2mv_parse_vae_config(const Model& model) {
    HY2MVVAEConfig cfg;
    std::string comp = get_gguf_str(model.gguf, "hy2mv.component_config_json");
    if (comp.empty()) comp = get_gguf_str(model.gguf, "hy2mv.config_json");
    if (comp.empty()) comp = model.config_json;
    if (comp.empty()) return cfg;

    std::string params = extract_json_object(comp, "params_resolved");
    if (params.empty()) {
        std::string vae_obj = extract_json_object(comp, "vae");
        if (vae_obj.empty()) vae_obj = comp;
        params = extract_json_object(vae_obj, "params");
        if (params.empty()) params = vae_obj;
    }

    extract_json_int(params, "num_latents", cfg.num_latents);
    extract_json_int(params, "embed_dim", cfg.embed_dim);
    extract_json_int(params, "width", cfg.width);
    extract_json_int(params, "heads", cfg.heads);
    extract_json_int(params, "num_decoder_layers", cfg.num_decoder_layers);
    extract_json_int(params, "geo_decoder_mlp_expand_ratio", cfg.mlp_expand_ratio);
    extract_json_int(params, "num_freqs", cfg.num_freqs);
    extract_json_bool(params, "include_pi", cfg.include_pi);
    extract_json_bool(params, "geo_decoder_ln_post", cfg.ln_post);
    double sf = 0.0;
    if (extract_json_double(params, "scale_factor", sf) && sf > 0.0) {
        cfg.scale_factor = (float)sf;
    }
    return cfg;
}

std::vector<float> hy2mv_fourier_embed(const float* xyz, int n_pts, int num_freqs, bool include_pi) {
    if (n_pts < 0 || num_freqs < 0) {
        throw std::invalid_argument("hy2mv_fourier_embed: negative dimension");
    }
    const int out_dim = 3 * (num_freqs * 2 + 1);
    std::vector<float> out((size_t)n_pts * (size_t)out_dim, 0.0f);
    if (n_pts == 0) return out;

    std::vector<double> freqs((size_t)num_freqs);
    for (int f = 0; f < num_freqs; ++f) {
        freqs[(size_t)f] = std::ldexp(1.0, f) * (include_pi ? kPi : 1.0);
    }
    const int sin_off = 3;
    const int cos_off = 3 + 3 * num_freqs;
    for (int p = 0; p < n_pts; ++p) {
        const float x = xyz[3 * p + 0];
        const float y = xyz[3 * p + 1];
        const float z = xyz[3 * p + 2];
        float* row = out.data() + (size_t)p * (size_t)out_dim;
        row[0] = x;
        row[1] = y;
        row[2] = z;
        for (int f = 0; f < num_freqs; ++f) {
            const double fr = freqs[(size_t)f];
            const double ax = (double)x * fr;
            const double ay = (double)y * fr;
            const double az = (double)z * fr;
            row[sin_off + 0 * num_freqs + f] = (float)std::sin(ax);
            row[sin_off + 1 * num_freqs + f] = (float)std::sin(ay);
            row[sin_off + 2 * num_freqs + f] = (float)std::sin(az);
            row[cos_off + 0 * num_freqs + f] = (float)std::cos(ax);
            row[cos_off + 1 * num_freqs + f] = (float)std::cos(ay);
            row[cos_off + 2 * num_freqs + f] = (float)std::cos(az);
        }
    }
    return out;
}

HY2MVVAEDecoder::HY2MVVAEDecoder(
    const Model& model,
    const std::vector<float>& latents,
    int n_lat,
    bool divide_by_scale_factor,
    const HY2MVVAEConfig* cfg_override,
    int query_chunk_size)
    : model_(model),
      cfg_(cfg_override ? *cfg_override : hy2mv_parse_vae_config(model)),
      n_lat_(n_lat),
      chunk_size_(std::max(1, query_chunk_size)),
      state_(new State()) {
    if (n_lat_ <= 0) throw std::invalid_argument("HY2MVVAEDecoder: n_lat must be positive");
    if (cfg_.width <= 0 || cfg_.heads <= 0 || cfg_.width % cfg_.heads != 0) {
        throw std::invalid_argument("HY2MVVAEDecoder: invalid width / heads");
    }
    if (cfg_.scale_factor <= 0.0f) {
        throw std::invalid_argument("HY2MVVAEDecoder: invalid scale_factor");
    }
    if (latents.size() != (size_t)n_lat_ * (size_t)cfg_.embed_dim) {
        throw std::invalid_argument("HY2MVVAEDecoder: latents size mismatch");
    }

    const int64_t D = cfg_.width;
    const int64_t NH = cfg_.heads;
    const int64_t HD = D / NH;
    const int n_layers = cfg_.max_decoder_layers >= 0
                             ? std::min(cfg_.max_decoder_layers, cfg_.num_decoder_layers)
                             : cfg_.num_decoder_layers;
    // On CPU, ggml_compute_forward_flash_attn_ext takes the un-tiled scalar fallback for
    // BF16 K/V (slow, and where trellis-cli[15606] hit SIGSEGV error 15 at 0xa84d0).
    // Tiled F32 sdpa_dense is ~2x faster on CPU, exact in F32, and bounded to 256 MiB/tile.
    const bool is_cpu = ggml_backend_is_cpu(model_.backend);
    const bool no_fa = env_flag_set("TRELLIS_NOFA") || is_cpu;
    const bool use_fa_lat = !no_fa && (n_lat_ > kFaMinTokens);

    // Divide raw latents by scale_factor exactly once.
    std::vector<float> lat_in = latents;
    if (divide_by_scale_factor && cfg_.scale_factor != 1.0f) {
        const float inv_s = 1.0f / cfg_.scale_factor;
        for (float& v : lat_in) v *= inv_s;
    }

    // --- Stage A: Run post_kl + transformer blocks + ln_2 + c_kv + k_norm ONCE ---
    {
        int64_t attn_chunks = 1;
        if (!use_fa_lat) {
            const int64_t row_bytes = (int64_t)n_lat_ * NH * (int64_t)sizeof(float);
            const int64_t max_q = std::max<int64_t>(1, kDenseAttnTileBytes / std::max<int64_t>(1, row_bytes));
            attn_chunks = (n_lat_ + max_q - 1) / max_q;
        }
        const size_t est_tensors = 512 + (size_t)n_layers * (80 + (size_t)attn_chunks * 10);
        const size_t max_nodes = std::max<size_t>(16384, est_tensors * 2);
        const size_t meta_bytes =
            ggml_tensor_overhead() * est_tensors +
            ggml_graph_overhead_custom(max_nodes, false) +
            (1u << 20);

        ggml_context* c = ggml_init({ meta_bytes, nullptr, true });
        if (!c) throw std::runtime_error("HY2MVVAEDecoder: failed to init latent ggml context");
        struct CtxGuard { ggml_context* p; ~CtxGuard() { if (p) ggml_free(p); } } guard{c};

        T* z = ggml_new_tensor_2d(c, GGML_TYPE_F32, cfg_.embed_dim, n_lat_);
        ggml_set_input(z);
        T* fa_mask = use_fa_lat ? build_fa_pad_mask(c, n_lat_, n_lat_) : nullptr;

        T* x = linear(c, model_, std::string(kVaePrefix) + "post_kl", z); // [D, n_lat]
        for (int i = 0; i < n_layers; ++i) {
            const std::string b = std::string(kVaePrefix) + "transformer.resblocks." + std::to_string(i);
            T* h = layernorm_affine(c, model_, b + ".ln_1", x, kAttnLnEps);
            T* qkv = linear(c, model_, b + ".attn.c_qkv", h); // [3*D, n_lat]
            // ShapeVAE c_qkv is interleaved per head: PyTorch [B, N, H, 3*HD] -> GGML [HD, 3, H, N].
            T* qkv4 = ggml_reshape_4d(c, qkv, HD, 3, NH, n_lat_);
            auto slice_k = [&](int s) -> T* {
                T* v = ggml_view_4d(c, qkv4, HD, 1, NH, n_lat_,
                                    qkv4->nb[1], qkv4->nb[2], qkv4->nb[3],
                                    (size_t)s * qkv4->nb[1]);
                return ggml_reshape_3d(c, ggml_cont(c, v), HD, NH, n_lat_);
            };
            T* q = layernorm_affine(c, model_, b + ".attn.attention.q_norm", slice_k(0), kAttnLnEps);
            T* k = layernorm_affine(c, model_, b + ".attn.attention.k_norm", slice_k(1), kAttnLnEps);
            T* v = slice_k(2);

            T* a = use_fa_lat ? sdpa_fa(c, q, k, v, D, HD, fa_mask)
                              : sdpa_dense(c, q, k, v, D, NH, HD);
            x = ggml_add(c, x, linear(c, model_, b + ".attn.c_proj", a));

            h = layernorm_affine(c, model_, b + ".ln_2", x, kAttnLnEps);
            x = ggml_add(c, x, gelu_mlp_exact(c, model_, b + ".mlp", h));
        }

        // Prepare and cache K/V for geo_decoder cross-attention.
        const std::string cp = std::string(kVaePrefix) + "geo_decoder.cross_attn_decoder.";
        T* d = layernorm_affine(c, model_, cp + "ln_2", x, kAttnLnEps);
        T* kv = linear(c, model_, cp + "attn.c_kv", d); // [2*D, n_lat]
        // Interleaved per head: PyTorch [B, N, H, 2*HD] -> GGML [HD, 2, H, N].
        T* kv4 = ggml_reshape_4d(c, kv, HD, 2, NH, n_lat_);
        auto slice_kv = [&](int s) -> T* {
            T* view = ggml_view_4d(c, kv4, HD, 1, NH, n_lat_,
                                   kv4->nb[1], kv4->nb[2], kv4->nb[3],
                                   (size_t)s * kv4->nb[1]);
            return ggml_reshape_3d(c, ggml_cont(c, view), HD, NH, n_lat_);
        };
        T* k_out = layernorm_affine(c, model_, cp + "attn.attention.k_norm", slice_kv(0), kAttnLnEps);
        T* v_out = slice_kv(1);
        ggml_set_output(k_out);
        ggml_set_output(v_out);

        ggml_cgraph* g = ggml_new_graph_custom(c, max_nodes, false);
        ggml_build_forward_expand(g, k_out);
        ggml_build_forward_expand(g, v_out);

        GraphExec ex(model_);
        if (!ex.alloc(g)) {
            throw std::runtime_error("HY2MVVAEDecoder: latent graph alloc failed: " +
                                     describe_alloc_failure(model_.backend, g));
        }
        ggml_backend_tensor_set(z, lat_in.data(), 0, lat_in.size() * sizeof(float));
        if (ex.compute(g, "hy2mv_vae_latents") != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("HY2MVVAEDecoder: latent graph compute failed");
        }
        state_->kv_ctx = ggml_init({ ggml_tensor_overhead() * 8, nullptr, true });
        if (!state_->kv_ctx) throw std::runtime_error("HY2MVVAEDecoder: failed to init kv context");
        state_->k_in = ggml_new_tensor_3d(state_->kv_ctx, GGML_TYPE_F32, HD, NH, n_lat_);
        state_->v_in = ggml_new_tensor_3d(state_->kv_ctx, GGML_TYPE_F32, HD, NH, n_lat_);
        state_->kv_buf = ggml_backend_alloc_ctx_tensors(state_->kv_ctx, model_.backend);
        if (!state_->kv_buf) throw std::runtime_error("HY2MVVAEDecoder: failed to alloc kv buffer");

        const std::vector<float> k_host = tensor_to_f32(k_out);
        const std::vector<float> v_host = tensor_to_f32(v_out);
        ggml_backend_tensor_set(state_->k_in, k_host.data(), 0, k_host.size() * sizeof(float));
        ggml_backend_tensor_set(state_->v_in, v_host.data(), 0, v_host.size() * sizeof(float));
    }

    // --- Stage B: Build reusable query-chunk cross-attention graph ---
    const int out_dim = 3 * (cfg_.num_freqs * 2 + 1);
    const bool use_fa_q = !no_fa && (n_lat_ > kFaMinTokens);
    int64_t q_attn_chunks = 1;
    if (!use_fa_q) {
        const int64_t row_bytes = (int64_t)n_lat_ * NH * (int64_t)sizeof(float);
        const int64_t max_q = std::max<int64_t>(1, kDenseAttnTileBytes / std::max<int64_t>(1, row_bytes));
        q_attn_chunks = (chunk_size_ + max_q - 1) / max_q;
    }
    const size_t est_q_tensors = 512 + (size_t)((chunk_size_ + 63) / 64) * 4 + (size_t)q_attn_chunks * 10;
    const size_t max_q_nodes = std::max<size_t>(4096, est_q_tensors * 2);
    const size_t q_meta =
        ggml_tensor_overhead() * est_q_tensors +
        ggml_graph_overhead_custom(max_q_nodes, false) +
        (1u << 20);

    state_->q_ctx = ggml_init({ q_meta, nullptr, true });
    if (!state_->q_ctx) throw std::runtime_error("HY2MVVAEDecoder: failed to init query ggml context");
    ggml_context* c = state_->q_ctx;

    state_->emb_in = ggml_new_tensor_2d(c, GGML_TYPE_F32, out_dim, chunk_size_);
    ggml_set_input(state_->emb_in);

    T* fa_mask = use_fa_q ? build_fa_pad_mask(c, n_lat_, chunk_size_) : nullptr;

    const std::string gp = std::string(kVaePrefix) + "geo_decoder.";
    const std::string cp = gp + "cross_attn_decoder.";
    T* qx = linear(c, model_, gp + "query_proj", state_->emb_in); // [D, chunk]
    T* qh = layernorm_affine(c, model_, cp + "ln_1", qx, kAttnLnEps);
    T* q = ggml_reshape_3d(c, linear(c, model_, cp + "attn.c_q", qh), HD, NH, chunk_size_);
    q = layernorm_affine(c, model_, cp + "attn.attention.q_norm", q, kAttnLnEps);

    T* a = use_fa_q ? sdpa_fa(c, q, state_->k_in, state_->v_in, D, HD, fa_mask)
                    : sdpa_dense(c, q, state_->k_in, state_->v_in, D, NH, HD);
    qx = ggml_add(c, qx, linear(c, model_, cp + "attn.c_proj", a));

    T* mh = layernorm_affine(c, model_, cp + "ln_3", qx, kAttnLnEps);
    qx = ggml_add(c, qx, gelu_mlp_exact(c, model_, cp + "mlp", mh));
    if (cfg_.ln_post) {
        qx = layernorm_affine(c, model_, gp + "ln_post", qx, kPostLnEps);
    }
    state_->q_out = linear(c, model_, gp + "output_proj", qx); // [1, chunk]
    ggml_set_output(state_->q_out);

    state_->q_graph = ggml_new_graph_custom(c, max_q_nodes, false);
    ggml_build_forward_expand(state_->q_graph, state_->q_out);
    state_->q_exec.reset(new GraphExec(model_));
    if (!state_->q_exec->alloc(state_->q_graph)) {
        throw std::runtime_error("HY2MVVAEDecoder: query graph alloc failed: " +
                                 describe_alloc_failure(model_.backend, state_->q_graph));
    }
}

HY2MVVAEDecoder::~HY2MVVAEDecoder() = default;

std::vector<float> HY2MVVAEDecoder::eval_logits(const float* xyz, int n_pts) {
    if (n_pts < 0) throw std::invalid_argument("HY2MVVAEDecoder::eval_logits: negative n_pts");
    std::vector<float> out((size_t)n_pts, 0.0f);
    if (n_pts == 0) return out;

    const int out_dim = 3 * (cfg_.num_freqs * 2 + 1);
    std::vector<float> padded((size_t)chunk_size_ * (size_t)out_dim, 0.0f);
    for (int off = 0; off < n_pts; off += chunk_size_) {
        const int n = std::min(chunk_size_, n_pts - off);
        const std::vector<float> emb =
            hy2mv_fourier_embed(xyz + (size_t)off * 3, n, cfg_.num_freqs, cfg_.include_pi);
        std::memcpy(padded.data(), emb.data(), emb.size() * sizeof(float));
        if (n < chunk_size_) {
            std::fill(padded.begin() + (ptrdiff_t)emb.size(), padded.end(), 0.0f);
        }
        ggml_backend_tensor_set(state_->emb_in, padded.data(), 0, padded.size() * sizeof(float));
        if (state_->q_exec->compute(state_->q_graph, "hy2mv_vae_query") != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("HY2MVVAEDecoder: query compute failed");
        }
        const std::vector<float> chunk_out = tensor_to_f32(state_->q_out);
        if ((int)chunk_out.size() < n) {
            throw std::runtime_error("HY2MVVAEDecoder: unexpected query output size");
        }
        std::memcpy(out.data() + off, chunk_out.data(), (size_t)n * sizeof(float));
    }
    return out;
}

Mesh hy2mv_extract_mesh_from_field(
    const std::function<void(const float* xyz, int n_pts, float* out_logits)>& eval_fn,
    const HY2MVDecodeOptions& opts) {
    if (opts.octree_resolution < 2) {
        throw std::invalid_argument("hy2mv_extract_mesh_from_field: octree_resolution must be >= 2");
    }
    if (opts.bounds <= 0.0f) {
        throw std::invalid_argument("hy2mv_extract_mesh_from_field: bounds must be > 0");
    }
    const int chunk = std::max(1, opts.num_chunks);

    // Build coarse-to-fine pyramid matching HierarchicalVolumeDecoding.
    std::vector<int> resolutions;
    if (opts.hierarchical && opts.octree_resolution >= std::max(4, opts.min_resolution)) {
        int r = opts.octree_resolution;
        const int min_r = std::max(4, opts.min_resolution);
        while (r >= min_r) {
            resolutions.push_back(r);
            r /= 2;
        }
        std::reverse(resolutions.begin(), resolutions.end());
    } else {
        resolutions.push_back(opts.octree_resolution);
    }

    auto eval_batched = [&](const std::vector<float>& xyz, std::vector<float>& logits) {
        const int n = (int)(xyz.size() / 3);
        logits.assign((size_t)n, 0.0f);
        for (int off = 0; off < n; off += chunk) {
            const int m = std::min(chunk, n - off);
            eval_fn(xyz.data() + (size_t)off * 3, m, logits.data() + off);
        }
    };

    // Level 0: dense coarse grid.
    int cur_r = resolutions[0];
    int G = cur_r + 1;
    std::vector<float> cur_logits;
    {
        const int64_t total = (int64_t)G * G * G;
        std::vector<float> xyz((size_t)total * 3);
        const float step = (2.0f * opts.bounds) / (float)cur_r;
        int64_t p = 0;
        for (int x = 0; x < G; ++x) {
            const float fx = (float)x * step - opts.bounds;
            for (int y = 0; y < G; ++y) {
                const float fy = (float)y * step - opts.bounds;
                for (int z = 0; z < G; ++z) {
                    xyz[(size_t)p * 3 + 0] = fx;
                    xyz[(size_t)p * 3 + 1] = fy;
                    xyz[(size_t)p * 3 + 2] = (float)z * step - opts.bounds;
                    ++p;
                }
            }
        }
        eval_batched(xyz, cur_logits);
    }

    // If only one level, extract directly.
    if (resolutions.size() == 1) {
        std::vector<SparseSample> samples;
        samples.reserve(cur_logits.size());
        for (size_t i = 0; i < cur_logits.size(); ++i) {
            samples.push_back({ (uint64_t)i, -(cur_logits[i] - opts.mc_level) });
        }
        return sparse_mc_extract(samples, G, cur_r, opts.bounds);
    }

    // Refine near-surface region across pyramid levels.
    std::vector<uint8_t> cur_valid((size_t)G * G * G, 1);
    std::vector<SparseSample> final_samples;

    for (size_t li = 1; li < resolutions.size(); ++li) {
        const int next_r = resolutions[li];
        const int next_G = next_r + 1;
        const int64_t G2 = (int64_t)G * G;
        const int64_t nG2 = (int64_t)next_G * next_G;

        auto sign_of = [](float v) -> int {
            if (v > 0.0f) return 1;
            if (v < 0.0f) return -1;
            return 0;
        };

        std::vector<uint8_t> active((size_t)G * G * G, 0);
        for (int x = 0; x < G; ++x) {
            for (int y = 0; y < G; ++y) {
                for (int z = 0; z < G; ++z) {
                    const size_t idx = (size_t)((int64_t)x * G2 + (int64_t)y * G + z);
                    if (!cur_valid[idx]) continue;
                    const float val = cur_logits[idx] - opts.mc_level;
                    if (std::fabs(val) < 0.95f) {
                        active[idx] = 1;
                        continue;
                    }
                    const int s = sign_of(val);
                    const int nb[6][3] = {
                        { std::min(G - 1, x + 1), y, z },
                        { std::max(0, x - 1), y, z },
                        { x, std::min(G - 1, y + 1), z },
                        { x, std::max(0, y - 1), z },
                        { x, y, std::min(G - 1, z + 1) },
                        { x, y, std::max(0, z - 1) },
                    };
                    for (int k = 0; k < 6; ++k) {
                        const size_t ni = (size_t)((int64_t)nb[k][0] * G2 + (int64_t)nb[k][1] * G + nb[k][2]);
                        if (cur_valid[ni] && sign_of(cur_logits[ni] - opts.mc_level) != s) {
                            active[idx] = 1;
                            break;
                        }
                    }
                }
            }
        }

        const bool is_last = (li + 1 == resolutions.size());
        const int expand_num = is_last ? 0 : 1;
        std::vector<uint8_t> tmp_mask;
        for (int i = 0; i < expand_num; ++i) {
            dilate_mask_3d(active, tmp_mask, G);
            active.swap(tmp_mask);
        }

        std::vector<uint8_t> next_mask((size_t)next_G * next_G * next_G, 0);
        for (int x = 0; x < G; ++x) {
            const int nx = std::min(next_G - 1, x * 2);
            for (int y = 0; y < G; ++y) {
                const int ny = std::min(next_G - 1, y * 2);
                for (int z = 0; z < G; ++z) {
                    const size_t idx = (size_t)((int64_t)x * G2 + (int64_t)y * G + z);
                    if (!active[idx]) continue;
                    const int nz = std::min(next_G - 1, z * 2);
                    next_mask[(size_t)((int64_t)nx * nG2 + (int64_t)ny * next_G + nz)] = 1;
                }
            }
        }
        for (int i = 0; i < 2 - expand_num; ++i) {
            dilate_mask_3d(next_mask, tmp_mask, next_G);
            next_mask.swap(tmp_mask);
        }

        std::vector<uint64_t> keys;
        std::vector<float> xyz;
        const float step = (2.0f * opts.bounds) / (float)next_r;
        for (int x = 0; x < next_G; ++x) {
            const float fx = (float)x * step - opts.bounds;
            for (int y = 0; y < next_G; ++y) {
                const float fy = (float)y * step - opts.bounds;
                for (int z = 0; z < next_G; ++z) {
                    const size_t ni = (size_t)((int64_t)x * nG2 + (int64_t)y * next_G + z);
                    if (!next_mask[ni]) continue;
                    keys.push_back((uint64_t)ni);
                    xyz.push_back(fx);
                    xyz.push_back(fy);
                    xyz.push_back((float)z * step - opts.bounds);
                }
            }
        }

        std::vector<float> next_vals;
        eval_batched(xyz, next_vals);

        if (is_last) {
            final_samples.reserve(keys.size());
            for (size_t i = 0; i < keys.size(); ++i) {
                final_samples.push_back({ keys[i], -(next_vals[i] - opts.mc_level) });
            }
            cur_r = next_r;
            G = next_G;
        } else {
            cur_valid.swap(next_mask);
            cur_logits.assign((size_t)next_G * next_G * next_G, 0.0f);
            for (size_t i = 0; i < keys.size(); ++i) {
                cur_logits[(size_t)keys[i]] = next_vals[i];
            }
            cur_r = next_r;
            G = next_G;
        }
    }

    return sparse_mc_extract(final_samples, G, cur_r, opts.bounds);
}

Mesh hy2mv_latents_to_mesh(
    const Model& vae_model,
    const std::vector<float>& raw_latents,
    int n_lat,
    const HY2MVDecodeOptions& opts,
    const HY2MVVAEConfig* cfg_override) {
    const int query_chunk = std::max(1, std::min(opts.num_chunks, 8192));
    HY2MVVAEDecoder decoder(vae_model, raw_latents, n_lat, opts.scale_latents, cfg_override, query_chunk);
    return hy2mv_extract_mesh_from_field(
        [&](const float* xyz, int n_pts, float* out_logits) {
            const std::vector<float> vals = decoder.eval_logits(xyz, n_pts);
            std::memcpy(out_logits, vals.data(), (size_t)n_pts * sizeof(float));
        },
        opts);
}

} // namespace trellis
