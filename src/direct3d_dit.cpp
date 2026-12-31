#include "direct3d_dit.h"
#include "direct3d_sampler.h"
#include "direct3d_attn.h"
#include "trellis_args.h"
#include "trellis_model.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace trellis {

using T = ggml_tensor;

namespace d3d_detail {

static constexpr float kD3DVScale = 1.0f / 256.0f;
static constexpr size_t kVramReserveDefault = 512ull * 1024 * 1024;
static constexpr size_t kPadMaskBudgetBytes = 512ull * 1024 * 1024;
static constexpr size_t kPadMaskMaxEntries  = 256;
static constexpr size_t kModGpuBudgetBytes  = 1024ull * 1024 * 1024;
static constexpr size_t kModHostBudgetBytes = 1536ull * 1024 * 1024;

static bool find_json_number(const std::string& s, const std::string& key, double& out) {
    std::string pat = "\"" + key + "\"";
    size_t pos = s.find(pat);
    if (pos == std::string::npos) return false;
    pos = s.find(':', pos + pat.size());
    if (pos == std::string::npos) return false;
    ++pos;
    while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\n' || s[pos] == '\r')) ++pos;
    char* endp = nullptr;
    double v = std::strtod(s.c_str() + pos, &endp);
    if (endp == s.c_str() + pos) return false;
    out = v;
    return true;
}

static bool find_json_pair(const std::string& s, const std::string& key, float& a, float& b) {
    std::string pat = "\"" + key + "\"";
    size_t pos = s.find(pat);
    if (pos == std::string::npos) return false;
    pos = s.find('[', pos + pat.size());
    if (pos == std::string::npos) return false;
    ++pos;
    char* endp = nullptr;
    double v0 = std::strtod(s.c_str() + pos, &endp);
    if (endp == s.c_str() + pos) return false;
    size_t comma = s.find(',', (size_t)(endp - s.c_str()));
    if (comma == std::string::npos) return false;
    double v1 = std::strtod(s.c_str() + comma + 1, &endp);
    if (endp == s.c_str() + comma + 1) return false;
    a = (float)v0; b = (float)v1;
    return true;
}

static size_t query_free_vram(ggml_backend_t backend, bool& has_info) {
    size_t free_bytes = 0, total = 0;
    has_info = false;
    if (auto* dev = ggml_backend_get_device(backend)) {
        ggml_backend_dev_memory(dev, &free_bytes, &total);
        has_info = (total > 0);
    }
    return free_bytes;
}

static bool has_vram_for(ggml_backend_t backend, size_t need, size_t reserve = kVramReserveDefault) {
    bool has_info = false;
    const size_t free_bytes = query_free_vram(backend, has_info);
    return !has_info || free_bytes >= need + reserve;
}

struct D3DStorage {
    ggml_context* ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    size_t bytes = 0;

    D3DStorage() = default;
    D3DStorage(const D3DStorage&) = delete;
    D3DStorage& operator=(const D3DStorage&) = delete;
    D3DStorage(D3DStorage&& o) noexcept : ctx(o.ctx), buf(o.buf), bytes(o.bytes) {
        o.ctx = nullptr; o.buf = nullptr; o.bytes = 0;
    }
    D3DStorage& operator=(D3DStorage&& o) noexcept {
        if (this != &o) {
            reset();
            ctx = o.ctx; buf = o.buf; bytes = o.bytes;
            o.ctx = nullptr; o.buf = nullptr; o.bytes = 0;
        }
        return *this;
    }
    ~D3DStorage() { reset(); }

    void reset() {
        if (buf) { ggml_backend_buffer_free(buf); buf = nullptr; }
        if (ctx) { ggml_free(ctx); ctx = nullptr; }
        bytes = 0;
    }
    bool init(size_t n_tensors) {
        reset();
        ctx = ggml_init({ ggml_tensor_overhead() * (n_tensors + 4), nullptr, true });
        return ctx != nullptr;
    }
    bool allocate(ggml_backend_t backend) {
        if (!ctx) return false;
        buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        if (!buf) return false;
        bytes = ggml_backend_buffer_get_size(buf);
        return true;
    }
};

template <typename Fn>
static void parallel_for_elems(size_t n, Fn&& fn) {
    if (n == 0) return;
    const unsigned hw = std::max(1u, std::min(8u, std::thread::hardware_concurrency()));
    const unsigned nt = (n < 65536) ? 1u : hw;
    if (nt <= 1u) {
        fn(0, n);
        return;
    }
    const size_t chunk = (n + nt - 1) / nt;
    std::vector<std::thread> workers;
    workers.reserve(nt - 1);
    struct JoinGuard {
        std::vector<std::thread>& w;
        ~JoinGuard() { for (auto& th : w) if (th.joinable()) th.join(); }
    } guard{ workers };
    for (unsigned t = 1; t < nt; ++t) {
        const size_t i0 = (size_t)t * chunk;
        const size_t i1 = std::min(n, i0 + chunk);
        if (i0 >= i1) break;
        workers.emplace_back([&, i0, i1]() { fn(i0, i1); });
    }
    fn(0, std::min(n, chunk));
    for (auto& th : workers) th.join();
}

static T* lin(ggml_context* c, const Model& m, const std::string& pre, T* x, bool cast_f32) {
    T* w = m.get(pre + ".weight");
    if (cast_f32 && w->type == GGML_TYPE_F16) w = ggml_cast(c, w, GGML_TYPE_F32);
    T* y = ggml_mul_mat(c, w, x);
    if (T* b = m.try_get(pre + ".bias")) y = ggml_add(c, y, b);
    return y;
}

static T* layernorm(ggml_context* c, T* x, float eps, T* w = nullptr, T* b = nullptr) {
    x = ggml_norm(c, x, eps);
    if (w) x = ggml_mul(c, x, w);
    if (b) x = ggml_add(c, x, b);
    return x;
}

static T* rms_norm_w(ggml_context* c, T* x, T* w, float eps) {
    x = ggml_rms_norm(c, x, eps);
    if (w) {
        if (w->type != GGML_TYPE_F32) w = ggml_cast(c, w, GGML_TYPE_F32);
        x = ggml_mul(c, x, w);
    }
    return x;
}

static T* modulate(ggml_context* c, T* x, T* scale, T* shift) {
    return ggml_add(c, ggml_add(c, x, ggml_mul(c, x, scale)), shift);
}

// Interleaved-pair 3D RoPE: x [hd, nh, L], cos/sin [1, hd/2, 1, L].
static T* apply_rope_3d(ggml_context* c, T* x, T* cos, T* sin) {
    const int64_t hd = x->ne[0], nh = x->ne[1], L = x->ne[2];
    const int64_t half = hd / 2;
    T* x5 = ggml_reshape_4d(c, x, 2, half, nh, L);
    T* x0 = ggml_cont(c, ggml_view_4d(c, x5, 1, half, nh, L, x5->nb[1], x5->nb[2], x5->nb[3], 0));
    T* x1 = ggml_cont(c, ggml_view_4d(c, x5, 1, half, nh, L, x5->nb[1], x5->nb[2], x5->nb[3], x5->nb[0]));
    T* ev = ggml_sub(c, ggml_mul(c, x0, cos), ggml_mul(c, x1, sin));
    T* od = ggml_add(c, ggml_mul(c, x1, cos), ggml_mul(c, x0, sin));
    T* ce = ggml_cast(c, ggml_arange(c, 0.0f, (float)hd, 2.0f), GGML_TYPE_I32);
    T* co = ggml_cast(c, ggml_arange(c, 1.0f, (float)hd, 2.0f), GGML_TYPE_I32);
    T* out = ggml_scale(c, ggml_reshape_4d(c, x, 1, hd, nh, L), 0.0f);
    out = ggml_set_rows(c, out, ev, ce);
    out = ggml_set_rows(c, out, od, co);
    return ggml_reshape_3d(c, out, hd, nh, L);
}

static T* build_pad_mask(ggml_context* c, int64_t Lk_real, int64_t Lq) {
    const int64_t KQ = 256;
    const int64_t Lk_pad = ((Lk_real + KQ - 1) / KQ) * KQ;
    if (Lk_pad == Lk_real) return nullptr;
    T* sh = ggml_arange(c, 0.5f - (float)Lk_real, (float)Lk_pad - (float)Lk_real + 0.5f, 1.0f);
    T* col = ggml_scale(c, ggml_step(c, sh), -30000.0f);
    T* colh = ggml_cast(c, ggml_reshape_2d(c, col, Lk_pad, 1), GGML_TYPE_F16);
    constexpr int64_t KQ_MASK_PAD = 64;
    const int64_t Lq_pad = ((Lq + KQ_MASK_PAD - 1) / KQ_MASK_PAD) * KQ_MASK_PAD;
    return ggml_repeat(c, colh, ggml_new_tensor_2d(c, GGML_TYPE_F16, Lk_pad, Lq_pad));
}

struct PadMaskCache {
    std::map<std::pair<int64_t, int64_t>, D3DStorage> storage;
    std::map<std::pair<int64_t, int64_t>, T*> tensors;
    size_t total_bytes = 0;

    T* get(ggml_backend_t backend, int64_t Lk_real, int64_t Lq) {
        constexpr int64_t KQ = 256;
        constexpr int64_t KQ_MASK_PAD = 64;
        const int64_t Lk_pad = ((Lk_real + KQ - 1) / KQ) * KQ;
        if (Lk_pad == Lk_real) return nullptr;
        const int64_t Lq_pad = ((Lq + KQ_MASK_PAD - 1) / KQ_MASK_PAD) * KQ_MASK_PAD;
        const std::pair<int64_t, int64_t> key{ Lk_real, Lq_pad };
        auto it = tensors.find(key);
        if (it != tensors.end()) return it->second;

        const size_t bytes = (size_t)Lk_pad * (size_t)Lq_pad * sizeof(ggml_fp16_t);
        if (storage.size() >= kPadMaskMaxEntries ||
            bytes > kPadMaskBudgetBytes ||
            total_bytes + bytes > kPadMaskBudgetBytes ||
            !has_vram_for(backend, bytes, kVramReserveDefault)) {
            return nullptr;
        }

        D3DStorage st;
        if (!st.init(1)) return nullptr;
        T* mask = ggml_new_tensor_2d(st.ctx, GGML_TYPE_F16, Lk_pad, Lq_pad);
        if (!st.allocate(backend)) return nullptr;

        std::vector<float> row_f32((size_t)Lk_pad, 0.0f);
        for (int64_t j = Lk_real; j < Lk_pad; ++j) row_f32[(size_t)j] = -30000.0f;
        std::vector<ggml_fp16_t> row_f16((size_t)Lk_pad);
        ggml_fp32_to_fp16_row(row_f32.data(), row_f16.data(), Lk_pad);

        std::vector<ggml_fp16_t> full((size_t)Lk_pad * (size_t)Lq_pad);
        const size_t row_bytes = (size_t)Lk_pad * sizeof(ggml_fp16_t);
        for (int64_t r = 0; r < Lq_pad; ++r) {
            std::memcpy(full.data() + (size_t)r * (size_t)Lk_pad, row_f16.data(), row_bytes);
        }
        ggml_backend_tensor_set(mask, full.data(), 0, bytes);

        total_bytes += bytes;
        storage.emplace(key, std::move(st));
        tensors.emplace(key, mask);
        return mask;
    }
};

static T* get_pad_mask(ggml_context* c, ggml_backend_t backend,
                       int64_t Lk_real, int64_t Lq, PadMaskCache* mask_cache) {
    constexpr int64_t KQ = 256;
    const int64_t Lk_pad = ((Lk_real + KQ - 1) / KQ) * KQ;
    if (Lk_pad == Lk_real) return nullptr;
    if (mask_cache) {
        if (T* cached = mask_cache->get(backend, Lk_real, Lq)) return cached;
    }
    return build_pad_mask(c, Lk_real, Lq);
}

// SDPA for q:[hd, Lq, nh], k:[hd, Lk, nh], v:[hd, Lk, nh] -> [hd * nh, Lq].
static T* sdpa_permuted(ggml_context* c, ggml_backend_t backend, T* q, T* k, T* v,
                        PadMaskCache* mask_cache) {
    const int64_t hd = q->ne[0], Lq = q->ne[1], nh = q->ne[2], Lk = k->ne[1];
    const float scale = 1.0f / std::sqrt((float)hd);

    if (Lq == Lk && d3d_detail::window_pad(Lk) &&
        std::strncmp(ggml_backend_name(backend), "ROCm", 4) == 0) {
        return d3d_detail::small_window(c, q, k, v, scale);
    }

    // For tiny windows (< 256 keys) or when --no-fa is set, exact SDPA avoids FA padding issues.
    if (g_no_fa || Lk < 256) {
        T* v2 = ggml_cont(c, ggml_permute(c, v, 1, 0, 2, 3));   // [Lk, hd, nh]
        const int64_t per_q = Lk * nh * 4;
        constexpr int64_t kBudget = 512ll * 1024 * 1024;
        int64_t nq = std::max<int64_t>(1, kBudget / std::max<int64_t>(per_q, 1));
        if (nq * 32 < Lq) nq = (Lq + 31) / 32;
        if (nq >= Lq) nq = Lq;
        T* out = nullptr;
        for (int64_t q0 = 0; q0 < Lq; q0 += nq) {
            const int64_t n = std::min(nq, Lq - q0);
            T* qc = (n == Lq) ? q : ggml_cont(c, ggml_view_3d(c, q, hd, n, nh,
                                    q->nb[1], q->nb[2], (size_t)q0 * q->nb[1]));
            T* kq = ggml_soft_max_ext(c, ggml_mul_mat(c, k, qc), nullptr, scale, 0.0f);
            T* kqv = ggml_mul_mat(c, v2, kq);                       // [hd, n, nh]
            kqv = ggml_cont(c, ggml_permute(c, kqv, 0, 2, 1, 3));   // [hd, nh, n]
            T* o = ggml_reshape_2d(c, kqv, hd * nh, n);
            out = out ? ggml_concat(c, out, o, 1) : o;
        }
        return out;
    }

    const int64_t KQ = 256;
    auto prep_kv = [&](T* x) {
        const int64_t pad = (KQ - (x->ne[1] % KQ)) % KQ;
        T* p = pad ? ggml_pad(c, x, 0, (int)pad, 0, 0) : x;
        return ggml_cast(c, p, GGML_TYPE_BF16);
    };
    T* qf = q->type == GGML_TYPE_F32 ? q : ggml_cast(c, q, GGML_TYPE_F32);
    T* kf = prep_kv(k);
    T* vf = prep_kv(ggml_scale(c, v, kD3DVScale));
    T* mask = get_pad_mask(c, backend, Lk, Lq, mask_cache);
    T* out = ggml_flash_attn_ext(c, qf, kf, vf, mask, scale, 0.0f, 0.0f);   // [hd, nh, Lq]
    ggml_flash_attn_ext_set_prec(out, GGML_PREC_F32);
    out = ggml_scale(c, out, 1.0f / kD3DVScale);
    return ggml_reshape_2d(c, out, hd * nh, Lq);
}

// FlashAttention over pre-prepared BF16 [hd, Lk_pad, nh] K and (V * kD3DVScale) tensors.
static T* sdpa_permuted_cached_kv(ggml_context* c, ggml_backend_t backend,
                                  T* q, T* kf, T* vf, int64_t Lk_real,
                                  PadMaskCache* mask_cache) {
    const int64_t hd = q->ne[0], Lq = q->ne[1], nh = q->ne[2];
    const float scale = 1.0f / std::sqrt((float)hd);
    T* qf = q->type == GGML_TYPE_F32 ? q : ggml_cast(c, q, GGML_TYPE_F32);
    T* mask = get_pad_mask(c, backend, Lk_real, Lq, mask_cache);
    T* out = ggml_flash_attn_ext(c, qf, kf, vf, mask, scale, 0.0f, 0.0f);   // [hd, nh, Lq]
    ggml_flash_attn_ext_set_prec(out, GGML_PREC_F32);
    out = ggml_scale(c, out, 1.0f / kD3DVScale);
    return ggml_reshape_2d(c, out, hd * nh, Lq);
}

// Run windowed self-attention on half-head slice q,k,v [hd, nh_half, N] using partition `win`.
// Returns [hd * nh_half, N] in original token order.
static T* windowed_half_attn(ggml_context* c, ggml_backend_t backend, T* q_h, T* k_h, T* v_h,
                             T* g_fwd, T* g_bwd, const D3DWindowPartition& win,
                             PadMaskCache* mask_cache, std::vector<T*>& roots) {
    const int64_t hd = q_h->ne[0], nh = q_h->ne[1], N = q_h->ne[2];
    const int64_t D = hd * nh;

    // Gather tokens into window-sorted order via [D, N] get_rows, then permute to [hd, N, nh].
    auto sort_perm = [&](T* x) {
        T* s = ggml_get_rows(c, ggml_reshape_2d(c, x, D, N), g_fwd);   // [D, N]
        T* r = ggml_reshape_3d(c, s, hd, nh, N);
        return ggml_cont(c, ggml_permute(c, r, 0, 2, 1, 3));           // [hd, N, nh]
    };
    T* qs = sort_perm(q_h);
    T* ks = sort_perm(k_h);
    T* vs = sort_perm(v_h);

    const size_t nwin = win.lens.size();
    T* out_sorted = nullptr;
    if (nwin == 1) {
        out_sorted = sdpa_permuted(c, backend, qs, ks, vs, mask_cache);
    } else {
        for (size_t w = 0; w < nwin; ++w) {
            const int64_t st = win.starts[w];
            const int64_t ln = win.lens[w];
            T* qw = ggml_cont(c, ggml_view_3d(c, qs, hd, ln, nh, qs->nb[1], qs->nb[2], (size_t)st * qs->nb[1]));
            T* kw = ggml_cont(c, ggml_view_3d(c, ks, hd, ln, nh, ks->nb[1], ks->nb[2], (size_t)st * ks->nb[1]));
            T* vw = ggml_cont(c, ggml_view_3d(c, vs, hd, ln, nh, vs->nb[1], vs->nb[2], (size_t)st * vs->nb[1]));
            T* ow = sdpa_permuted(c, backend, qw, kw, vw, mask_cache);   // [D, ln]
            if (!out_sorted) {
                out_sorted = ggml_pad(c, ow, 0, (int)(N - ln), 0, 0);   // [D, N]
            } else {
                roots.push_back(ggml_cpy(c, ow, ggml_view_2d(c, out_sorted, D, ln,
                                                             out_sorted->nb[1], (size_t)st * out_sorted->nb[1])));
            }
        }
    }
    return ggml_get_rows(c, out_sorted, g_bwd);   // [D, N] in original token order
}

// Split-window self-attention (Direct3D-V3 Attention): RoPE -> QK RMSNorm -> 2 window halves -> out_proj.
static T* d3d_self_attn(ggml_context* c, const Model& m, const std::string& pre, T* h,
                        T* gcos, T* gsin, T* gfwd0, T* gbwd0, const D3DWindowPartition& win0,
                        T* gfwd1, T* gbwd1, const D3DWindowPartition& win1,
                        const D3DParams& p, PadMaskCache* mask_cache, std::vector<T*>& roots) {
    const int nh = p.num_heads;
    const int hd = p.hidden_size / nh;
    const int half_nh = nh / 2;
    const int64_t N = h->ne[1];

    T* q = ggml_reshape_3d(c, lin(c, m, pre + ".to_q", h, p.cast_f32), hd, nh, N);
    T* k = ggml_reshape_3d(c, lin(c, m, pre + ".to_k", h, p.cast_f32), hd, nh, N);
    T* v = ggml_reshape_3d(c, lin(c, m, pre + ".to_v", h, p.cast_f32), hd, nh, N);

    // Direct3D-V3 applies 3D RoPE BEFORE QK RMSNorm.
    q = apply_rope_3d(c, q, gcos, gsin);
    k = apply_rope_3d(c, k, gcos, gsin);
    q = rms_norm_w(c, q, m.try_get(pre + ".q_norm.weight"), 1e-6f);
    k = rms_norm_w(c, k, m.try_get(pre + ".k_norm.weight"), 1e-6f);

    auto slice_heads = [&](T* x, int h0) {
        return ggml_cont(c, ggml_view_3d(c, x, hd, half_nh, N,
                                         x->nb[1], x->nb[2], (size_t)h0 * x->nb[1]));
    };
    T* o0 = windowed_half_attn(c, m.backend, slice_heads(q, 0), slice_heads(k, 0), slice_heads(v, 0),
                               gfwd0, gbwd0, win0, mask_cache, roots);
    T* o1 = windowed_half_attn(c, m.backend, slice_heads(q, half_nh), slice_heads(k, half_nh), slice_heads(v, half_nh),
                               gfwd1, gbwd1, win1, mask_cache, roots);
    T* o = ggml_concat(c, o0, o1, 0);   // [hidden_size, N]
    return lin(c, m, pre + ".out_proj", o, p.cast_f32);
}

static T* d3d_cross_attn(ggml_context* c, const Model& m, const std::string& pre,
                         T* h, T* cond, int64_t Lc, const D3DParams& p,
                         T* cached_k, T* cached_v, PadMaskCache* mask_cache) {
    const int nh = p.num_heads;
    const int hd = p.hidden_size / nh;
    const int64_t N = h->ne[1];
    T* q = ggml_reshape_3d(c, lin(c, m, pre + ".to_q", h, p.cast_f32), hd, nh, N);
    q = rms_norm_w(c, q, m.try_get(pre + ".q_norm.weight"), 1e-6f);
    T* qp = ggml_cont(c, ggml_permute(c, q, 0, 2, 1, 3));
    T* o = nullptr;
    if (cached_k && cached_v) {
        o = sdpa_permuted_cached_kv(c, m.backend, qp, cached_k, cached_v, Lc, mask_cache);
    } else {
        T* k = ggml_reshape_3d(c, lin(c, m, pre + ".to_k", cond, p.cast_f32), hd, nh, Lc);
        T* v = ggml_reshape_3d(c, lin(c, m, pre + ".to_v", cond, p.cast_f32), hd, nh, Lc);
        k = rms_norm_w(c, k, m.try_get(pre + ".k_norm.weight"), 1e-6f);
        T* kp = ggml_cont(c, ggml_permute(c, k, 0, 2, 1, 3));
        T* vp = ggml_cont(c, ggml_permute(c, v, 0, 2, 1, 3));
        o = sdpa_permuted(c, m.backend, qp, kp, vp, mask_cache);   // [hidden_size, N]
    }
    return lin(c, m, pre + ".out_proj", o, p.cast_f32);
}

bool can_skip_cross(const Model& m, const std::string& block, bool is_zero_cond) {
    // cond is projected directly. K has only multiplicative RMSNorm, V has
    // no normalization. Keep the full graph for checkpoints with K or V bias.
    return is_zero_cond && !m.has(block + ".attn2.to_k.bias") && !m.has(block + ".attn2.to_v.bias");
}

T* cross_residual(ggml_context* c, const Model& m, const std::string& block,
                  T* h, T* cond, int64_t Lc, const D3DParams& p,
                  T* cached_k, T* cached_v, PadMaskCache* masks) {
    const std::string pre = block + ".attn2";
    if (!cond) {
        // Only can_skip_cross may omit cond. Attention(Q, 0, 0) = 0 for
        // every query, leaving just the broadcast output projection bias.
        T* bias = m.try_get(pre + ".out_proj.bias");
        return bias ? ggml_add(c, h, bias) : h;
    }
    T* q = layernorm(c, h, 1e-6f, m.get(block + ".norm2.weight"), m.get(block + ".norm2.bias"));
    return ggml_add(c, h, d3d_cross_attn(c, m, pre, q, cond, Lc, p, cached_k, cached_v, masks));
}

bool zero_context(const float* cond, size_t count) {
    return std::all_of(cond, cond + count, [](float x) { return x == 0.0f; });
}

static ggml_context* make_ctx(size_t max_nodes = 16384) {
    size_t meta = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false) + (1 << 20);
    return ggml_init({ meta, nullptr, true });
}

static void exec_graph_no_readback(const Model& m, ggml_context* c, ggml_gallocr_t alloc,
                                   T* out, const std::vector<std::pair<T*, const void*>>& inputs,
                                   const std::vector<T*>& roots, size_t max_nodes) {
    ggml_set_output(out);
    ggml_cgraph* g = ggml_new_graph_custom(c, max_nodes, false);
    for (T* r : roots) ggml_build_forward_expand(g, r);
    ggml_build_forward_expand(g, out);
    if (!ggml_gallocr_alloc_graph(alloc, g)) {
        throw std::runtime_error("d3d: graph alloc failed");
    }
    for (const auto& kv : inputs) {
        ggml_backend_tensor_set(kv.first, kv.second, 0, ggml_nbytes(kv.first));
    }
    if (ggml_backend_graph_compute(m.backend, g) != GGML_STATUS_SUCCESS) {
        throw std::runtime_error("d3d: graph compute failed");
    }
}

static std::vector<float> run_graph(const Model& m, ggml_context* c, T* out,
                                    const std::vector<std::pair<T*, const void*>>& inputs,
                                    const std::vector<T*>& roots = {},
                                    size_t max_nodes = 16384,
                                    ggml_gallocr_t reused_alloc = nullptr) {
    ggml_gallocr_t alloc = reused_alloc ? reused_alloc
                                        : ggml_gallocr_new(ggml_backend_get_default_buffer_type(m.backend));
    try {
        exec_graph_no_readback(m, c, alloc, out, inputs, roots, max_nodes);
    } catch (...) {
        if (!reused_alloc) ggml_gallocr_free(alloc);
        throw;
    }
    std::vector<float> res = tensor_to_f32(out);
    if (!reused_alloc) ggml_gallocr_free(alloc);
    return res;
}

// IEEE-754 F32 <-> F16 host compression for skip-connection stack (cuts host RAM in half).
static std::vector<ggml_fp16_t> f32_to_f16_vec(const std::vector<float>& v) {
    std::vector<ggml_fp16_t> out(v.size());
    ggml_fp32_to_fp16_row(v.data(), out.data(), (int64_t)v.size());
    return out;
}
static std::vector<float> f16_to_f32_vec(const std::vector<ggml_fp16_t>& v) {
    std::vector<float> out(v.size());
    ggml_fp16_to_fp32_row(v.data(), out.data(), (int64_t)v.size());
    return out;
}

enum class ModMode { Uninit, Gpu, Host, Recompute };

struct DecModCache {
    ModMode mode = ModMode::Uninit;
    D3DStorage store;
    T* gpu[4] = { nullptr, nullptr, nullptr, nullptr };
    std::vector<float> host[4];

    void init(ggml_backend_t backend, int C, int P3, int N, bool allow_gpu) {
        if (mode != ModMode::Uninit) return;
        const size_t per_slot = (size_t)C * (size_t)P3 * (size_t)N * sizeof(float);
        const size_t total = per_slot * 4;
        if (allow_gpu && total <= kModGpuBudgetBytes && has_vram_for(backend, total, 768ull * 1024 * 1024)) {
            if (store.init(4)) {
                for (int k = 0; k < 4; ++k) {
                    gpu[k] = ggml_new_tensor_3d(store.ctx, GGML_TYPE_F32, C, P3, N);
                }
                if (store.allocate(backend)) {
                    mode = ModMode::Gpu;
                    return;
                }
                store.reset();
                for (int k = 0; k < 4; ++k) gpu[k] = nullptr;
            }
        }
        if (total <= kModHostBudgetBytes) {
            try {
                const size_t elems = (size_t)C * (size_t)P3 * (size_t)N;
                for (int k = 0; k < 4; ++k) host[k].resize(elems);
                mode = ModMode::Host;
                return;
            } catch (...) {
                for (int k = 0; k < 4; ++k) std::vector<float>().swap(host[k]);
            }
        }
        mode = ModMode::Recompute;
    }
};

} // namespace d3d_detail

using namespace d3d_detail;

struct D3DRunner::Persistent {
    struct CondSlot {
        D3DStorage cond_store;
        T* cond = nullptr;
        std::vector<float> host_snapshot;
        bool is_zero_cond = false;
        D3DStorage kv_store;
        std::vector<T*> kv_k;
        std::vector<T*> kv_v;
        std::vector<uint8_t> kv_ready;
        bool kv_alloc_failed = false;
    };

    ggml_gallocr_t alloc = nullptr;
    ggml_gallocr_t aux_alloc = nullptr;

    D3DStorage base;
    T* rcos = nullptr;
    T* rsin = nullptr;
    T* fwd0 = nullptr;
    T* bwd0 = nullptr;
    T* fwd1 = nullptr;
    T* bwd1 = nullptr;
    T* t_emb = nullptr;
    T* h[2] = { nullptr, nullptr };
    T* x_in = nullptr;

    int n_skips = 0;
    int min_skip_layer = 0;
    D3DStorage skips_store;
    std::vector<T*> skips_gpu;

    CondSlot slots[2];
    int last_slot = 1;

    PadMaskCache pad_masks;

    bool dec_tried = false;
    D3DStorage dec_store;
    T* x_gpu = nullptr;
    T* attended_gpu = nullptr;
    DecModCache mod_cache;

    ~Persistent() {
        if (aux_alloc) ggml_gallocr_free(aux_alloc);
        if (alloc) ggml_gallocr_free(alloc);
    }

    int select_cond(ggml_backend_t backend, const float* cond_ptr, int context_dim, int Lc) {
        if (!cond_ptr || context_dim <= 0 || Lc <= 0) return -1;
        const size_t n_floats = (size_t)context_dim * (size_t)Lc;
        const size_t bytes = n_floats * sizeof(float);

        if (slots[last_slot].cond &&
            slots[last_slot].host_snapshot.size() == n_floats &&
            std::memcmp(slots[last_slot].host_snapshot.data(), cond_ptr, bytes) == 0) {
            return last_slot;
        }
        const int other = 1 - last_slot;
        if (slots[other].cond &&
            slots[other].host_snapshot.size() == n_floats &&
            std::memcmp(slots[other].host_snapshot.data(), cond_ptr, bytes) == 0) {
            last_slot = other;
            return other;
        }

        // A new camera replaces the positive context in place. Reserve the
        // second slot for the all-zero CFG context even outside the CFG interval.
        const bool is_zero = zero_context(cond_ptr, n_floats);
        const int s = is_zero ? 1 : 0;
        CondSlot& cs = slots[s];
        if (!cs.cond) {
            if (!has_vram_for(backend, bytes, kVramReserveDefault)) return -1;
            if (!cs.cond_store.init(1)) return -1;
            cs.cond = ggml_new_tensor_2d(cs.cond_store.ctx, GGML_TYPE_F32, context_dim, Lc);
            if (!cs.cond_store.allocate(backend)) {
                cs.cond_store.reset();
                cs.cond = nullptr;
                return -1;
            }
        }
        ggml_backend_tensor_set(cs.cond, cond_ptr, 0, bytes);
        cs.host_snapshot.assign(cond_ptr, cond_ptr + n_floats);
        cs.is_zero_cond = is_zero;
        std::fill(cs.kv_ready.begin(), cs.kv_ready.end(), (uint8_t)0);
        last_slot = s;
        return s;
    }

    std::pair<T*, T*> ensure_cross_kv(const Model& m, const D3DParams& p, int Lc, int slot, int layer) {
        if (slot < 0 || g_no_fa || Lc < 256 || p.depth <= 0 || layer < 0 || layer >= p.depth) {
            return { nullptr, nullptr };
        }
        CondSlot& cs = slots[slot];
        if (!cs.cond) return { nullptr, nullptr };
        if (layer < (int)cs.kv_ready.size() && cs.kv_ready[layer]) {
            return { cs.kv_k[layer], cs.kv_v[layer] };
        }
        const int nh = p.num_heads;
        const int hd = p.hidden_size / nh;
        constexpr int64_t KQ = 256;
        const int64_t pad = (KQ - (Lc % KQ)) % KQ;
        const int64_t Lk_pad = Lc + pad;

        if (!cs.kv_alloc_failed && cs.kv_k.empty()) {
            const size_t per_tensor = (size_t)hd * (size_t)Lk_pad * (size_t)nh * sizeof(uint16_t);
            const size_t total = per_tensor * 2u * (size_t)p.depth;
            if (has_vram_for(m.backend, total, 768ull * 1024 * 1024) && cs.kv_store.init((size_t)p.depth * 2u)) {
                cs.kv_k.resize((size_t)p.depth, nullptr);
                cs.kv_v.resize((size_t)p.depth, nullptr);
                for (int l = 0; l < p.depth; ++l) {
                    cs.kv_k[(size_t)l] = ggml_new_tensor_3d(cs.kv_store.ctx, GGML_TYPE_BF16, hd, Lk_pad, nh);
                    cs.kv_v[(size_t)l] = ggml_new_tensor_3d(cs.kv_store.ctx, GGML_TYPE_BF16, hd, Lk_pad, nh);
                }
                if (cs.kv_store.allocate(m.backend)) {
                    cs.kv_ready.assign((size_t)p.depth, 0);
                } else {
                    cs.kv_store.reset();
                    cs.kv_k.clear();
                    cs.kv_v.clear();
                    cs.kv_alloc_failed = true;
                }
            } else {
                cs.kv_alloc_failed = true;
            }
        }
        if (cs.kv_alloc_failed || cs.kv_k.empty()) return { nullptr, nullptr };

        const std::string pre = "blocks." + std::to_string(layer) + ".attn2";
        ggml_context* c = make_ctx(256);
        try {
            T* k = ggml_reshape_3d(c, lin(c, m, pre + ".to_k", cs.cond, p.cast_f32), hd, nh, Lc);
            T* v = ggml_reshape_3d(c, lin(c, m, pre + ".to_v", cs.cond, p.cast_f32), hd, nh, Lc);
            k = rms_norm_w(c, k, m.try_get(pre + ".k_norm.weight"), 1e-6f);
            T* kp = ggml_cont(c, ggml_permute(c, k, 0, 2, 1, 3));
            T* vp = ggml_cont(c, ggml_permute(c, v, 0, 2, 1, 3));
            if (pad) kp = ggml_pad(c, kp, 0, (int)pad, 0, 0);
            T* vs = ggml_scale(c, vp, kD3DVScale);
            if (pad) vs = ggml_pad(c, vs, 0, (int)pad, 0, 0);
            if (kp->type != GGML_TYPE_F32) kp = ggml_cast(c, kp, GGML_TYPE_F32);
            if (vs->type != GGML_TYPE_F32) vs = ggml_cast(c, vs, GGML_TYPE_F32);

            T* wk = ggml_cpy(c, kp, cs.kv_k[(size_t)layer]);
            T* wv = ggml_cpy(c, vs, cs.kv_v[(size_t)layer]);
            ggml_set_output(wk);
            ggml_set_output(wv);
            ggml_cgraph* g = ggml_new_graph_custom(c, 256, false);
            ggml_build_forward_expand(g, wk);
            ggml_build_forward_expand(g, wv);
            if (!ggml_gallocr_alloc_graph(aux_alloc, g)) {
                throw std::runtime_error("d3d: cross KV graph alloc failed");
            }
            if (ggml_backend_graph_compute(m.backend, g) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("d3d: cross KV graph compute failed");
            }
            ggml_free(c);
        } catch (...) {
            ggml_free(c);
            cs.kv_alloc_failed = true;
            std::fill(cs.kv_ready.begin(), cs.kv_ready.end(), (uint8_t)0);
            return { nullptr, nullptr };
        }
        cs.kv_ready[(size_t)layer] = 1;
        return { cs.kv_k[(size_t)layer], cs.kv_v[(size_t)layer] };
    }

    bool ensure_decoder_gpu(ggml_backend_t backend, int C, int P3, int D, int N) {
        if (!dec_tried) {
            dec_tried = true;
            const size_t x_bytes = (size_t)C * (size_t)P3 * (size_t)N * sizeof(float);
            const size_t att_bytes = (size_t)D * (size_t)N * sizeof(float);
            if (has_vram_for(backend, x_bytes + att_bytes, 768ull * 1024 * 1024) && dec_store.init(2)) {
                x_gpu = ggml_new_tensor_3d(dec_store.ctx, GGML_TYPE_F32, C, P3, N);
                attended_gpu = ggml_new_tensor_2d(dec_store.ctx, GGML_TYPE_F32, D, N);
                if (!dec_store.allocate(backend)) {
                    dec_store.reset();
                    x_gpu = nullptr;
                    attended_gpu = nullptr;
                }
            }
        }
        return x_gpu != nullptr && attended_gpu != nullptr;
    }
};

D3DParams parse_d3d_config(const Model& m) {
    D3DParams p;
    const std::string& s = m.config_json;
    double v = 0;
    if (find_json_number(s, "resolution", v)) p.resolution = (int)v;
    if (find_json_number(s, "mc_threshold", v)) p.mc_threshold = (float)v;
    if (find_json_number(s, "image_size", v)) p.image_size = (int)v;
    if (find_json_number(s, "in_channels", v)) p.in_channels = (int)v;
    if (find_json_number(s, "hidden_size", v)) p.hidden_size = (int)v;
    if (find_json_number(s, "context_dim", v)) p.context_dim = (int)v;
    if (find_json_number(s, "depth", v)) p.depth = (int)v;
    if (find_json_number(s, "num_heads", v)) p.num_heads = (int)v;
    if (find_json_number(s, "patch_size", v)) p.patch_size = (int)v;
    if (find_json_number(s, "decoder_hidden_size", v)) p.decoder_hidden_size = (int)v;
    if (find_json_number(s, "num_decoder_blocks", v)) p.num_decoder_blocks = (int)v;
    if (find_json_number(s, "window_size", v)) p.window_size = (int)v;
    if (find_json_number(s, "shift_window", v)) p.shift_window = (int)v;
    if (find_json_number(s, "time_factor", v)) p.time_factor = (float)v;
    if (find_json_number(s, "steps", v)) p.steps = (int)v;
    if (find_json_number(s, "guidance_scale", v)) p.guidance_scale = (float)v;
    find_json_pair(s, "cfg_interval", p.cfg_low, p.cfg_high);
    find_json_pair(s, "clamp_range", p.clamp_min, p.clamp_max);

    // Infer depth / decoder_hidden_size from tensors if config_json was missing.
    if (s.empty()) {
        int d = 0;
        while (m.has("blocks." + std::to_string(d) + ".norm1.weight")) ++d;
        if (d > 0) p.depth = d;
        if (T* ip = m.try_get("decoder.input_proj.weight")) p.decoder_hidden_size = (int)ip->ne[1];
    }
    return p;
}

D3DWindowPartition d3d_window_partition(const std::vector<std::array<int, 3>>& coords,
                                        int window_size, int shift_window) {
    const int N = (int)coords.size();
    D3DWindowPartition wp;
    wp.fwd.resize(N);
    wp.bwd.resize(N);
    if (N == 0) return wp;

    int max_c[3] = { 0, 0, 0 };
    for (int i = 0; i < N; ++i)
        for (int a = 0; a < 3; ++a)
            max_c[a] = std::max(max_c[a], coords[i][a] + shift_window);

    int nw[3];
    for (int a = 0; a < 3; ++a) nw[a] = (max_c[a] + window_size) / window_size;
    const int64_t off0 = (int64_t)nw[1] * nw[2];
    const int64_t off1 = (int64_t)nw[2];

    std::vector<std::pair<int64_t, int32_t>> keys(N);
    for (int i = 0; i < N; ++i) {
        int wx = (coords[i][0] + shift_window) / window_size;
        int wy = (coords[i][1] + shift_window) / window_size;
        int wz = (coords[i][2] + shift_window) / window_size;
        keys[i] = { wx * off0 + wy * off1 + wz, (int32_t)i };
    }
    std::stable_sort(keys.begin(), keys.end(), [](const auto& a, const auto& b) { return a.first < b.first; });

    for (int i = 0; i < N; ++i) {
        wp.fwd[i] = keys[i].second;
        wp.bwd[keys[i].second] = (int32_t)i;
    }
    for (int i = 0; i < N; ) {
        int j = i + 1;
        while (j < N && keys[j].first == keys[i].first) ++j;
        wp.starts.push_back(i);
        wp.lens.push_back(j - i);
        i = j;
    }
    return wp;
}

void D3DRopeTable::init(int hidden_size, int num_heads, int initial_max_coord) {
    const int hd = hidden_size / num_heads;
    half = hd / 2;
    fd = half / 3;
    max_coord = 0;
    freqs.resize((size_t)fd);
    for (int j = 0; j < fd; ++j) {
        freqs[(size_t)j] = 1.0f / std::pow(10000.0f, (float)j / (float)fd);
    }
    cos_lut.clear();
    sin_lut.clear();
    if (initial_max_coord > 0) ensure_coord(initial_max_coord);
}

void D3DRopeTable::ensure_coord(int needed_max_coord) {
    static constexpr int kMaxLutCoord = 512;
    if (fd <= 0 || needed_max_coord <= max_coord || max_coord >= kMaxLutCoord) return;
    const int next_max = std::min(kMaxLutCoord, std::max(needed_max_coord, max_coord > 0 ? max_coord * 2 : 64));
    cos_lut.resize((size_t)next_max * (size_t)fd);
    sin_lut.resize((size_t)next_max * (size_t)fd);
    for (int c = max_coord; c < next_max; ++c) {
        float* c_row = cos_lut.data() + (size_t)c * (size_t)fd;
        float* s_row = sin_lut.data() + (size_t)c * (size_t)fd;
        const float cf = (float)c;
        for (int j = 0; j < fd; ++j) {
            const float ang = cf * freqs[(size_t)j];
            c_row[j] = std::cos(ang);
            s_row[j] = std::sin(ang);
        }
    }
    max_coord = next_max;
}

void D3DRopeTable::fill(const std::vector<std::array<int, 3>>& coords,
                        std::vector<float>& rcos, std::vector<float>& rsin) {
    const size_t n = coords.size();
    const size_t total = n * (size_t)half;
    const bool resized = (rcos.size() != total || rsin.size() != total);
    if (resized) {
        rcos.assign(total, 1.0f);
        rsin.assign(total, 0.0f);
    }
    if (n == 0 || fd <= 0) return;

    int hi = 0;
    bool all_nonneg = true;
    for (size_t i = 0; i < n; ++i) {
        const int cx = coords[i][0], cy = coords[i][1], cz = coords[i][2];
        if ((cx | cy | cz) < 0) all_nonneg = false;
        if (cx > hi) hi = cx;
        if (cy > hi) hi = cy;
        if (cz > hi) hi = cz;
    }
    ensure_coord(hi + 1);

    const size_t chunk_bytes = (size_t)fd * sizeof(float);
    const int tail_start = 3 * fd;
    const bool has_tail = !resized && tail_start < half;
    if (all_nonneg && hi < max_coord) {
        for (size_t i = 0; i < n; ++i) {
            float* c_dst = rcos.data() + i * (size_t)half;
            float* s_dst = rsin.data() + i * (size_t)half;
            for (int a = 0; a < 3; ++a) {
                const size_t off = (size_t)coords[i][a] * (size_t)fd;
                std::memcpy(c_dst + (size_t)a * (size_t)fd, cos_lut.data() + off, chunk_bytes);
                std::memcpy(s_dst + (size_t)a * (size_t)fd, sin_lut.data() + off, chunk_bytes);
            }
            if (has_tail) {
                std::fill(c_dst + tail_start, c_dst + half, 1.0f);
                std::fill(s_dst + tail_start, s_dst + half, 0.0f);
            }
        }
        return;
    }

    for (size_t i = 0; i < n; ++i) {
        float* c_dst = rcos.data() + i * (size_t)half;
        float* s_dst = rsin.data() + i * (size_t)half;
        for (int a = 0; a < 3; ++a) {
            const int coord = coords[i][a];
            if (coord >= 0 && coord < max_coord) {
                const size_t off = (size_t)coord * (size_t)fd;
                std::memcpy(c_dst + (size_t)a * (size_t)fd, cos_lut.data() + off, chunk_bytes);
                std::memcpy(s_dst + (size_t)a * (size_t)fd, sin_lut.data() + off, chunk_bytes);
            } else {
                const float cf = (float)coord;
                for (int j = 0; j < fd; ++j) {
                    const float ang = cf * freqs[(size_t)j];
                    c_dst[(size_t)a * (size_t)fd + (size_t)j] = std::cos(ang);
                    s_dst[(size_t)a * (size_t)fd + (size_t)j] = std::sin(ang);
                }
            }
        }
        if (has_tail) {
            std::fill(c_dst + tail_start, c_dst + half, 1.0f);
            std::fill(s_dst + tail_start, s_dst + half, 0.0f);
        }
    }
}

bool D3DWindowCache::select(const std::vector<std::array<int, 3>>& coords,
                            int win_size, int shift_win,
                            D3DWindowPartition& win0, D3DWindowPartition& win1) {
    if (window_size != win_size || shift_window != shift_win) {
        entries.clear();
        active = -1;
        evict_ = 0;
        calls_ = 0;
        window_size = win_size;
        shift_window = shift_win;
    }

    const size_t bytes = coords.size() * sizeof(std::array<int, 3>);
    for (size_t k = 0; k < entries.size(); ++k) {
        if (entries[k].coords.size() == coords.size() &&
            (bytes == 0 || std::memcmp(entries[k].coords.data(), coords.data(), bytes) == 0)) {
            if ((int)k == active) return false;
            if (active >= 0) {
                std::swap(win0, entries[(size_t)active].win0);
                std::swap(win1, entries[(size_t)active].win1);
            }
            std::swap(win0, entries[k].win0);
            std::swap(win1, entries[k].win1);
            active = (int)k;
            return false;
        }
    }

    // Compute before mutating the active slot for exception safety.
    D3DWindowPartition new_win0 = d3d_window_partition(coords, win_size, 0);
    D3DWindowPartition new_win1 = d3d_window_partition(coords, win_size, shift_win);
    if (active >= 0) {
        std::swap(win0, entries[(size_t)active].win0);
        std::swap(win1, entries[(size_t)active].win1);
        active = -1;
    }
    win0 = std::move(new_win0);
    win1 = std::move(new_win1);

    // Leave single-view runs with zero cached copies.
    if (calls_ == 0) {
        calls_ = 1;
        return true;
    }

    if (entries.size() < kMaxEntries) {
        active = (int)entries.size();
        entries.push_back({ coords, {}, {} });
    } else {
        active = evict_;
        evict_ = (evict_ + 1) % (int)kMaxEntries;
        auto& slot = entries[(size_t)active];
        slot.coords = coords;
        slot.win0 = {};
        slot.win1 = {};
    }
    return true;
}

D3DRunner::D3DRunner(const Model& m, const D3DParams& p,
                     const std::vector<std::array<int, 3>>& coords, int n_cond)
    : m_(m), p_(p), N_((int)coords.size()), Lc_(n_cond) {
    set_coords(coords);
    const int half = p_.hidden_size / p_.num_heads / 2;
    if (!m_.sched && N_ > 0 && p_.depth > 0) {
        auto per = std::make_unique<Persistent>();
        const auto buft = ggml_backend_get_default_buffer_type(m_.backend);
        per->alloc = ggml_gallocr_new(buft);
        per->aux_alloc = ggml_gallocr_new(buft);

        const int D = p_.hidden_size;
        const int P3_in = p_.patch_size * p_.patch_size * p_.patch_size * p_.in_channels;
        const size_t base_bytes =
            (2u * (size_t)N_ * (size_t)half + 2u * (size_t)D * (size_t)N_ + (size_t)D + (size_t)P3_in * (size_t)N_) * sizeof(float)
            + 4u * (size_t)N_ * sizeof(int32_t);

        if (per->alloc && per->aux_alloc &&
            has_vram_for(m_.backend, base_bytes, kVramReserveDefault) &&
            per->base.init(10)) {
            per->rcos  = ggml_new_tensor_4d(per->base.ctx, GGML_TYPE_F32, 1, half, 1, N_);
            per->rsin  = ggml_new_tensor_4d(per->base.ctx, GGML_TYPE_F32, 1, half, 1, N_);
            per->fwd0  = ggml_new_tensor_1d(per->base.ctx, GGML_TYPE_I32, N_);
            per->bwd0  = ggml_new_tensor_1d(per->base.ctx, GGML_TYPE_I32, N_);
            per->fwd1  = ggml_new_tensor_1d(per->base.ctx, GGML_TYPE_I32, N_);
            per->bwd1  = ggml_new_tensor_1d(per->base.ctx, GGML_TYPE_I32, N_);
            per->t_emb = ggml_new_tensor_1d(per->base.ctx, GGML_TYPE_F32, D);
            per->h[0]  = ggml_new_tensor_2d(per->base.ctx, GGML_TYPE_F32, D, N_);
            per->h[1]  = ggml_new_tensor_2d(per->base.ctx, GGML_TYPE_F32, D, N_);
            per->x_in  = ggml_new_tensor_2d(per->base.ctx, GGML_TYPE_F32, P3_in, N_);
            if (per->base.allocate(m_.backend)) {
                const int dhalf = p_.depth / 2;
                per->n_skips = std::max(0, p_.depth - dhalf - 1);
                per->min_skip_layer = std::max(0, dhalf - per->n_skips);
                if (per->n_skips > 0) {
                    const size_t skip_bytes = (size_t)per->n_skips * (size_t)D * (size_t)N_ * sizeof(ggml_fp16_t);
                    if (has_vram_for(m_.backend, skip_bytes, 1024ull * 1024 * 1024) &&
                        per->skips_store.init((size_t)per->n_skips)) {
                        per->skips_gpu.resize((size_t)per->n_skips, nullptr);
                        for (int i = 0; i < per->n_skips; ++i) {
                            per->skips_gpu[(size_t)i] = ggml_new_tensor_2d(per->skips_store.ctx, GGML_TYPE_F16, D, N_);
                        }
                        if (!per->skips_store.allocate(m_.backend)) {
                            per->skips_store.reset();
                            per->skips_gpu.clear();
                        }
                    }
                }
                persistent_ = std::move(per);
                upload_coords();
            }
        }
    }
}

void D3DRunner::set_coords(const std::vector<std::array<int, 3>>& coords) {
    if (coords.size() != (size_t)N_) throw std::invalid_argument("d3d: patch count changed");
    const bool cache_miss = win_cache_.select(coords, p_.window_size, p_.shift_window, win0_, win1_);

    if (cache_miss && std::strncmp(ggml_backend_name(m_.backend), "ROCm", 4) == 0) {
        int padded = 0, extra = 0;
        for (const auto* win : { &win0_, &win1_ }) {
            for (int len : win->lens) {
                const int pad = (int)d3d_detail::window_pad(len);
                padded += pad != 0;
                extra += pad;
            }
        }
        if (extra) {
            printf("      [d3d] ROCm SDPA: N=%d padded_windows=%d pad_n=%d (local only)\n", N_, padded, extra);
            std::fflush(stdout);
        }
    }

    // Precompute 3D interleaved-pair RoPE tables [N * (head_dim / 2)] via 1D LUT.
    if (rope_table_.half == 0) {
        rope_table_.init(p_.hidden_size, p_.num_heads, p_.resolution / p_.patch_size);
    }
    rope_table_.fill(coords, rcos_, rsin_);

    if (persistent_) upload_coords();
}

void D3DRunner::upload_coords() {
    // Pad masks remain valid: the cache is keyed solely by attention lengths.
    auto& per = persistent_;
    ggml_backend_tensor_set(per->rcos, rcos_.data(), 0, rcos_.size() * sizeof(float));
    ggml_backend_tensor_set(per->rsin, rsin_.data(), 0, rsin_.size() * sizeof(float));
    ggml_backend_tensor_set(per->fwd0, win0_.fwd.data(), 0, win0_.fwd.size() * sizeof(int32_t));
    ggml_backend_tensor_set(per->bwd0, win0_.bwd.data(), 0, win0_.bwd.size() * sizeof(int32_t));
    ggml_backend_tensor_set(per->fwd1, win1_.fwd.data(), 0, win1_.fwd.size() * sizeof(int32_t));
    ggml_backend_tensor_set(per->bwd1, win1_.bwd.data(), 0, win1_.bwd.size() * sizeof(int32_t));
}

D3DRunner::~D3DRunner() = default;

std::vector<float> D3DRunner::run_t_embed(float t_scaled, bool use_persistent) {
    const int D = p_.hidden_size;
    const int half = D / 2;
    std::vector<float> tf(D);
    // Direct3D-V3 Timesteps: [sin, cos] order (opposite of TRELLIS.2's [cos, sin]).
    for (int j = 0; j < half; ++j) {
        float freq = std::exp(-std::log(10000.0f) * (float)j / (float)half);
        float a = t_scaled * freq;
        tf[j]        = std::sin(a);
        tf[half + j] = std::cos(a);
    }
    ggml_context* c = make_ctx(512);
    T* gt = ggml_new_tensor_1d(c, GGML_TYPE_F32, D); ggml_set_input(gt);
    T* y = lin(c, m_, "t_embedder.mlp.0", gt, p_.cast_f32);
    y = ggml_gelu_erf(c, y);
    y = lin(c, m_, "t_embedder.mlp.2", y, p_.cast_f32);
    if (use_persistent && persistent_) {
        T* w = ggml_cpy(c, y, persistent_->t_emb);
        try {
            exec_graph_no_readback(m_, c, persistent_->alloc, w, { { gt, tf.data() } }, {}, 512);
            ggml_free(c);
            return {};
        } catch (...) {
            ggml_free(c);
            throw;
        }
    }
    auto out = run_graph(m_, c, y, { { gt, tf.data() } }, {}, 512);
    ggml_free(c);
    return out;
}

std::vector<float> D3DRunner::run_x_embed(const std::vector<float>& x_in, bool use_persistent) {
    const int P3 = p_.patch_size * p_.patch_size * p_.patch_size * p_.in_channels;
    ggml_context* c = make_ctx(512);
    if (use_persistent && persistent_) {
        T* y = lin(c, m_, "x_embedder", persistent_->x_in, p_.cast_f32);
        T* w = ggml_cpy(c, y, persistent_->h[0]);
        try {
            exec_graph_no_readback(m_, c, persistent_->alloc, w, { { persistent_->x_in, x_in.data() } }, {}, 512);
            ggml_free(c);
            return {};
        } catch (...) {
            ggml_free(c);
            throw;
        }
    }
    T* gx = ggml_new_tensor_2d(c, GGML_TYPE_F32, P3, N_); ggml_set_input(gx);
    T* y = lin(c, m_, "x_embedder", gx, p_.cast_f32);
    auto out = run_graph(m_, c, y, { { gx, x_in.data() } }, {}, 512);
    ggml_free(c);
    return out;
}

std::vector<float> D3DRunner::run_block(int layer, const std::vector<float>& s_in,
                                        const std::vector<float>* skip_in,
                                        const std::vector<float>& t_emb, const float* cond, bool is_zero_cond) {
    const std::string b = "blocks." + std::to_string(layer);
    const int D = p_.hidden_size;
    const int hd = D / p_.num_heads;
    const int half = hd / 2;
    const size_t nwin_total = win0_.lens.size() + win1_.lens.size();
    const size_t max_nodes = nwin_total > 512 ? 32768 : (nwin_total > 256 ? 16384 : 8192);

    ggml_context* c = make_ctx(max_nodes);
    T* gh    = ggml_new_tensor_2d(c, GGML_TYPE_F32, D, N_);               ggml_set_input(gh);
    T* gt    = ggml_new_tensor_1d(c, GGML_TYPE_F32, D);                   ggml_set_input(gt);
    T* gcond = nullptr;
    T* gcos  = ggml_new_tensor_4d(c, GGML_TYPE_F32, 1, half, 1, N_);      ggml_set_input(gcos);
    T* gsin  = ggml_new_tensor_4d(c, GGML_TYPE_F32, 1, half, 1, N_);      ggml_set_input(gsin);
    T* gfwd0 = ggml_new_tensor_1d(c, GGML_TYPE_I32, N_);                  ggml_set_input(gfwd0);
    T* gbwd0 = ggml_new_tensor_1d(c, GGML_TYPE_I32, N_);                  ggml_set_input(gbwd0);
    T* gfwd1 = ggml_new_tensor_1d(c, GGML_TYPE_I32, N_);                  ggml_set_input(gfwd1);
    T* gbwd1 = ggml_new_tensor_1d(c, GGML_TYPE_I32, N_);                  ggml_set_input(gbwd1);

    std::vector<std::pair<T*, const void*>> ins = {
        { gh, s_in.data() }, { gt, t_emb.data() },
        { gcos, rcos_.data() }, { gsin, rsin_.data() },
        { gfwd0, win0_.fwd.data() }, { gbwd0, win0_.bwd.data() },
        { gfwd1, win1_.fwd.data() }, { gbwd1, win1_.bwd.data() },
    };

    if (!can_skip_cross(m_, b, is_zero_cond)) {
        gcond = ggml_new_tensor_2d(c, GGML_TYPE_F32, p_.context_dim, Lc_);
        ggml_set_input(gcond);
        ins.push_back({ gcond, cond });
    }
    T* h = gh;
    if (skip_in) {
        T* gsk = ggml_new_tensor_2d(c, GGML_TYPE_F32, D, N_); ggml_set_input(gsk);
        ins.push_back({ gsk, skip_in->data() });
        // torch.cat([skip_value, x], dim=-1) -> skip first, current second.
        h = ggml_concat(c, gsk, h, 0);   // [2*D, N]
        h = lin(c, m_, b + ".skip_linear", h, p_.cast_f32);
        h = layernorm(c, h, 1e-6f, m_.get(b + ".skip_norm.weight"), m_.get(b + ".skip_norm.bias"));
    }

    T* mb = lin(c, m_, b + ".adaLN_modulation.1", ggml_silu(c, gt), p_.cast_f32);   // [6*D]
    auto ch = [&](int j) { return ggml_view_1d(c, mb, D, (size_t)j * D * ggml_element_size(mb)); };
    T* shift_msa = ch(0), *scale_msa = ch(1), *gate_msa = ch(2);
    T* shift_mlp = ch(3), *scale_mlp = ch(4), *gate_mlp = ch(5);

    std::vector<T*> roots;
    T* hh = layernorm(c, h, 1e-6f, m_.get(b + ".norm1.weight"), m_.get(b + ".norm1.bias"));
    hh = modulate(c, hh, scale_msa, shift_msa);
    hh = d3d_self_attn(c, m_, b + ".attn1", hh, gcos, gsin, gfwd0, gbwd0, win0_, gfwd1, gbwd1, win1_, p_, nullptr, roots);
    h = ggml_add(c, h, ggml_mul(c, hh, gate_msa));

    h = cross_residual(c, m_, b, h, gcond, Lc_, p_, nullptr, nullptr, nullptr);

    hh = layernorm(c, h, 1e-6f, m_.get(b + ".norm3.weight"), m_.get(b + ".norm3.bias"));
    hh = modulate(c, hh, scale_mlp, shift_mlp);
    hh = lin(c, m_, b + ".mlp.fc1", hh, p_.cast_f32);
    hh = ggml_gelu_erf(c, hh);
    hh = lin(c, m_, b + ".mlp.fc2", hh, p_.cast_f32);
    h = ggml_add(c, h, ggml_mul(c, hh, gate_mlp));

    auto out = run_graph(m_, c, h, ins, roots, max_nodes);
    ggml_free(c);
    return out;
}

std::vector<float> D3DRunner::run_windowed_attn_only(const std::string& pre, const std::vector<float>& compact) {
    const int D = p_.hidden_size;
    const int hd = D / p_.num_heads;
    const int half = hd / 2;
    const size_t nwin_total = win0_.lens.size() + win1_.lens.size();
    const size_t max_nodes = nwin_total > 512 ? 32768 : (nwin_total > 256 ? 16384 : 8192);

    ggml_context* c = make_ctx(max_nodes);
    T* gx    = ggml_new_tensor_2d(c, GGML_TYPE_F32, D, N_);          ggml_set_input(gx);
    T* gcos  = ggml_new_tensor_4d(c, GGML_TYPE_F32, 1, half, 1, N_); ggml_set_input(gcos);
    T* gsin  = ggml_new_tensor_4d(c, GGML_TYPE_F32, 1, half, 1, N_); ggml_set_input(gsin);
    T* gfwd0 = ggml_new_tensor_1d(c, GGML_TYPE_I32, N_);             ggml_set_input(gfwd0);
    T* gbwd0 = ggml_new_tensor_1d(c, GGML_TYPE_I32, N_);             ggml_set_input(gbwd0);
    T* gfwd1 = ggml_new_tensor_1d(c, GGML_TYPE_I32, N_);             ggml_set_input(gfwd1);
    T* gbwd1 = ggml_new_tensor_1d(c, GGML_TYPE_I32, N_);             ggml_set_input(gbwd1);

    std::vector<T*> roots;
    T* y = d3d_self_attn(c, m_, pre, gx, gcos, gsin, gfwd0, gbwd0, win0_, gfwd1, gbwd1, win1_, p_,
                         persistent_ ? &persistent_->pad_masks : nullptr, roots);
    auto out = run_graph(m_, c, y, {
        { gx, compact.data() }, { gcos, rcos_.data() }, { gsin, rsin_.data() },
        { gfwd0, win0_.fwd.data() }, { gbwd0, win0_.bwd.data() },
        { gfwd1, win1_.fwd.data() }, { gbwd1, win1_.bwd.data() },
    }, roots, max_nodes, persistent_ ? persistent_->alloc : nullptr);
    ggml_free(c);
    return out;
}

std::vector<float> D3DRunner::run_decoder_gpu(const std::vector<float>& x_raw, int cur_h) {
    const int P3 = p_.patch_size * p_.patch_size * p_.patch_size;
    const int C  = p_.decoder_hidden_size;
    const int D  = p_.hidden_size;
    Persistent& per = *persistent_;

    if (!per.ensure_decoder_gpu(m_.backend, C, P3, D, N_)) {
        std::vector<float> s = tensor_to_f32(per.h[cur_h]);
        return run_decoder(x_raw, s);
    }
    per.mod_cache.init(m_.backend, C, P3, N_, /*allow_gpu=*/true);

    // 1. decoder.input_proj (Linear(1 -> C)) on host (parallel, bit-exact per voxel).
    std::vector<float> ip_w = tensor_to_f32(m_.get("decoder.input_proj.weight"));   // [C]
    std::vector<float> ip_b = tensor_to_f32(m_.get("decoder.input_proj.bias"));     // [C]
    const size_t total_vox = (size_t)N_ * (size_t)P3;
    std::vector<float> x(total_vox * (size_t)C);
    parallel_for_elems(total_vox, [&](size_t i0, size_t i1) {
        for (size_t i = i0; i < i1; ++i) {
            const float xv = x_raw[i];
            float* dst = x.data() + i * (size_t)C;
            for (int c = 0; c < C; ++c) dst[c] = xv * ip_w[(size_t)c] + ip_b[(size_t)c];
        }
    });
    ggml_backend_tensor_set(per.x_gpu, x.data(), 0, ggml_nbytes(per.x_gpu));

    // Reuse dead ping-pong buffer h[1 - cur_h] for compact [D, N].
    T* s_gpu = per.h[cur_h];
    T* compact_gpu = per.h[1 - cur_h];
    T* attended_gpu = per.attended_gpu;

    const size_t nwin_total = win0_.lens.size() + win1_.lens.size();
    const size_t attn_nodes = nwin_total > 512 ? 32768 : (nwin_total > 256 ? 16384 : 8192);

    // 2. num_decoder_blocks PixelAttentionBlocks, chunked over tokens, keeping x/s/compact/attended on GPU.
    constexpr int kChunk = 4096;
    for (int bi = 0; bi < p_.num_decoder_blocks; ++bi) {
        const std::string bp = "decoder.res_blocks." + std::to_string(bi);

        // Pre-attention chunked loop: norm1 -> adaLN shift/scale -> compact_proj (+ save slots 2..5).
        for (int r0 = 0; r0 < N_; r0 += kChunk) {
            const int nr = std::min(kChunk, N_ - r0);
            ggml_context* c = make_ctx(1024);
            try {
                T* gx = ggml_cont(c, ggml_view_3d(c, per.x_gpu, C, P3, nr,
                                                  per.x_gpu->nb[1], per.x_gpu->nb[2],
                                                  (size_t)r0 * per.x_gpu->nb[2]));
                T* gy = ggml_cont(c, ggml_view_2d(c, s_gpu, D, nr,
                                                  s_gpu->nb[1], (size_t)r0 * s_gpu->nb[1]));

                T* mod = lin(c, m_, bp + ".adaLN_modulation.1", ggml_silu(c, gy), p_.cast_f32);
                mod = ggml_reshape_4d(c, mod, C, 6, P3, nr);
                auto slot = [&](int k) {
                    return ggml_reshape_3d(c, ggml_cont(c, ggml_view_4d(c, mod, C, 1, P3, nr,
                                           mod->nb[1], mod->nb[2], mod->nb[3], (size_t)k * mod->nb[1])), C, P3, nr);
                };
                T* shift1 = slot(0), *scale1 = slot(1);
                std::vector<T*> roots;
                T* host_slots[4] = { nullptr, nullptr, nullptr, nullptr };
                if (per.mod_cache.mode == ModMode::Gpu) {
                    for (int k = 0; k < 4; ++k) {
                        T* sk = slot(k + 2);
                        T* dst = ggml_view_3d(c, per.mod_cache.gpu[k], C, P3, nr,
                                              per.mod_cache.gpu[k]->nb[1], per.mod_cache.gpu[k]->nb[2],
                                              (size_t)r0 * per.mod_cache.gpu[k]->nb[2]);
                        T* w = ggml_cpy(c, sk, dst);
                        ggml_set_output(w);
                        roots.push_back(w);
                    }
                } else if (per.mod_cache.mode == ModMode::Host) {
                    for (int k = 0; k < 4; ++k) {
                        host_slots[k] = slot(k + 2);
                        ggml_set_output(host_slots[k]);
                        roots.push_back(host_slots[k]);
                    }
                }
                T* xn = layernorm(c, gx, 1e-6f, m_.get(bp + ".norm1.weight"), m_.get(bp + ".norm1.bias"));
                xn = modulate(c, xn, scale1, shift1);
                T* flat = ggml_reshape_2d(c, xn, (int64_t)C * P3, nr);
                T* cmp = lin(c, m_, bp + ".compact_proj", flat, p_.cast_f32);   // [D, nr]
                T* cmp_dst = ggml_view_2d(c, compact_gpu, D, nr,
                                          compact_gpu->nb[1], (size_t)r0 * compact_gpu->nb[1]);
                T* w_cmp = ggml_cpy(c, cmp, cmp_dst);

                exec_graph_no_readback(m_, c, per.alloc, w_cmp, {}, roots, 1024);
                if (per.mod_cache.mode == ModMode::Host) {
                    const size_t off = (size_t)r0 * (size_t)P3 * (size_t)C;
                    for (int k = 0; k < 4; ++k) {
                        ggml_backend_tensor_get(host_slots[k], per.mod_cache.host[k].data() + off,
                                                0, ggml_nbytes(host_slots[k]));
                    }
                }
                ggml_free(c);
            } catch (...) {
                ggml_free(c);
                throw;
            }
        }

        // Full-sequence windowed self-attention on compact tokens [D, N] -> attended_gpu [D, N].
        {
            ggml_context* c = make_ctx(attn_nodes);
            try {
                std::vector<T*> roots;
                T* y = d3d_self_attn(c, m_, bp + ".attn1", compact_gpu,
                                     per.rcos, per.rsin,
                                     per.fwd0, per.bwd0, win0_,
                                     per.fwd1, per.bwd1, win1_,
                                     p_, &per.pad_masks, roots);
                T* w_att = ggml_cpy(c, y, attended_gpu);
                exec_graph_no_readback(m_, c, per.alloc, w_att, {}, roots, attn_nodes);
                ggml_free(c);
            } catch (...) {
                ggml_free(c);
                throw;
            }
        }

        // Post-attention chunked loop: unproj + gate1 + norm2/adaLN + per-voxel MLP + gate2.
        for (int r0 = 0; r0 < N_; r0 += kChunk) {
            const int nr = std::min(kChunk, N_ - r0);
            ggml_context* c = make_ctx(1024);
            try {
                T* gx = ggml_cont(c, ggml_view_3d(c, per.x_gpu, C, P3, nr,
                                                  per.x_gpu->nb[1], per.x_gpu->nb[2],
                                                  (size_t)r0 * per.x_gpu->nb[2]));
                T* ga = ggml_cont(c, ggml_view_2d(c, attended_gpu, D, nr,
                                                  attended_gpu->nb[1], (size_t)r0 * attended_gpu->nb[1]));

                std::vector<std::pair<T*, const void*>> ins;
                T* gate1 = nullptr, *shift2 = nullptr, *scale2 = nullptr, *gate2 = nullptr;
                if (per.mod_cache.mode == ModMode::Gpu) {
                    auto saved_slot = [&](int k) {
                        return ggml_cont(c, ggml_view_3d(c, per.mod_cache.gpu[k], C, P3, nr,
                                                         per.mod_cache.gpu[k]->nb[1], per.mod_cache.gpu[k]->nb[2],
                                                         (size_t)r0 * per.mod_cache.gpu[k]->nb[2]));
                    };
                    gate1 = saved_slot(0);
                    shift2 = saved_slot(1);
                    scale2 = saved_slot(2);
                    gate2 = saved_slot(3);
                } else if (per.mod_cache.mode == ModMode::Host) {
                    const size_t off = (size_t)r0 * (size_t)P3 * (size_t)C;
                    auto in_slot = [&](int k) {
                        T* t = ggml_new_tensor_3d(c, GGML_TYPE_F32, C, P3, nr);
                        ggml_set_input(t);
                        ins.push_back({ t, per.mod_cache.host[k].data() + off });
                        return t;
                    };
                    gate1 = in_slot(0);
                    shift2 = in_slot(1);
                    scale2 = in_slot(2);
                    gate2 = in_slot(3);
                } else {
                    T* gy = ggml_cont(c, ggml_view_2d(c, s_gpu, D, nr,
                                                      s_gpu->nb[1], (size_t)r0 * s_gpu->nb[1]));
                    T* mod = lin(c, m_, bp + ".adaLN_modulation.1", ggml_silu(c, gy), p_.cast_f32);
                    mod = ggml_reshape_4d(c, mod, C, 6, P3, nr);
                    auto slot = [&](int k) {
                        return ggml_reshape_3d(c, ggml_cont(c, ggml_view_4d(c, mod, C, 1, P3, nr,
                                               mod->nb[1], mod->nb[2], mod->nb[3], (size_t)k * mod->nb[1])), C, P3, nr);
                    };
                    gate1 = slot(2); shift2 = slot(3); scale2 = slot(4); gate2 = slot(5);
                }

                T* unp = ggml_reshape_3d(c, lin(c, m_, bp + ".compact_unproj", ga, p_.cast_f32), C, P3, nr);
                T* res = ggml_add(c, gx, ggml_mul(c, gate1, unp));

                T* xn2 = layernorm(c, res, 1e-6f, m_.get(bp + ".norm2.weight"), m_.get(bp + ".norm2.bias"));
                xn2 = modulate(c, xn2, scale2, shift2);
                T* mlp = lin(c, m_, bp + ".mlp.fc1", xn2, p_.cast_f32);
                mlp = ggml_gelu_erf(c, mlp);
                mlp = lin(c, m_, bp + ".mlp.fc2", mlp, p_.cast_f32);
                T* out = ggml_add(c, res, ggml_mul(c, gate2, mlp));

                T* x_dst = ggml_view_3d(c, per.x_gpu, C, P3, nr,
                                        per.x_gpu->nb[1], per.x_gpu->nb[2],
                                        (size_t)r0 * per.x_gpu->nb[2]);
                T* w_x = ggml_cpy(c, out, x_dst);
                exec_graph_no_readback(m_, c, per.alloc, w_x, ins, {}, 1024);
                ggml_free(c);
            } catch (...) {
                ggml_free(c);
                throw;
            }
        }
    }

    ggml_backend_tensor_get(per.x_gpu, x.data(), 0, ggml_nbytes(per.x_gpu));

    // 3. DecoderFinalLayer: non-affine LN(eps=1e-6) -> linear(C -> 1) -> clamp[-1, 1] on host (parallel, bit-exact).
    std::vector<float> fw = tensor_to_f32(m_.get("decoder.final_layer.linear.weight"));   // [C]
    std::vector<float> fb = tensor_to_f32(m_.get("decoder.final_layer.linear.bias"));     // [1]
    std::vector<float> sdf(total_vox);
    parallel_for_elems(total_vox, [&](size_t i0, size_t i1) {
        for (size_t i = i0; i < i1; ++i) {
            const float* v = x.data() + i * (size_t)C;
            float mean = 0.0f;
            for (int c = 0; c < C; ++c) mean += v[c];
            mean /= (float)C;
            float var = 0.0f;
            for (int c = 0; c < C; ++c) { float d = v[c] - mean; var += d * d; }
            float inv_std = 1.0f / std::sqrt(var / (float)C + 1e-6f);
            float acc = fb[0];
            for (int c = 0; c < C; ++c) acc += ((v[c] - mean) * inv_std) * fw[(size_t)c];
            sdf[i] = std::clamp(acc, -1.0f, 1.0f);
        }
    });
    return sdf;
}

std::vector<float> D3DRunner::run_decoder(const std::vector<float>& x_raw, const std::vector<float>& s) {
    const int P3 = p_.patch_size * p_.patch_size * p_.patch_size;
    const int C  = p_.decoder_hidden_size;
    const int D  = p_.hidden_size;

    // 1. decoder.input_proj (Linear(1 -> C)) on host (parallel, bit-exact per voxel).
    std::vector<float> ip_w = tensor_to_f32(m_.get("decoder.input_proj.weight"));   // [C]
    std::vector<float> ip_b = tensor_to_f32(m_.get("decoder.input_proj.bias"));     // [C]
    const size_t total_vox = (size_t)N_ * (size_t)P3;
    std::vector<float> x(total_vox * (size_t)C);
    parallel_for_elems(total_vox, [&](size_t i0, size_t i1) {
        for (size_t i = i0; i < i1; ++i) {
            const float xv = x_raw[i];
            float* dst = x.data() + i * (size_t)C;
            for (int c = 0; c < C; ++c) dst[c] = xv * ip_w[(size_t)c] + ip_b[(size_t)c];
        }
    });

    DecModCache local_mod;
    DecModCache& mod_cache = persistent_ ? persistent_->mod_cache : local_mod;
    mod_cache.init(m_.backend, C, P3, N_, /*allow_gpu=*/persistent_ != nullptr);
    ggml_gallocr_t reused_alloc = persistent_ ? persistent_->alloc : nullptr;

    // 2. num_decoder_blocks PixelAttentionBlocks, chunked over tokens.
    constexpr int kChunk = 4096;
    for (int bi = 0; bi < p_.num_decoder_blocks; ++bi) {
        const std::string bp = "decoder.res_blocks." + std::to_string(bi);
        std::vector<float> compact((size_t)N_ * D);

        // Pre-attention chunked loop: norm1 -> adaLN shift/scale -> compact_proj (+ save slots 2..5).
        for (int r0 = 0; r0 < N_; r0 += kChunk) {
            const int nr = std::min(kChunk, N_ - r0);
            ggml_context* c = make_ctx(1024);
            try {
                T* gx = ggml_new_tensor_3d(c, GGML_TYPE_F32, C, P3, nr); ggml_set_input(gx);
                T* gy = ggml_new_tensor_2d(c, GGML_TYPE_F32, D, nr);     ggml_set_input(gy);

                T* mod = lin(c, m_, bp + ".adaLN_modulation.1", ggml_silu(c, gy), p_.cast_f32);
                mod = ggml_reshape_4d(c, mod, C, 6, P3, nr);
                auto slot = [&](int k) {
                    return ggml_reshape_3d(c, ggml_cont(c, ggml_view_4d(c, mod, C, 1, P3, nr,
                                           mod->nb[1], mod->nb[2], mod->nb[3], (size_t)k * mod->nb[1])), C, P3, nr);
                };
                T* shift1 = slot(0), *scale1 = slot(1);
                std::vector<T*> roots;
                T* host_slots[4] = { nullptr, nullptr, nullptr, nullptr };
                if (mod_cache.mode == ModMode::Gpu) {
                    for (int k = 0; k < 4; ++k) {
                        T* sk = slot(k + 2);
                        T* dst = ggml_view_3d(c, mod_cache.gpu[k], C, P3, nr,
                                              mod_cache.gpu[k]->nb[1], mod_cache.gpu[k]->nb[2],
                                              (size_t)r0 * mod_cache.gpu[k]->nb[2]);
                        T* w = ggml_cpy(c, sk, dst);
                        ggml_set_output(w);
                        roots.push_back(w);
                    }
                } else if (mod_cache.mode == ModMode::Host) {
                    for (int k = 0; k < 4; ++k) {
                        host_slots[k] = slot(k + 2);
                        ggml_set_output(host_slots[k]);
                        roots.push_back(host_slots[k]);
                    }
                }
                T* xn = layernorm(c, gx, 1e-6f, m_.get(bp + ".norm1.weight"), m_.get(bp + ".norm1.bias"));
                xn = modulate(c, xn, scale1, shift1);
                T* flat = ggml_reshape_2d(c, xn, (int64_t)C * P3, nr);
                T* cmp = lin(c, m_, bp + ".compact_proj", flat, p_.cast_f32);   // [D, nr]

                ggml_gallocr_t alloc = reused_alloc ? reused_alloc
                                                    : ggml_gallocr_new(ggml_backend_get_default_buffer_type(m_.backend));
                try {
                    exec_graph_no_readback(m_, c, alloc, cmp, {
                        { gx, x.data() + (size_t)r0 * P3 * C },
                        { gy, s.data() + (size_t)r0 * D },
                    }, roots, 1024);
                    ggml_backend_tensor_get(cmp, compact.data() + (size_t)r0 * D, 0, ggml_nbytes(cmp));
                    if (mod_cache.mode == ModMode::Host) {
                        const size_t off = (size_t)r0 * (size_t)P3 * (size_t)C;
                        for (int k = 0; k < 4; ++k) {
                            ggml_backend_tensor_get(host_slots[k], mod_cache.host[k].data() + off,
                                                    0, ggml_nbytes(host_slots[k]));
                        }
                    }
                    if (!reused_alloc) ggml_gallocr_free(alloc);
                } catch (...) {
                    if (!reused_alloc) ggml_gallocr_free(alloc);
                    throw;
                }
                ggml_free(c);
            } catch (...) {
                ggml_free(c);
                throw;
            }
        }

        // Full-sequence windowed self-attention on compact tokens [D, N].
        std::vector<float> attended = run_windowed_attn_only(bp + ".attn1", compact);

        // Post-attention chunked loop: unproj + gate1 + norm2/adaLN + per-voxel MLP + gate2.
        for (int r0 = 0; r0 < N_; r0 += kChunk) {
            const int nr = std::min(kChunk, N_ - r0);
            ggml_context* c = make_ctx(1024);
            try {
                T* gx = ggml_new_tensor_3d(c, GGML_TYPE_F32, C, P3, nr); ggml_set_input(gx);
                T* ga = ggml_new_tensor_2d(c, GGML_TYPE_F32, D, nr);     ggml_set_input(ga);
                std::vector<std::pair<T*, const void*>> ins = {
                    { gx, x.data() + (size_t)r0 * P3 * C },
                    { ga, attended.data() + (size_t)r0 * D },
                };

                T* gate1 = nullptr, *shift2 = nullptr, *scale2 = nullptr, *gate2 = nullptr;
                if (mod_cache.mode == ModMode::Gpu) {
                    auto saved_slot = [&](int k) {
                        return ggml_cont(c, ggml_view_3d(c, mod_cache.gpu[k], C, P3, nr,
                                                         mod_cache.gpu[k]->nb[1], mod_cache.gpu[k]->nb[2],
                                                         (size_t)r0 * mod_cache.gpu[k]->nb[2]));
                    };
                    gate1 = saved_slot(0);
                    shift2 = saved_slot(1);
                    scale2 = saved_slot(2);
                    gate2 = saved_slot(3);
                } else if (mod_cache.mode == ModMode::Host) {
                    const size_t off = (size_t)r0 * (size_t)P3 * (size_t)C;
                    auto in_slot = [&](int k) {
                        T* t = ggml_new_tensor_3d(c, GGML_TYPE_F32, C, P3, nr);
                        ggml_set_input(t);
                        ins.push_back({ t, mod_cache.host[k].data() + off });
                        return t;
                    };
                    gate1 = in_slot(0);
                    shift2 = in_slot(1);
                    scale2 = in_slot(2);
                    gate2 = in_slot(3);
                } else {
                    T* gy = ggml_new_tensor_2d(c, GGML_TYPE_F32, D, nr); ggml_set_input(gy);
                    ins.push_back({ gy, s.data() + (size_t)r0 * D });
                    T* mod = lin(c, m_, bp + ".adaLN_modulation.1", ggml_silu(c, gy), p_.cast_f32);
                    mod = ggml_reshape_4d(c, mod, C, 6, P3, nr);
                    auto slot = [&](int k) {
                        return ggml_reshape_3d(c, ggml_cont(c, ggml_view_4d(c, mod, C, 1, P3, nr,
                                               mod->nb[1], mod->nb[2], mod->nb[3], (size_t)k * mod->nb[1])), C, P3, nr);
                    };
                    gate1 = slot(2); shift2 = slot(3); scale2 = slot(4); gate2 = slot(5);
                }

                T* unp = ggml_reshape_3d(c, lin(c, m_, bp + ".compact_unproj", ga, p_.cast_f32), C, P3, nr);
                T* res = ggml_add(c, gx, ggml_mul(c, gate1, unp));

                T* xn2 = layernorm(c, res, 1e-6f, m_.get(bp + ".norm2.weight"), m_.get(bp + ".norm2.bias"));
                xn2 = modulate(c, xn2, scale2, shift2);
                T* mlp = lin(c, m_, bp + ".mlp.fc1", xn2, p_.cast_f32);
                mlp = ggml_gelu_erf(c, mlp);
                mlp = lin(c, m_, bp + ".mlp.fc2", mlp, p_.cast_f32);
                T* out = ggml_add(c, res, ggml_mul(c, gate2, mlp));

                auto chunk_out = run_graph(m_, c, out, ins, {}, 1024, reused_alloc);
                std::copy(chunk_out.begin(), chunk_out.end(), x.begin() + (size_t)r0 * P3 * C);
                ggml_free(c);
            } catch (...) {
                ggml_free(c);
                throw;
            }
        }
    }

    // 3. DecoderFinalLayer: non-affine LN(eps=1e-6) -> linear(C -> 1) -> clamp[-1, 1] on host (parallel, bit-exact).
    std::vector<float> fw = tensor_to_f32(m_.get("decoder.final_layer.linear.weight"));   // [C]
    std::vector<float> fb = tensor_to_f32(m_.get("decoder.final_layer.linear.bias"));     // [1]
    std::vector<float> sdf(total_vox);
    parallel_for_elems(total_vox, [&](size_t i0, size_t i1) {
        for (size_t i = i0; i < i1; ++i) {
            const float* v = x.data() + i * (size_t)C;
            float mean = 0.0f;
            for (int c = 0; c < C; ++c) mean += v[c];
            mean /= (float)C;
            float var = 0.0f;
            for (int c = 0; c < C; ++c) { float d = v[c] - mean; var += d * d; }
            float inv_std = 1.0f / std::sqrt(var / (float)C + 1e-6f);
            float acc = fb[0];
            for (int c = 0; c < C; ++c) acc += ((v[c] - mean) * inv_std) * fw[(size_t)c];
            sdf[i] = std::clamp(acc, -1.0f, 1.0f);
        }
    });
    return sdf;
}

std::vector<float> D3DRunner::forward(const std::vector<float>& x_in, float t, const float* cond) {
    const int half = p_.depth / 2;
    const int n_pops = std::max(0, p_.depth - half - 1);
    const int min_skip_layer = std::max(0, half - n_pops);

    if (persistent_) {
        Persistent& per = *persistent_;
        const int slot = per.select_cond(m_.backend, cond, p_.context_dim, Lc_);
        if (slot >= 0) {
            run_t_embed(t * p_.time_factor, true);
            run_x_embed(x_in, true);

            const bool skips_on_gpu = (int)per.skips_gpu.size() == n_pops;
            std::vector<std::vector<ggml_fp16_t>> skips_host;
            if (!skips_on_gpu) skips_host.reserve((size_t)n_pops);
            int skip_sp = 0;
            int cur_h = 0;

            const size_t nwin_total = win0_.lens.size() + win1_.lens.size();
            const size_t max_nodes = nwin_total > 512 ? 32768 : (nwin_total > 256 ? 16384 : 8192);

            for (int layer = 0; layer < p_.depth; ++layer) {
                const std::string b = "blocks." + std::to_string(layer);
                const int D = p_.hidden_size;

                T* skip_src_gpu = nullptr;
                T* skip_dst_gpu = nullptr;
                std::vector<float> skip_host_buf;
                const bool do_pop  = (layer > half);
                const bool do_push = (layer >= min_skip_layer && layer < half);
                if (do_pop) {
                    if (skips_on_gpu) {
                        --skip_sp;
                        skip_src_gpu = per.skips_gpu[(size_t)skip_sp];
                    } else {
                        skip_host_buf = f16_to_f32_vec(skips_host.back());
                        skips_host.pop_back();
                    }
                }
                if (do_push && skips_on_gpu) {
                    skip_dst_gpu = per.skips_gpu[(size_t)skip_sp];
                }

                const auto& cs = per.slots[slot];
                const bool skip_cross = can_skip_cross(m_, b, cs.is_zero_cond);
                std::pair<T*, T*> kv{};
                if (!skip_cross) kv = per.ensure_cross_kv(m_, p_, Lc_, slot, layer);

                ggml_context* c = make_ctx(max_nodes);
                try {
                    std::vector<std::pair<T*, const void*>> ins;
                    T* h = per.h[cur_h];
                    if (do_pop) {
                        T* gsk = nullptr;
                        if (skip_src_gpu) {
                            // Exact IEEE-754 F16 -> F32 round-trip matching host f16_to_f32_vec.
                            gsk = ggml_cast(c, skip_src_gpu, GGML_TYPE_F32);
                        } else {
                            gsk = ggml_new_tensor_2d(c, GGML_TYPE_F32, D, N_);
                            ggml_set_input(gsk);
                            ins.push_back({ gsk, skip_host_buf.data() });
                        }
                        h = ggml_concat(c, gsk, h, 0);   // [2*D, N]
                        h = lin(c, m_, b + ".skip_linear", h, p_.cast_f32);
                        h = layernorm(c, h, 1e-6f, m_.get(b + ".skip_norm.weight"), m_.get(b + ".skip_norm.bias"));
                    }

                    T* mb = lin(c, m_, b + ".adaLN_modulation.1", ggml_silu(c, per.t_emb), p_.cast_f32);
                    auto ch = [&](int j) { return ggml_view_1d(c, mb, D, (size_t)j * D * ggml_element_size(mb)); };
                    T* shift_msa = ch(0), *scale_msa = ch(1), *gate_msa = ch(2);
                    T* shift_mlp = ch(3), *scale_mlp = ch(4), *gate_mlp = ch(5);

                    std::vector<T*> roots;
                    T* hh = layernorm(c, h, 1e-6f, m_.get(b + ".norm1.weight"), m_.get(b + ".norm1.bias"));
                    hh = modulate(c, hh, scale_msa, shift_msa);
                    hh = d3d_self_attn(c, m_, b + ".attn1", hh,
                                       per.rcos, per.rsin,
                                       per.fwd0, per.bwd0, win0_,
                                       per.fwd1, per.bwd1, win1_,
                                       p_, &per.pad_masks, roots);
                    h = ggml_add(c, h, ggml_mul(c, hh, gate_msa));

                    h = cross_residual(c, m_, b, h, skip_cross ? nullptr : cs.cond, Lc_, p_,
                                       kv.first, kv.second, &per.pad_masks);

                    hh = layernorm(c, h, 1e-6f, m_.get(b + ".norm3.weight"), m_.get(b + ".norm3.bias"));
                    hh = modulate(c, hh, scale_mlp, shift_mlp);
                    hh = lin(c, m_, b + ".mlp.fc1", hh, p_.cast_f32);
                    hh = ggml_gelu_erf(c, hh);
                    hh = lin(c, m_, b + ".mlp.fc2", hh, p_.cast_f32);
                    h = ggml_add(c, h, ggml_mul(c, hh, gate_mlp));

                    if (skip_dst_gpu) {
                        // Direct F32 -> F16 round-to-nearest-even into resident skip slot.
                        T* w_skip = ggml_cpy(c, h, skip_dst_gpu);
                        ggml_set_output(w_skip);
                        roots.push_back(w_skip);
                    }
                    T* h_write = ggml_cpy(c, h, per.h[1 - cur_h]);
                    exec_graph_no_readback(m_, c, per.alloc, h_write, ins, roots, max_nodes);
                    ggml_free(c);
                } catch (...) {
                    ggml_free(c);
                    throw;
                }

                cur_h = 1 - cur_h;
                if (do_push) {
                    if (skips_on_gpu) {
                        ++skip_sp;
                    } else {
                        std::vector<float> s_host = tensor_to_f32(per.h[cur_h]);
                        skips_host.push_back(f32_to_f16_vec(s_host));
                    }
                }
            }
            return run_decoder_gpu(x_in, cur_h);
        }
    }

    // Fallback uncached path (still omits unused skips on even depth).
    std::vector<float> t_emb = run_t_embed(t * p_.time_factor, false);
    const bool is_zero_cond = zero_context(cond, (size_t)p_.context_dim * Lc_);
    std::vector<float> s = run_x_embed(x_in, false);
    std::vector<std::vector<ggml_fp16_t>> skips;
    skips.reserve((size_t)n_pops);
    for (int layer = 0; layer < p_.depth; ++layer) {
        std::vector<float> skip_buf;
        const std::vector<float>* skip_ptr = nullptr;
        if (layer > half) {
            skip_buf = f16_to_f32_vec(skips.back());
            skips.pop_back();
            skip_ptr = &skip_buf;
        }
        s = run_block(layer, s, skip_ptr, t_emb, cond, is_zero_cond);
        if (layer >= min_skip_layer && layer < half) {
            skips.push_back(f32_to_f16_vec(s));
        }
    }
    return run_decoder(x_in, s);
}

std::vector<float> d3d_sample_x0(D3DRunner& runner, const D3DParams& p,
                                 const float* cond, const float* uncond,
                                 uint32_t seed, const D3DMultiView* mv) {
    return d3d_detail::sample_x0(runner, p, cond, uncond, seed, mv);
}

} // namespace trellis
