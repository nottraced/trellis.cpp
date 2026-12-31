#include "flow_runner.h"
#include "trellis_args.h"
#include "sha256.h"
#include "trellis_model.h"
#include "trellis_debug.h"
#include "trellis_sched.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"

#include <algorithm>
#include <charconv>
#include <new>
#include <chrono>
#include <sstream>
#include <system_error>
#include <utility>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <stdexcept>
#if defined(_WIN32)
#include <io.h>
#else
#include <unistd.h>
#endif

namespace trellis {

static bool stdout_is_tty() {
#if defined(_WIN32)
    return _isatty(_fileno(stdout)) != 0;
#else
    return isatty(fileno(stdout)) != 0;
#endif
}

static void timestep_embedding(float t, std::vector<float>& out) {
    out.resize(256);
    for (int j = 0; j < 128; ++j) {
        float f = std::exp(-std::log(10000.f) * j / 128.f);
        out[j] = std::cos(t * f);
        out[128 + j] = std::sin(t * f);
    }
}

// The main graph always reads the same external addresses, including on backends
// that capture graphs. Archive a condition only when switching away from it.
// A single unguided view therefore needs one buffer and no device copies.
struct DitRunner::Persistent {
    struct Storage {
        using Context = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
        using Buffer = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;
        Context ctx{nullptr, ggml_free};
        Buffer buffer{nullptr, ggml_backend_buffer_free};
        explicit Storage(size_t n) {
            ctx.reset(ggml_init({ggml_tensor_overhead() * (n + 4), nullptr, true}));
            if (!ctx) throw std::bad_alloc();
        }
        bool allocate(ggml_backend_t backend) {
            buffer.reset(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
            return !!buffer;
        }
    };
    struct Slot : Storage {
        std::vector<ggml_tensor*> tensors;
        std::vector<float> cond;
        explicit Slot(const CrossKV& kv) : Storage(kv.tensors.size()) {
            for (auto* t : kv.tensors) tensors.push_back(ggml_dup_tensor(ctx.get(), t));
        }
    };

    Storage live;
    CrossKV kv;
    GraphExec prep;
    std::string active;
    std::vector<float> active_cond;
    std::map<std::string, std::unique_ptr<Slot>> saved;
    bool full = false;

    Persistent(const Model& m, int blocks)
        : live(2 + 2 * blocks), kv{live.ctx.get(), nullptr, {}}, prep(m) {}

    void select(ggml_backend_t backend, ggml_tensor* input, const float* cond) {
        const size_t bytes = ggml_nbytes(input);
        if (!active.empty() && active_cond.size() * sizeof(float) == bytes &&
            std::memcmp(active_cond.data(), cond, bytes) == 0) return;
        // Memoize the digest against an exact host snapshot. Hashing 16 MiB
        // on every CFG switch would eat much of the saved projection time.
        std::string key;
        for (const auto& entry : saved) {
            if (std::memcmp(entry.second->cond.data(), cond, bytes) == 0) {
                key = entry.first;
                break;
            }
        }
        if (key.empty()) {
            Sha256 hash;
            hash.update(cond, bytes);
            key = hash.finish();
        }
        if (!full && !active.empty() && saved.size() < kMaxViews + 1 && !saved.count(active)) {
            size_t free_bytes = 0, total = 0;
            if (auto* dev = ggml_backend_get_device(backend)) ggml_backend_dev_memory(dev, &free_bytes, &total);
            const size_t need = ggml_backend_buffer_get_size(live.buffer.get());
            auto slot = std::make_unique<Slot>(kv);
            if ((total && free_bytes < need + 512ull * 1024 * 1024) || !slot->allocate(backend)) {
                full = true; // keep serving existing entries, recompute other conditions
            } else {
                auto& dest = *saved.emplace(active, std::move(slot)).first->second;
                dest.cond = std::move(active_cond);
                for (size_t j = 0; j < kv.tensors.size(); ++j)
                    ggml_backend_tensor_copy_async(backend, backend, kv.tensors[j], dest.tensors[j]);
            }
        }
        active.clear();
        const auto it = saved.find(key);
        if (it != saved.end()) {
            for (size_t j = 0; j < kv.tensors.size(); ++j)
                ggml_backend_tensor_copy_async(backend, backend, it->second->tensors[j], kv.tensors[j]);
        } else {
            ggml_backend_tensor_set(input, cond, 0, bytes);
            if (prep.compute(kv.graph, "dit.cross_kv") != GGML_STATUS_SUCCESS)
                throw std::runtime_error("DitRunner: cross-attention KV compute failed");
        }
        active_cond.assign(cond, cond + bytes / sizeof(float));
        active = std::move(key);
    }
};

DitRunner::DitRunner(const Model& m, const DiTParams& p, int N, int n_cond,
                     const std::vector<float>& rcos, const std::vector<float>& rsin)
    : m_(m), p_(p), N_(N), Lc_(n_cond) {
    const char* disable = std::getenv("TRELLIS_NO_KV_CACHE");
    const bool cache = p.cache_cross_kv && !m.sched && !(disable && *disable && *disable != '0');
    const char* no_neg = std::getenv("TRELLIS_NO_CONST_NEG");
    // Short contexts already use exact SDPA even when FA is enabled.
    p_.allow_const_neg = p.allow_const_neg && !p.proj_mode && !m.sched &&
                         (Lc_ >= 256 || (g_no_fa && Lc_ > 1)) &&
                         !(no_neg && *no_neg && *no_neg != '0') &&
                         !std::getenv("TRELLIS_FA_NOMASK") && !std::getenv("TRELLIS_DBG_NAN");
    if (!build(cache)) {
        if (!cache && !p_.allow_const_neg) throw std::runtime_error("DitRunner: alloc failed");
        fprintf(stderr, "      [dit] allocation failed, retrying uncached\n");
        exec_.reset();
        persistent_.reset();
        inter_.clear();
        p_.allow_const_neg = false;
        neg_graph_ = nullptr;
        if (!build(false)) throw std::runtime_error("DitRunner: alloc failed");
    }
    if (persistent_) {
        ggml_backend_tensor_set(gcos_, rcos.data(), 0, rcos.size() * sizeof(float));
        ggml_backend_tensor_set(gsin_, rsin.data(), 0, rsin.size() * sizeof(float));
    } else {
        rcos_ = rcos; rsin_ = rsin;  // gallocr may reuse input buffers across runs
    }
}

bool DitRunner::build(bool cache) {
    const int half = p_.head_dim / 2;
    // Query-chunked FlashAttention creates several small mask/FA nodes per attention instead
    // of one giant quadratic mask. Give the graph generous HOST metadata headroom; this does
    // not reserve an equivalent amount of VRAM.
    static constexpr size_t kDitGraphNodes = 65536;
    size_t meta = ggml_tensor_overhead() * kDitGraphNodes +
                  ggml_graph_overhead_custom(kDitGraphNodes, false) + (1 << 20);
    if (p_.allow_const_neg)
        meta += ggml_tensor_overhead() * kDitGraphNodes + ggml_graph_overhead_custom(kDitGraphNodes, false)
              + ggml_graph_overhead_custom(2 * kDitGraphNodes, false);
    constexpr size_t prep_nodes = 8192;
    if (cache) meta += ggml_graph_overhead_custom(prep_nodes, false);
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init({ meta, nullptr, true }), ggml_free);
    if (!ctx) return false;
    ctx_ = ctx.get();
    CrossKV* kv = nullptr;
    if (cache) {
        persistent_ = std::make_unique<Persistent>(m_, p_.n_blocks);
        if (!g_no_fa && Lc_ >= 256 && p_.n_blocks > 0) {
            kv = &persistent_->kv;
            kv->graph = ggml_new_graph_custom(ctx_, prep_nodes, false);
        }
    }
    gh0_  = ggml_new_tensor_2d(ctx_, GGML_TYPE_F32, p_.in_ch, N_);   ggml_set_input(gh0_);
    gtf_  = ggml_new_tensor_1d(ctx_, GGML_TYPE_F32, 256);            ggml_set_input(gtf_);
    gcond_= ggml_new_tensor_2d(ctx_, GGML_TYPE_F32, p_.d_cond, Lc_); ggml_set_input(gcond_);
    if (p_.proj_mode) {
        if (p_.proj_ch <= 0) throw std::runtime_error("DitRunner: proj mode needs proj_ch");
        gproj_ = ggml_new_tensor_2d(ctx_, GGML_TYPE_F32, p_.proj_ch, N_); ggml_set_input(gproj_);
    }
    auto* rope_ctx = cache ? persistent_->live.ctx.get() : ctx_;
    gcos_ = ggml_new_tensor_4d(rope_ctx, GGML_TYPE_F32, 1, half, 1, N_); ggml_set_input(gcos_);
    gsin_ = ggml_new_tensor_4d(rope_ctx, GGML_TYPE_F32, 1, half, 1, N_); ggml_set_input(gsin_);
    dbg_nan_ = std::getenv("TRELLIS_DBG_NAN") != nullptr;
    {
        ScopedTimer _t("dit.build_graph");
        gout_ = build_dit_dense(ctx_, m_, p_, gh0_, gtf_, gcond_, gproj_, gcos_, gsin_, dbg_nan_ ? &inter_ : nullptr, kv);
        g_ = ggml_new_graph_custom(ctx_, kDitGraphNodes, false);
        ggml_build_forward_expand(g_, gout_);
        ggml_set_output(gout_);
        if (dbg_nan_) for (auto& [nm, t] : inter_) { ggml_build_forward_expand(g_, t); ggml_set_output(t); }
    }
    log_graph("dit.graph", g_);
    ggml_cgraph* allocation = g_;
    if (p_.allow_const_neg) {
        // Plan both graphs in sequence so they share a single scratch buffer.
        // Execute only one at a time. Neither graph depends on the other's output.
        neg_token_ = ggml_new_tensor_1d(ctx_, GGML_TYPE_F32, p_.d_cond);
        ggml_set_input(neg_token_);
        neg_out_ = build_dit_dense(ctx_, m_, p_, gh0_, gtf_, neg_token_, nullptr, gcos_, gsin_);
        ggml_set_output(neg_out_);
        neg_graph_ = ggml_new_graph_custom(ctx_, kDitGraphNodes, false);
        ggml_build_forward_expand(neg_graph_, neg_out_);
        log_graph("dit.const_neg", neg_graph_);
        allocation = ggml_new_graph_custom(ctx_, 2 * kDitGraphNodes, false);
        ggml_build_forward_expand(allocation, gout_);
        ggml_build_forward_expand(allocation, neg_out_);
    }
    {
        ScopedTimer _t("dit.alloc_graph");
        if (cache && !persistent_->live.allocate(m_.backend)) return false;
        if (kv && !persistent_->prep.alloc(kv->graph)) return false;
        exec_ = std::make_unique<GraphExec>(m_);
        if (!exec_->alloc(allocation)) return false;
    }
    if (getenv("TRELLIS_DBG_ALLOC"))
        fprintf(stderr, "      [dit-alloc] N=%d nodes=%d buffer = %.2f GB\n",
                N_, ggml_graph_n_nodes(g_), exec_->buffer_size() / 1e9);
    ctx.release();
    return true;
}

DitRunner::~DitRunner() {
    exec_.reset();
    persistent_.reset();
    if (ctx_) ggml_free(ctx_);
}

std::vector<float> DitRunner::forward(const std::vector<float>& xt, float t_scaled, const FlowCond& c) {
    std::vector<float> tf; timestep_embedding(t_scaled, tf);
    ggml_backend_tensor_set(gh0_,  xt.data(), 0, xt.size() * 4);
    ggml_backend_tensor_set(gtf_,  tf.data(), 0, tf.size() * 4);
    // Compare every adjacent token exactly, including the last. Bypass KV
    // selection entirely for this branch so the positive cache stays live.
    const bool constant = neg_graph_ && c.negative && !c.proj &&
        std::memcmp(c.cond, c.cond + p_.d_cond, (size_t)(Lc_ - 1) * p_.d_cond * sizeof(float)) == 0;
    if (constant) ggml_backend_tensor_set(neg_token_, c.cond, 0, ggml_nbytes(neg_token_));
    else if (persistent_ && persistent_->kv.graph) persistent_->select(m_.backend, gcond_, c.cond);
    else ggml_backend_tensor_set(gcond_, c.cond, 0, ggml_nbytes(gcond_));
    if (gproj_) {
        const size_t nb = (size_t)p_.proj_ch * N_ * 4;
        // Re-written every forward: gallocr may hand the same buffer to both CFG branches.
        if (c.proj) ggml_backend_tensor_set(gproj_, c.proj, 0, nb);
        else        ggml_backend_tensor_memset(gproj_, 0, 0, nb);
    }
    if (!persistent_) {
        ggml_backend_tensor_set(gcos_, rcos_.data(), 0, rcos_.size() * sizeof(float));
        ggml_backend_tensor_set(gsin_, rsin_.data(), 0, rsin_.size() * sizeof(float));
    }
    auto* output = constant ? neg_out_ : gout_;
    if (exec_->compute(constant ? neg_graph_ : g_, constant ? "dit.const_neg" : "dit.forward") != GGML_STATUS_SUCCESS)
        throw std::runtime_error("DitRunner: compute failed");
    std::vector<float> outv;
    { ScopedTimer _t("dit.readback"); outv = tensor_to_f32(output); }
    size_t out_bad = 0; for (float x : outv) if (!std::isfinite(x)) out_bad++;
    // Dump the per-layer breakdown for the FIRST forward whose OUTPUT goes NaN (the failing low-t
    // step), not just the very first forward (which is clean) — that's where to look for the cause.
    if (verbose()) {
        double mn = 0, mx = 0, sum = 0, sq = 0;
        size_t bad = 0;
        for (size_t i = 0; i < outv.size(); ++i) {
            const float x = outv[i];
            if (!std::isfinite(x)) { bad++; continue; }
            if (i == 0 || x < mn) mn = x;
            if (i == 0 || x > mx) mx = x;
            sum += x; sq += (double) x * x;
        }
        const double n    = (double) (outv.size() - bad);
        const double mean = n > 0 ? sum / n : 0.0;
        const double std  = n > 0 ? std::sqrt(std::max(0.0, sq / n - mean * mean)) : 0.0;
        fprintf(stderr, "      [dit-fwd %2d] t=%.3f mean=%.4f std=%.4f min=%.3f max=%.3f nan/inf=%zu"
                        "  out=%p buf=%s\n",
                n_fwd_++, t_scaled, mean, std, mn, mx, bad,
                (void*) output->data,
                output->buffer ? ggml_backend_buffer_name(output->buffer) : "(none)");
    }

    if (dbg_nan_ && !dbg_done_ && out_bad > 0) {
        dbg_done_ = true;
        fprintf(stderr, "      [dit-nan] *** first NaN forward: t_scaled=%.2f  out_nan=%zu/%zu ***\n",
                t_scaled, out_bad, outv.size());
        const char* order[] = { "after_input_layer", "after_block0", "after_block1",
                                "blk0_msa", "blk0_cross", "blk0_mlp",
                                "after_block29", "prefinal", "output" };
        for (const char* nm : order) {
            auto it = inter_.find(nm); if (it == inter_.end()) continue;
            std::vector<float> v = tensor_to_f32(it->second);
            size_t bad = 0; double amax = 0; for (float x : v) {
                if (std::isnan(x) || std::isinf(x)) bad++;
                else if (std::fabs(x) > amax) amax = std::fabs(x); }
            fprintf(stderr, "      [dit-nan] %-18s nan/inf=%zu/%zu  max|finite|=%.2f\n",
                    nm, bad, v.size(), amax);
        }
    }
    // A forward with NO finite output is a broken backend, not a stray NaN: the sampler's
    // safety net would zero every velocity and hand the decoder the initial noise, which then
    // fails stages later with nothing pointing back here (issue #50). Stop at the source.
    if (!outv.empty() && out_bad == outv.size() && !std::getenv("TRELLIS_NOFIX")) {
        const char* be = m_.backend ? ggml_backend_name(m_.backend) : "?";
        throw std::runtime_error(std::string("flow: every output of this forward is NaN/Inf on ") + be +
            " -- the model is miscomputing on this device. Run with --verbose and TRELLIS_DBG_NAN=1"
            " to see the first bad layer, and try --backend CPU to confirm.");
    }
    return outv;
}

// 3D interleaved-pair RoPE cos/sin tables: data[token*half + pair].
static void fill_rope(const DiTParams& p, int N, const std::function<void(int,int&,int&,int&)>& coord,
                      std::vector<float>& rcos, std::vector<float>& rsin) {
    const int half = p.head_dim / 2, fd = half / 3;     // 64, 21
    std::vector<float> freqs(fd);
    for (int j = 0; j < fd; ++j) freqs[j] = 1.0f / std::pow(10000.f, (float)j / fd);
    rcos.assign((size_t)N * half, 0.f); rsin.assign((size_t)N * half, 0.f);
    for (int tok = 0; tok < N; ++tok) {
        int cx, cy, cz; coord(tok, cx, cy, cz);
        for (int pp = 0; pp < half; ++pp) {
            float ang = 0;
            if (pp < fd) ang = cx * freqs[pp];
            else if (pp < 2*fd) ang = cy * freqs[pp - fd];
            else if (pp < 3*fd) ang = cz * freqs[pp - 2*fd];
            rcos[(size_t)tok * half + pp] = std::cos(ang);
            rsin[(size_t)tok * half + pp] = std::sin(ang);
        }
    }
}

DitRunner* make_dense_runner(const Model& m, const DiTParams& p, int R, int n_cond) {
    std::vector<float> rcos, rsin;
    fill_rope(p, R*R*R, [R](int tok, int& cx, int& cy, int& cz) {
        cx = tok / (R*R); cy = (tok / R) % R; cz = tok % R; }, rcos, rsin);
    return new DitRunner(m, p, R*R*R, n_cond, rcos, rsin);
}

DitRunner* make_sparse_runner(const Model& m, const DiTParams& p,
                              const std::vector<std::array<int,3>>& coords, int n_cond) {
    std::vector<float> rcos, rsin;
    fill_rope(p, (int)coords.size(), [&coords](int tok, int& cx, int& cy, int& cz) {
        cx = coords[tok][0]; cy = coords[tok][1]; cz = coords[tok][2]; }, rcos, rsin);
    return new DitRunner(m, p, (int)coords.size(), n_cond, rcos, rsin);
}

// One guided velocity: guidance interval already folded into `gs`, then CFG and CFG-rescale,
// exactly as the reference ClassifierFreeGuidanceSamplerMixin. `neg_cached` (when non-null) is
// the negative branch's velocity at this (x_t, t), reused instead of running a forward;
// `neg_out` (when non-null) receives the negative velocity this call computed or reused.
// The arithmetic order is the historical sample_flow's -- the N=1 guarantee depends on it.
static void guided_velocity(const FlowFwd& fwd, const std::vector<float>& sample, float t, float gs,
                            const FlowCond& cond, const FlowCond& neg_cond, const SamplerParams& sp,
                            const std::vector<float>* neg_cached, std::vector<float>& pred,
                            std::vector<float>* neg_out, int& n_fwd) {
    static const bool no_fix = std::getenv("TRELLIS_NOFIX") != nullptr;
    const float sm = sp.sigma_min;
    const size_t Nst = sample.size();
    const float tscaled = 1000.0f * t;
    if (gs == 1.0f) {
        pred = fwd(sample, tscaled, cond);
        ++n_fwd;
        return;
    }
    if (gs == 0.0f) {
        if (neg_cached) pred = *neg_cached;
        else { pred = fwd(sample, tscaled, neg_cond); ++n_fwd; }
        if (neg_out && neg_out != neg_cached) *neg_out = pred;
        return;
    }
    std::vector<float> pos = fwd(sample, tscaled, cond);
    ++n_fwd;
    std::vector<float> neg_local;
    const std::vector<float>* negp = neg_cached;
    if (!negp) { neg_local = fwd(sample, tscaled, neg_cond); ++n_fwd; negp = &neg_local; }
    const std::vector<float>& neg = *negp;
    pred.resize(Nst);
    for (size_t k = 0; k < Nst; ++k) pred[k] = gs * pos[k] + (1 - gs) * neg[k];
    if (sp.guidance_rescale > 0.0f) {
        const float a = 1 - sm, b = sm + (1 - sm) * t;
        double mp = 0, mc = 0;
        std::vector<float> x0p(Nst), x0c(Nst);
        for (size_t k = 0; k < Nst; ++k) { x0p[k] = a*sample[k] - b*pos[k]; x0c[k] = a*sample[k] - b*pred[k]; mp += x0p[k]; mc += x0c[k]; }
        mp /= Nst; mc /= Nst;
        double vp = 0, vc = 0;
        for (size_t k = 0; k < Nst; ++k) { vp += (x0p[k]-mp)*(x0p[k]-mp); vc += (x0c[k]-mc)*(x0c[k]-mc); }
        float ratio = vc > 0 ? (float)(std::sqrt(vp/(Nst-1)) / std::sqrt(vc/(Nst-1))) : 1.0f;
        // OOD inputs (e.g. a thin figure at HR) can make vc tiny -> ratio explodes -> the
        // rescaled velocity blows the latent past representable range over the 12 steps ->
        // all-NaN SLAT. Clamp ratio to a sane band: it sits at ~1.0 for in-distribution
        // props (a no-op there), and only bites on the pathological tail. (TRELLIS_NOFIX=1
        // restores the raw behaviour for A/B.)
        if (!no_fix) { if (!std::isfinite(ratio)) ratio = 1.0f; ratio = fminf(fmaxf(ratio, 0.2f), 5.0f); }
        float gr = sp.guidance_rescale;
        for (size_t k = 0; k < Nst; ++k) { float x0r = x0c[k]*ratio; float x0 = gr*x0r + (1-gr)*x0c[k]; pred[k] = (a*sample[k] - x0) / b; }
    }
    if (neg_out && neg_out != neg_cached) {
        if (negp == &neg_local) *neg_out = std::move(neg_local);
        else *neg_out = neg;
    }
}

static std::vector<bool> parse_skip_schedule(const SamplerParams& sp) {
    std::vector<bool> skip(sp.steps, false);
    if (sp.skip_schedule == "every2") {
        for (int i = 3; i < sp.steps - 1; i += 2) skip[i] = true;
    } else {
        std::istringstream input(sp.skip_schedule);
        std::string item;
        while (std::getline(input, item, ',')) {
            int i = -1;
            const auto result = std::from_chars(item.data(), item.data() + item.size(), i);
            if (result.ec != std::errc{} || result.ptr != item.data() + item.size() || i < 2 || i >= sp.steps - 1)
                fprintf(stderr, "[flow] ignoring invalid or protected skip step '%s'\n", item.c_str());
            else skip[i] = true;
        }
    }
    return skip;
}

// The Euler loop shared by the single- and multi-view samplers: timestep schedule, guidance
// interval, safety net, progress, trace. `velocity` fills `pred` for one step.
using StepVelocity = std::function<void(int i, const std::vector<float>& sample, float t, float gs,
                                        std::vector<float>& pred, int& n_fwd)>;
static std::vector<float> euler_loop(std::vector<float> sample, const SamplerParams& sp,
                                     std::vector<std::vector<float>>* trace, int n_views,
                                     const StepVelocity& velocity) {
    const size_t Nst = sample.size();
    std::vector<float> ts(sp.steps + 1);
    for (int i = 0; i <= sp.steps; ++i) {
        if (sp.legacy_schedule) {
            float t = 1.0f - (float)i / sp.steps;
            ts[i] = sp.rescale_t * t / (1.0f + (sp.rescale_t - 1.0f) * t);
        } else {
            // Match np.linspace + time shift before rounding to the model's float.
            // At i=8/12, r=3, early rounding puts t one ULP below inclusive gi0.
            const double t = 1.0 - i * (1.0 / sp.steps);
            const double r = sp.rescale_t;
            ts[i] = static_cast<float>(r * t / (1.0 + (r - 1.0) * t));
        }
    }
    const auto skip = parse_skip_schedule(sp);
    const int skipped = (int)std::count(skip.begin(), skip.end(), true);
    std::vector<float> pred(Nst), v1, v2;
    float t1 = 0, t2 = 0;
    auto guidance = [&](int i) {
        return sp.gi0 <= ts[i] && ts[i] <= sp.gi1 ? sp.guidance_strength : 1.0f;
    };
    static const bool dbg_step = std::getenv("TRELLIS_DBG_STEP") != nullptr;
    static const bool no_fix   = std::getenv("TRELLIS_NOFIX") != nullptr;  // robustness guards ON by default
    const auto tflow0 = std::chrono::steady_clock::now();
    int n_fwd = 0;
    auto fstats = [](const std::vector<float>& v, size_t& bad, double& mx) {
        bad = 0; mx = 0; for (float x : v) { if (!std::isfinite(x)) bad++; else if (std::fabs(x) > mx) mx = std::fabs(x); }
    };
    // Progress. The 1024 cascade's HR pass is ~16 min of silence otherwise, which reads as
    // a hang. On a TTY redraw one line; when redirected to a log, emit a line per step (12
    // steps, so it stays readable). ETA from the mean step so far -- steps are near-uniform
    // except where the guidance interval drops a forward, so it settles after step 2.
    const bool tty = stdout_is_tty();
    auto progress = [&](int done) {
        const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - tflow0).count();
        char bar[21];
        const int fill = sp.steps ? done * 20 / sp.steps : 20;
        for (int k = 0; k < 20; ++k) bar[k] = k < fill ? '#' : '.';
        bar[20] = 0;
        char eta[32];
        if (done) snprintf(eta, sizeof eta, "~%.0fs left", el / done * (sp.steps - done));
        else      snprintf(eta, sizeof eta, "starting");     // no rate yet -- don't invent an ETA
        printf("%s      [flow] [%s] %2d/%d  %5.1fs  %-12s%s",
               tty ? "\r" : "", bar, done, sp.steps, el, eta, tty ? "" : "\n");
        fflush(stdout);
    };
    progress(0);
    for (int i = 0; i < sp.steps; ++i) {
        const float t = ts[i], tprev = ts[i + 1];
        const float gs = guidance(i);
        if (skip[i]) {
            pred = v1;
            if (sp.extrap_mode == ExtrapMode::Linear && !v2.empty() && std::fabs(t1 - t2) >= 1e-6f) {
                const float ratio = std::clamp((t - t1) / (t1 - t2), 0.0f, 1.5f);
                for (size_t k = 0; k < Nst; ++k) pred[k] += (v1[k] - v2[k]) * ratio;
            }
        } else {
            velocity(i, sample, t, gs, pred, n_fwd);
        }
        // Safety net: never integrate a non-finite velocity (one poisoned tap would spread to the
        // whole latent on the next attention). A no-op when everything is finite.
        if (!no_fix) for (size_t k = 0; k < Nst; ++k) if (!std::isfinite(pred[k])) pred[k] = 0.0f;
        for (size_t k = 0; k < Nst; ++k) sample[k] -= (t - tprev) * pred[k];
        progress(i + 1);
        if (dbg_step) { size_t pb, sb; double pm, sm2; fstats(pred, pb, pm); fstats(sample, sb, sm2);
            if (tty) printf("\n");
            fprintf(stderr, "      [flow-step %2d] t=%.3f gs=%.1f  pred[nan=%zu max=%.3g]  sample[nan=%zu max=%.3g]\n", i, t, gs, pb, pm, sb, sm2); }
        if (trace) trace->push_back(sample);
        if (skipped && !skip[i]) {
            t2 = t1; t1 = t;
            v2.swap(v1); v1.swap(pred);
        }
    }
    if (tty) printf("\n");
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - tflow0).count();
    printf("      [flow] %d steps", sp.steps);
    if (skipped) printf(" (%d computed, %d skipped)", sp.steps - skipped, skipped);
    printf(", %d forwards", n_fwd);
    if (n_views > 1) printf(", %d views", n_views);
    printf(", %.1fs\n", secs);
    fflush(stdout);
    return sample;
}

std::vector<float> sample_flow(const FlowFwd& fwd, std::vector<float> sample,
                               const FlowCond& cond, const FlowCond& neg_cond, const SamplerParams& sp,
                               std::vector<std::vector<float>>* trace) {
    FlowCond neg = neg_cond;
    neg.negative = true;
    return euler_loop(std::move(sample), sp, trace, 1,
        [&](int, const std::vector<float>& x, float t, float gs, std::vector<float>& pred, int& n_fwd) {
            guided_velocity(fwd, x, t, gs, cond, neg, sp, nullptr, pred, nullptr, n_fwd);
        });
}

std::vector<float> sample_flow_mv(const FlowFwd& fwd, std::vector<float> sample,
                                  const MultiViewCond& mv, const SamplerParams& sp,
                                  std::vector<std::vector<float>>* trace) {
    const int V = (int)mv.cond.size();
    if (V <= 0) throw std::runtime_error("sample_flow_mv: no views");
    // N=1 is the single-view sampler, bit for bit: same calls, same arithmetic, same log line.
    if (V == 1) return sample_flow(fwd, std::move(sample), mv.cond[0], mv.neg, sp, trace);
    if (!mv.weights || mv.n_tok <= 0 || sample.size() % (size_t)mv.n_tok != 0)
        throw std::runtime_error("sample_flow_mv: weights / token count do not match the sample");
    static const bool no_fix = std::getenv("TRELLIS_NOFIX") != nullptr;
    const size_t Nst = sample.size();
    const size_t N = (size_t)mv.n_tok;
    const size_t C = Nst / N;
    const bool alternate = sp.steps > 4 && sp.mv_stride >= 2;
    const bool reuse = alternate && !sp.mv_renorm;
    std::vector<std::vector<float>> last(reuse ? V : 0);
    std::vector<float> scratch, neg, mass;
    return euler_loop(std::move(sample), sp, trace, V,
        [&](int i, const std::vector<float>& x, float t, float gs, std::vector<float>& acc, int& n_fwd) {
            // One shared negative, including for gs=0 where no positive is evaluated.
            const bool need_neg = gs != 1.0f;
            if (need_neg) {
                neg = fwd(x, 1000.0f * t, mv.neg);
                ++n_fwd;
            }
            const bool middle = alternate && i >= 2 && i < sp.steps - 2;
            // A stride larger than V can select no views. In renorm mode use
            // all views on those steps, as an empty blend has no normalizer.
            const bool partial = middle && gs != 0.0f && (reuse || i % sp.mv_stride < V);
            const bool renorm = partial && sp.mv_renorm;
            int active = 0;
            if (renorm) {
                mass.assign(N, 0.0f);
                for (int v = 0; v < V; ++v) {
                    if (v % sp.mv_stride != i % sp.mv_stride) continue;
                    ++active;
                    for (size_t n = 0; n < N; ++n) mass[n] += mv.weights[(size_t)v * N + n];
                }
            }
            acc.assign(Nst, 0.0f);
            for (int v = 0; v < V; ++v) {
                auto& view_pred = reuse ? last[v] : scratch;
                if (!partial || i % sp.mv_stride == v % sp.mv_stride) {
                    guided_velocity(fwd, x, t, gs, mv.cond[(size_t)v], mv.neg, sp,
                                    need_neg ? &neg : nullptr, view_pred, nullptr, n_fwd);
                    if (!no_fix) for (float& p : view_pred) if (!std::isfinite(p)) p = 0.0f;
                } else if (renorm) continue;
                const float* w = mv.weights + (size_t)v * N;
                for (size_t n = 0; n < N; ++n) {
                    const float wn = !renorm ? w[n] : (mass[n] > 0 ? w[n] / mass[n] : 1.0f / active);
                    float* a = acc.data() + n * C;
                    const float* p = view_pred.data() + n * C;
                    for (size_t c = 0; c < C; ++c) a[c] += p[c] * wn;
                }
            }
        });
}

} // namespace trellis
