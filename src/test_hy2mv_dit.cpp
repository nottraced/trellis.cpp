// Lightweight CPU sanity test for HY2MV Turbo DiT on real GGUF weights.
// Uses a small latent/context token count (and optionally fewer blocks) so it fits
// comfortably within 5.8 GB RAM on CPU.
//
// Usage:
//   trellis-test-hy2mv-dit <hy2mv_dit_turbo.gguf> [gpu=-1] [n_lat=8] [n_ctx=16] [n_double=1] [n_single=1]
// Options:
//   --check-fa         Also compare FlashAttention vs TRELLIS_NOFA=1 exact SDPA
//                      (requires n_lat + n_ctx > 1024; uses L=1025 if smaller).
//   --dump <prefix>    Write <prefix>_{lat,ctx,out}.bin (raw float32) for NumPy cross-check.
#include "hy2mv_dit.h"
#include "trellis_model.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

bool all_finite(const std::vector<float>& v) {
    for (float x : v) {
        if (!std::isfinite(x)) return false;
    }
    return true;
}

double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        m = std::max(m, std::fabs((double)a[i] - (double)b[i]));
    }
    return m;
}

double mean_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        s += std::fabs((double)a[i] - (double)b[i]);
    }
    return a.empty() ? 0.0 : s / (double)a.size();
}

double max_abs(const std::vector<float>& v) {
    double m = 0.0;
    for (float x : v) m = std::max(m, std::fabs((double)x));
    return m;
}

double rms(const std::vector<float>& v) {
    double s = 0.0;
    for (float x : v) s += (double)x * (double)x;
    return v.empty() ? 0.0 : std::sqrt(s / (double)v.size());
}

void write_f32(const std::string& path, const std::vector<float>& v) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) {
        std::fprintf(stderr, "FAIL: cannot open %s for write\n", path.c_str());
        std::exit(1);
    }
    const size_t nw = std::fwrite(v.data(), sizeof(float), v.size(), f);
    std::fclose(f);
    if (nw != v.size()) {
        std::fprintf(stderr, "FAIL: short write to %s\n", path.c_str());
        std::exit(1);
    }
}

void set_env_flag(const char* name, const char* val) {
#ifdef _WIN32
    _putenv_s(name, val ? val : "");
#else
    if (val) setenv(name, val, 1);
    else unsetenv(name);
#endif
}

} // namespace

int main(int argc, char** argv) {
    std::vector<const char*> pos;
    bool check_fa = false;
    std::string dump_prefix;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--check-fa") == 0) {
            check_fa = true;
        } else if (std::strcmp(argv[i], "--dump") == 0 && i + 1 < argc) {
            dump_prefix = argv[++i];
        } else {
            pos.push_back(argv[i]);
        }
    }

    if (pos.empty()) {
        std::fprintf(stderr,
                     "usage: %s <hy2mv_dit_turbo.gguf> [gpu=-1] [n_lat=8] [n_ctx=16] [n_double=1] [n_single=1] "
                     "[--check-fa] [--dump <prefix>]\n",
                     argv[0]);
        return 1;
    }

    const char* model_path = pos[0];
    const int gpu      = pos.size() > 1 ? std::atoi(pos[1]) : -1;
    const int n_lat    = pos.size() > 2 ? std::atoi(pos[2]) : 8;
    const int n_ctx    = pos.size() > 3 ? std::atoi(pos[3]) : 16;
    const int n_double = pos.size() > 4 ? std::atoi(pos[4]) : 1;
    const int n_single = pos.size() > 5 ? std::atoi(pos[5]) : 1;

    // 1. Check consistency scheduler sigmas.
    const std::vector<float> sig5 = trellis::hy2mv_consistency_sigmas(5, 1000, 100);
    const float exp5[6] = { 0.0f, 199.0f / 999.0f, 399.0f / 999.0f, 599.0f / 999.0f, 799.0f / 999.0f, 1.0f };
    if (sig5.size() != 6) {
        std::fprintf(stderr, "FAIL: sigmas(5) size=%zu expected 6\n", sig5.size());
        return 1;
    }
    for (int i = 0; i < 6; ++i) {
        if (std::fabs(sig5[i] - exp5[i]) > 1e-6f) {
            std::fprintf(stderr, "FAIL: sigmas(5)[%d]=%.7f expected %.7f\n", i, sig5[i], exp5[i]);
            return 1;
        }
    }
    const std::vector<float> sig1 = trellis::hy2mv_consistency_sigmas(1, 1000, 100);
    if (sig1.size() != 2 || sig1[0] != 0.0f || sig1[1] != 1.0f) {
        std::fprintf(stderr, "FAIL: sigmas(1) unexpected\n");
        return 1;
    }
    std::printf("scheduler sigmas(5,1): OK\n");

    // 2. Check sinusoidal embedding ([cos, sin], t=0 -> 1s then 0s).
    const std::vector<float> emb0 = trellis::hy2mv_timestep_embedding(0.0f, 256, 1000.0f, 1000.0f);
    if (emb0.size() != 256 || !all_finite(emb0)) {
        std::fprintf(stderr, "FAIL: timestep_embedding(0) invalid\n");
        return 1;
    }
    for (int i = 0; i < 128; ++i) {
        if (std::fabs(emb0[i] - 1.0f) > 1e-6f || std::fabs(emb0[128 + i]) > 1e-6f) {
            std::fprintf(stderr, "FAIL: timestep_embedding(0)[%d] mismatch\n", i);
            return 1;
        }
    }
    std::printf("timestep_embedding(0): OK\n");

    // 3. Load real weights and inspect parsed config.
    trellis::Model m = trellis::Model::load(model_path, gpu);
    trellis::HY2MVConfig cfg = trellis::hy2mv_parse_config(m);
    std::printf("config: in=%d out=%d ctx=%d D=%d mlp=%d heads=%d depth=%d single=%d "
                "num_latents=%d guidance_embed=%d n_train=%d pcm=%d\n",
                cfg.in_channels, cfg.out_channels, cfg.context_in_dim, cfg.hidden_size,
                cfg.mlp_hidden_dim, cfg.num_heads, cfg.depth, cfg.depth_single_blocks,
                cfg.num_latents, cfg.guidance_embed ? 1 : 0,
                cfg.num_train_timesteps, cfg.pcm_timesteps);

    if (cfg.in_channels != 64 || cfg.context_in_dim != 1536 || cfg.hidden_size != 1024 ||
        cfg.mlp_hidden_dim != 4096 || cfg.num_heads != 16 || cfg.depth != 16 ||
        cfg.depth_single_blocks != 32 || cfg.num_latents != 3072 || !cfg.guidance_embed ||
        cfg.num_train_timesteps != 1000 || cfg.pcm_timesteps != 100) {
        std::fprintf(stderr, "FAIL: parsed config mismatch against HY2MV Turbo spec\n");
        m.free();
        return 1;
    }

    cfg.max_double_blocks = n_double;
    cfg.max_single_blocks = n_single;

    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> lat((size_t)n_lat * cfg.in_channels);
    std::vector<float> ctx((size_t)n_ctx * cfg.context_in_dim);
    for (float& x : lat) x = dist(rng);
    for (float& x : ctx) x = dist(rng);

    std::printf("running forward: gpu=%d n_lat=%d n_ctx=%d n_double=%d n_single=%d\n",
                gpu, n_lat, n_ctx, n_double, n_single);

    const std::vector<float> v_a = trellis::hy2mv_forward(m, lat, n_lat, ctx, n_ctx, 0.25f, 5.5f, &cfg);
    if (v_a.size() != (size_t)n_lat * cfg.out_channels) {
        std::fprintf(stderr, "FAIL: output size=%zu expected %zu\n",
                     v_a.size(), (size_t)n_lat * cfg.out_channels);
        m.free();
        return 1;
    }
    if (!all_finite(v_a)) {
        std::fprintf(stderr, "FAIL: non-finite values in output\n");
        m.free();
        return 1;
    }
    const double r_a = rms(v_a);
    std::printf("forward(t=0.25, g=5.5): rms=%.6f max=%.6f finite=yes\n", r_a, max_abs(v_a));
    if (r_a <= 0.0) {
        std::fprintf(stderr, "FAIL: zero output\n");
        m.free();
        return 1;
    }

    if (!dump_prefix.empty()) {
        write_f32(dump_prefix + "_lat.bin", lat);
        write_f32(dump_prefix + "_ctx.bin", ctx);
        write_f32(dump_prefix + "_out.bin", v_a);
        std::printf("dumped %s_{lat,ctx,out}.bin\n", dump_prefix.c_str());
    }

    // Determinism check.
    const std::vector<float> v_rep = trellis::hy2mv_forward(m, lat, n_lat, ctx, n_ctx, 0.25f, 5.5f, &cfg);
    const double d_det = max_abs_diff(v_a, v_rep);
    std::printf("determinism max|d|=%.3e\n", d_det);
    if (d_det > 1e-5) {
        std::fprintf(stderr, "FAIL: non-deterministic forward output\n");
        m.free();
        return 1;
    }

    // Guidance sensitivity check.
    const std::vector<float> v_g = trellis::hy2mv_forward(m, lat, n_lat, ctx, n_ctx, 0.25f, 1.0f, &cfg);
    const double d_g = max_abs_diff(v_a, v_g);
    std::printf("guidance diff (5.5 vs 1.0): max|d|=%.6e finite=%s\n", d_g, all_finite(v_g) ? "yes" : "no");
    if (!all_finite(v_g) || d_g <= 1e-6) {
        std::fprintf(stderr, "FAIL: guidance embedding had no effect or produced non-finite output\n");
        m.free();
        return 1;
    }

    // Timestep sensitivity check.
    const std::vector<float> v_t = trellis::hy2mv_forward(m, lat, n_lat, ctx, n_ctx, 0.75f, 5.5f, &cfg);
    const double d_t = max_abs_diff(v_a, v_t);
    std::printf("timestep diff (0.25 vs 0.75): max|d|=%.6e finite=%s\n", d_t, all_finite(v_t) ? "yes" : "no");
    if (!all_finite(v_t) || d_t <= 1e-6) {
        std::fprintf(stderr, "FAIL: timestep embedding had no effect or produced non-finite output\n");
        m.free();
        return 1;
    }

    // Verify Euler update stays finite.
    const float dt = sig5[1] - sig5[0];
    std::vector<float> lat_next(lat.size());
    for (size_t i = 0; i < lat.size(); ++i) lat_next[i] = lat[i] + dt * v_a[i];
    if (!all_finite(lat_next)) {
        std::fprintf(stderr, "FAIL: non-finite Euler update\n");
        m.free();
        return 1;
    }
    std::printf("euler step rms=%.6f OK\n", rms(lat_next));

    // Optional shortened FlashAttention vs exact dense SDPA check (L > 1024 triggers FA + padding mask).
    if (check_fa) {
        const int fa_lat = (n_lat + n_ctx > 1024) ? n_lat : 512;
        const int fa_ctx = (n_lat + n_ctx > 1024) ? n_ctx : 513; // L=1025 exercises non-multiple-of-256 mask
        std::vector<float> f_lat((size_t)fa_lat * cfg.in_channels);
        std::vector<float> f_ctx((size_t)fa_ctx * cfg.context_in_dim);
        for (float& x : f_lat) x = dist(rng);
        for (float& x : f_ctx) x = dist(rng);
        trellis::HY2MVConfig fa_cfg = cfg;
        fa_cfg.max_double_blocks = 1;
        fa_cfg.max_single_blocks = 1;

        std::printf("checking FA vs dense: n_lat=%d n_ctx=%d (L=%d, 1+1 blocks)\n",
                    fa_lat, fa_ctx, fa_lat + fa_ctx);
        set_env_flag("TRELLIS_NOFA", nullptr);
        const std::vector<float> o_fa = trellis::hy2mv_forward(m, f_lat, fa_lat, f_ctx, fa_ctx, 0.25f, 5.5f, &fa_cfg);
        set_env_flag("TRELLIS_NOFA", "1");
        const std::vector<float> o_ref = trellis::hy2mv_forward(m, f_lat, fa_lat, f_ctx, fa_ctx, 0.25f, 5.5f, &fa_cfg);
        set_env_flag("TRELLIS_NOFA", nullptr);

        if (!all_finite(o_fa) || !all_finite(o_ref)) {
            std::fprintf(stderr, "FAIL: non-finite output in FA vs dense check\n");
            m.free();
            return 1;
        }
        const double mx = max_abs_diff(o_fa, o_ref);
        const double mn = mean_abs_diff(o_fa, o_ref);
        const double rel = mx / std::max(1e-12, max_abs(o_ref));
        std::printf("FA vs dense: max|d|=%.6e mean|d|=%.6e rel=%.6e  %s\n",
                    mx, mn, rel, rel < 5e-2 ? "OK" : "FAIL");
        if (rel >= 5e-2) {
            m.free();
            return 1;
        }
    }

    m.free();
    return 0;
}
