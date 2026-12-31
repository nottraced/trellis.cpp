// Lightweight CPU tests for HY2MV DINOv2-giant MV encoder, preprocessing,
// view index ordering, and sinusoidal view embeddings.
//
// Usage:
//   trellis-test-hy2mv-encoder <hy2mv_dinov2_giant_mv.gguf> <views_dir> [gpu=-1] [grid=4] [max_layers=40]
// Options:
//   --preproc-only      Run only preprocessing / view-order / view-embedding tests (no GGUF load).
//   --check-fa          Also compare FlashAttention vs TRELLIS_NOFA=1 at grid=32 (1025 tokens, 1 layer).
//   --dump <prefix>     Write <prefix>_{chw,out}.bin (raw float32) for NumPy cross-check.
#include "hy2mv_encoder.h"
#include "trellis_model.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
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
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs((double)a[i] - (double)b[i]));
    return m;
}

double mean_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) s += std::fabs((double)a[i] - (double)b[i]);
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
    if (!f) { std::fprintf(stderr, "FAIL: cannot open %s\n", path.c_str()); std::exit(1); }
    const size_t nw = std::fwrite(v.data(), sizeof(float), v.size(), f);
    std::fclose(f);
    if (nw != v.size()) { std::fprintf(stderr, "FAIL: short write %s\n", path.c_str()); std::exit(1); }
}

std::vector<float> downsample_chw(const std::vector<float>& src, int S_src, int S_dst) {
    std::vector<float> dst((size_t)3 * S_dst * S_dst, 0.0f);
    const double scale = (double)S_src / (double)S_dst;
    for (int c = 0; c < 3; ++c) {
        for (int y = 0; y < S_dst; ++y) {
            const int sy = std::min(S_src - 1, (int)((y + 0.5) * scale));
            for (int x = 0; x < S_dst; ++x) {
                const int sx = std::min(S_src - 1, (int)((x + 0.5) * scale));
                dst[((size_t)c * S_dst + y) * S_dst + x] =
                    src[((size_t)c * S_src + sy) * S_src + sx];
            }
        }
    }
    return dst;
}

void set_env_flag(const char* name, const char* val) {
#ifdef _WIN32
    _putenv_s(name, val ? val : "");
#else
    if (val) setenv(name, val, 1);
    else unsetenv(name);
#endif
}

template <typename Fn>
bool expect_throw(Fn&& fn, const char* label) {
    try {
        fn();
    } catch (const std::exception&) {
        return true;
    }
    std::fprintf(stderr, "FAIL: expected exception for %s\n", label);
    return false;
}

bool test_view_order_and_embeddings() {
    // TRELLIS order (0=front, 90=right, 180=back, 270=left) must sort into
    // HY2MV canonical order (0=front, 1=left, 2=back, 3=right).
    const std::vector<trellis::ViewSpec> in = {
        { "front.png", 0.0f, 0.0f },
        { "right.png", 90.0f, 0.0f },
        { "back.png", 180.0f, 0.0f },
        { "left.png", 270.0f, 0.0f },
    };
    const auto ord = trellis::hy2mv_order_views(in);
    const char* expect_names[4] = { "front.png", "left.png", "back.png", "right.png" };
    if (ord.size() != 4) return false;
    for (int i = 0; i < 4; ++i) {
        if (ord[i].first != i || ord[i].second.image != expect_names[i]) {
            std::fprintf(stderr, "FAIL: order[%d] = (%d, %s)\n",
                         i, ord[i].first, ord[i].second.image.c_str());
            return false;
        }
    }

    // Negative / wrapped azimuths.
    if (trellis::hy2mv_view_index({ "a.png", -90.0f, 0.0f }) != 1 ||
        trellis::hy2mv_view_index({ "b.png", 360.0f, 0.0f }) != 0) {
        std::fprintf(stderr, "FAIL: negative/wrapped azimuth mapping\n");
        return false;
    }
    // Error cases.
    if (!expect_throw([]{ trellis::hy2mv_order_views({}); }, "empty views")) return false;
    if (!expect_throw([]{ trellis::hy2mv_view_index({ "a.png", 45.0f, 0.0f }); }, "az=45")) return false;
    if (!expect_throw([]{ trellis::hy2mv_view_index({ "a.png", 0.0f, 30.0f }); }, "el=30")) return false;
    if (!expect_throw([]{
            trellis::hy2mv_order_views({ { "a.png", 0.0f, 0.0f }, { "b.png", 360.0f, 0.0f } });
        }, "duplicate front")) return false;

    // View embedding: [sin, cos], so view 0 is [0..0, 1..1].
    const std::vector<float> ve = trellis::hy2mv_view_embeddings(1536, 4);
    if (ve.size() != 4 * 1536 || !all_finite(ve)) return false;
    for (int d = 0; d < 768; ++d) {
        if (std::fabs(ve[d]) > 1e-6f || std::fabs(ve[768 + d] - 1.0f) > 1e-6f) {
            std::fprintf(stderr, "FAIL: view_emb[0][%d] mismatch\n", d);
            return false;
        }
    }
    double diff01 = 0.0;
    for (int d = 0; d < 1536; ++d) diff01 = std::max(diff01, std::fabs((double)ve[d] - ve[1536 + d]));
    if (diff01 < 0.5) {
        std::fprintf(stderr, "FAIL: view embeddings 0 and 1 too close\n");
        return false;
    }
    std::printf("view order + error checks + view_embeddings: OK\n");
    return true;
}

bool test_preprocessing(const std::string& views_dir, std::vector<float>& front_chw, std::vector<float>& right_chw) {
    const char* names[4] = { "front.png", "right.png", "back.png", "left.png" };
    const float white_r = (1.0f - 0.485f) / 0.229f;
    const float white_g = (1.0f - 0.456f) / 0.224f;
    const float white_b = (1.0f - 0.406f) / 0.225f;

    std::vector<float> prev;
    for (int i = 0; i < 4; ++i) {
        const std::string p = views_dir + "/" + names[i];
        std::vector<float> chw = trellis::hy2mv_preprocess_image(p, 512, 518, 0.15f);
        if (chw.size() != (size_t)3 * 518 * 518 || !all_finite(chw)) {
            std::fprintf(stderr, "FAIL: preprocess %s invalid\n", p.c_str());
            return false;
        }
        // Top-left corner sits inside the 15% white border margin.
        const float cr = chw[0];
        const float cg = chw[(size_t)518 * 518];
        const float cb = chw[(size_t)2 * 518 * 518];
        if (std::fabs(cr - white_r) > 1e-2f || std::fabs(cg - white_g) > 1e-2f || std::fabs(cb - white_b) > 1e-2f) {
            std::fprintf(stderr, "FAIL: %s corner=(%.3f,%.3f,%.3f) expected white=(%.3f,%.3f,%.3f)\n",
                         names[i], cr, cg, cb, white_r, white_g, white_b);
            return false;
        }
        if (!prev.empty() && max_abs_diff(prev, chw) < 1e-2) {
            std::fprintf(stderr, "FAIL: %s identical to previous view\n", names[i]);
            return false;
        }
        std::printf("preprocess %s: rms=%.4f corner=white OK\n", names[i], rms(chw));
        if (i == 0) front_chw = chw;
        if (i == 1) right_chw = chw;
        prev = std::move(chw);
    }

    if (!expect_throw([&]{ trellis::hy2mv_preprocess_image(views_dir + "/__nonexistent__.png"); },
                      "missing image")) return false;
    return true;
}

} // namespace

int main(int argc, char** argv) {
    std::vector<const char*> pos;
    bool preproc_only = false;
    bool check_fa = false;
    std::string dump_prefix;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--preproc-only") == 0) preproc_only = true;
        else if (std::strcmp(argv[i], "--check-fa") == 0) check_fa = true;
        else if (std::strcmp(argv[i], "--dump") == 0 && i + 1 < argc) dump_prefix = argv[++i];
        else pos.push_back(argv[i]);
    }

    if (pos.size() < 2) {
        std::fprintf(stderr,
                     "usage: %s <hy2mv_dinov2_giant_mv.gguf> <views_dir> [gpu=-1] [grid=4] [max_layers=40] "
                     "[--preproc-only] [--check-fa] [--dump <prefix>]\n",
                     argv[0]);
        return 1;
    }

    const char* model_path = pos[0];
    const std::string views_dir = pos[1];
    const int gpu        = pos.size() > 2 ? std::atoi(pos[2]) : -1;
    const int grid       = pos.size() > 3 ? std::atoi(pos[3]) : 4;
    const int max_layers = pos.size() > 4 ? std::atoi(pos[4]) : 40;

    if (!test_view_order_and_embeddings()) return 1;

    std::vector<float> front_chw, right_chw;
    if (!test_preprocessing(views_dir, front_chw, right_chw)) return 1;
    if (preproc_only) return 0;

    trellis::Model m = trellis::Model::load(model_path, gpu);
    trellis::HY2MVEncoderConfig cfg = trellis::hy2mv_parse_encoder_config(m);
    std::printf("encoder config: D=%d mlp=%d heads=%d layers=%d patch=%d img=%d proc=%d border=%.2f\n",
                cfg.hidden_size, cfg.mlp_hidden_dim, cfg.num_heads, cfg.num_hidden_layers,
                cfg.patch_size, cfg.image_size, cfg.proc_size, cfg.border_ratio);

    if (cfg.hidden_size != 1536 || cfg.mlp_hidden_dim != 4096 || cfg.num_heads != 24 ||
        cfg.num_hidden_layers != 40 || cfg.patch_size != 14 || cfg.image_size != 518) {
        std::fprintf(stderr, "FAIL: encoder config mismatch against DINOv2-giant MV spec\n");
        m.free();
        return 1;
    }

    cfg.max_layers = max_layers;
    const int S_small = grid * cfg.patch_size;
    const int n_tok = grid * grid + 1;
    const std::vector<float> small_front = downsample_chw(front_chw, 518, S_small);
    const std::vector<float> small_right = downsample_chw(right_chw, 518, S_small);

    std::printf("running encoder: gpu=%d S=%d n_tok=%d layers=%d\n", gpu, S_small, n_tok, max_layers);
    const std::vector<float> f_front = trellis::hy2mv_encode_chw(m, small_front, S_small, &cfg);
    if (f_front.size() != (size_t)n_tok * cfg.hidden_size || !all_finite(f_front)) {
        std::fprintf(stderr, "FAIL: front encode invalid (size=%zu expected %zu)\n",
                     f_front.size(), (size_t)n_tok * cfg.hidden_size);
        m.free();
        return 1;
    }
    const double r_front = rms(f_front);
    std::printf("encode(front): rms=%.6f max=%.6f finite=yes\n", r_front, max_abs(f_front));
    if (r_front <= 0.0) { m.free(); return 1; }

    if (!dump_prefix.empty()) {
        write_f32(dump_prefix + "_chw.bin", small_front);
        write_f32(dump_prefix + "_out.bin", f_front);
        std::printf("dumped %s_{chw,out}.bin\n", dump_prefix.c_str());
    }

    // Determinism check.
    const std::vector<float> f_rep = trellis::hy2mv_encode_chw(m, small_front, S_small, &cfg);
    const double d_det = max_abs_diff(f_front, f_rep);
    std::printf("determinism max|d|=%.3e\n", d_det);
    if (d_det > 1e-5) { m.free(); return 1; }

    // View sensitivity check.
    const std::vector<float> f_right = trellis::hy2mv_encode_chw(m, small_right, S_small, &cfg);
    const double d_v = max_abs_diff(f_front, f_right);
    std::printf("view diff (front vs right): max|d|=%.6e finite=%s\n", d_v, all_finite(f_right) ? "yes" : "no");
    if (!all_finite(f_right) || d_v <= 1e-4) { m.free(); return 1; }

    // Optional FA vs dense check at grid=32 (n_tok=1025 > 1024, non-multiple-of-256 mask, 1 layer).
    if (check_fa) {
        const int fa_grid = 32;
        const int fa_S = fa_grid * cfg.patch_size;
        const std::vector<float> fa_chw = downsample_chw(front_chw, 518, fa_S);
        trellis::HY2MVEncoderConfig fa_cfg = cfg;
        fa_cfg.max_layers = 1;
        std::printf("checking encoder FA vs dense: S=%d (n_tok=%d, 1 layer)\n", fa_S, fa_grid * fa_grid + 1);
        set_env_flag("TRELLIS_NOFA", nullptr);
        const std::vector<float> o_fa = trellis::hy2mv_encode_chw(m, fa_chw, fa_S, &fa_cfg);
        set_env_flag("TRELLIS_NOFA", "1");
        const std::vector<float> o_ref = trellis::hy2mv_encode_chw(m, fa_chw, fa_S, &fa_cfg);
        set_env_flag("TRELLIS_NOFA", nullptr);
        if (!all_finite(o_fa) || !all_finite(o_ref)) { m.free(); return 1; }
        const double mx = max_abs_diff(o_fa, o_ref);
        const double mn = mean_abs_diff(o_fa, o_ref);
        const double rel = mx / std::max(1e-12, max_abs(o_ref));
        std::printf("FA vs dense: max|d|=%.6e mean|d|=%.6e rel=%.6e  %s\n",
                    mx, mn, rel, rel < 5e-2 ? "OK" : "FAIL");
        if (rel >= 5e-2) { m.free(); return 1; }
    }

    m.free();
    return 0;
}
