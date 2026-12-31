// Lightweight CPU tests for HY2MV ShapeVAE (config, FourierEmbedder, analytic
// sphere Marching Cubes orientation/scale/bounds, cached-KV decoder on real weights).
//
// Usage:
//   trellis-test-hy2mv-vae <hy2mv_shape_vae.gguf> [gpu=-1] [n_lat=16] [n_layers=16] [n_queries=8]
// Options:
//   --analytic-only    Run only Fourier + analytic sphere tests (no GGUF load).
//   --chunk <N>        Override query chunk size (default 4).
//   --res <N>          Also run full hy2mv_latents_to_mesh at resolution N (dense).
//   --dump <prefix>    Write <prefix>_{lat,xyz,out}.bin for NumPy cross-check.
#include "hy2mv_vae.h"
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
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs((double)a[i] - (double)b[i]));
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

bool test_fourier_embedder() {
    const float pt[3] = { 0.25f, -0.5f, 0.75f };
    const std::vector<float> emb = trellis::hy2mv_fourier_embed(pt, 1, 8, false);
    if (emb.size() != 51 || !all_finite(emb)) {
        std::fprintf(stderr, "FAIL: fourier embed size/finiteness\n");
        return false;
    }
    if (std::fabs(emb[0] - pt[0]) > 1e-6f || std::fabs(emb[1] - pt[1]) > 1e-6f || std::fabs(emb[2] - pt[2]) > 1e-6f) {
        std::fprintf(stderr, "FAIL: fourier input echo mismatch\n");
        return false;
    }
    // include_pi=false -> first frequency is 1.0 (not pi).
    if (std::fabs(emb[3] - std::sin(pt[0])) > 1e-6f || std::fabs(emb[27] - std::cos(pt[0])) > 1e-6f) {
        std::fprintf(stderr, "FAIL: fourier sin/cos freq=1 mismatch (include_pi must be false)\n");
        return false;
    }
    // 8th frequency is 2^7 = 128.0.
    if (std::fabs(emb[3 + 7] - std::sin(pt[0] * 128.0f)) > 1e-5f ||
        std::fabs(emb[27 + 7] - std::cos(pt[0] * 128.0f)) > 1e-5f) {
        std::fprintf(stderr, "FAIL: fourier sin/cos freq=128 mismatch\n");
        return false;
    }
    std::printf("fourier_embed(include_pi=false, 51d): OK\n");
    return true;
}

bool check_sphere_mesh(const char* label, const trellis::Mesh& m, const float center[3], float R, float voxel) {
    if (m.V() < 100 || m.F() < 100) {
        std::fprintf(stderr, "FAIL: %s sphere mesh too small V=%d F=%d\n", label, m.V(), m.F());
        return false;
    }
    float mn[3] = { 1e9f, 1e9f, 1e9f };
    float mx[3] = { -1e9f, -1e9f, -1e9f };
    double max_rad_err = 0.0;
    for (int i = 0; i < m.V(); ++i) {
        const float x = m.verts[3 * i + 0], y = m.verts[3 * i + 1], z = m.verts[3 * i + 2];
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
            std::fprintf(stderr, "FAIL: %s non-finite vertex\n", label);
            return false;
        }
        mn[0] = std::min(mn[0], x); mx[0] = std::max(mx[0], x);
        mn[1] = std::min(mn[1], y); mx[1] = std::max(mx[1], y);
        mn[2] = std::min(mn[2], z); mx[2] = std::max(mx[2], z);
        const double dx = x - center[0], dy = y - center[1], dz = z - center[2];
        const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
        max_rad_err = std::max(max_rad_err, std::fabs(r - R));
    }

    double signed_vol = 0.0;
    int outward_tris = 0;
    for (int f = 0; f < m.F(); ++f) {
        const int i0 = m.faces[3 * f + 0], i1 = m.faces[3 * f + 1], i2 = m.faces[3 * f + 2];
        const double ax = m.verts[3 * i0 + 0], ay = m.verts[3 * i0 + 1], az = m.verts[3 * i0 + 2];
        const double bx = m.verts[3 * i1 + 0], by = m.verts[3 * i1 + 1], bz = m.verts[3 * i1 + 2];
        const double cx = m.verts[3 * i2 + 0], cy = m.verts[3 * i2 + 1], cz = m.verts[3 * i2 + 2];
        const double e1x = bx - ax, e1y = by - ay, e1z = bz - az;
        const double e2x = cx - ax, e2y = cy - ay, e2z = cz - az;
        const double nx = e1y * e2z - e1z * e2y;
        const double ny = e1z * e2x - e1x * e2z;
        const double nz = e1x * e2y - e1y * e2x;
        const double mx_c = (ax + bx + cx) / 3.0 - center[0];
        const double my_c = (ay + by + cy) / 3.0 - center[1];
        const double mz_c = (az + bz + cz) / 3.0 - center[2];
        if (mx_c * nx + my_c * ny + mz_c * nz > 0.0) ++outward_tris;
        signed_vol += (ax * (by * cz - bz * cy) + ay * (bz * cx - bx * cz) + az * (bx * cy - by * cx)) / 6.0;
    }

    const double expected_vol = (4.0 / 3.0) * 3.14159265358979323846 * R * R * R;
    const double vol_rel = std::fabs(signed_vol - expected_vol) / expected_vol;
    const double outward_frac = (double)outward_tris / (double)m.F();
    std::printf("sphere[%s]: V=%d F=%d bounds=[%.3f,%.3f]x[%.3f,%.3f]x[%.3f,%.3f] "
                "max_rad_err=%.4f (vox=%.4f) vol=%.4f (exp=%.4f, rel=%.3f) outward=%.4f\n",
                label, m.V(), m.F(), mn[0], mx[0], mn[1], mx[1], mn[2], mx[2],
                max_rad_err, voxel, signed_vol, expected_vol, vol_rel, outward_frac);

    if (signed_vol <= 0.0 || outward_frac < 0.99) {
        std::fprintf(stderr, "FAIL: %s sphere winding is NOT outward\n", label);
        return false;
    }
    if (max_rad_err > 1.5 * voxel || vol_rel > 0.05) {
        std::fprintf(stderr, "FAIL: %s sphere accuracy/scale out of tolerance\n", label);
        return false;
    }
    return true;
}

bool test_analytic_sphere() {
    // Asymmetric center tests all 3 coordinate axes (x, y, z) independently!
    const float center[3] = { 0.15f, -0.20f, 0.10f };
    const float R = 0.55f;
    // Occupancy logit: positive inside, negative outside (matches HY2MV ShapeVAE).
    auto sphere_fn = [&](const float* xyz, int n, float* out) {
        for (int i = 0; i < n; ++i) {
            const float dx = xyz[3 * i + 0] - center[0];
            const float dy = xyz[3 * i + 1] - center[1];
            const float dz = xyz[3 * i + 2] - center[2];
            out[i] = (R - std::sqrt(dx * dx + dy * dy + dz * dz)) * 4.0f;
        }
    };

    trellis::HY2MVDecodeOptions dense_opts;
    dense_opts.octree_resolution = 32;
    dense_opts.bounds = 1.01f;
    dense_opts.hierarchical = false;
    dense_opts.num_chunks = 4096;
    const trellis::Mesh md = trellis::hy2mv_extract_mesh_from_field(sphere_fn, dense_opts);
    if (!check_sphere_mesh("dense-32", md, center, R, (2.0f * dense_opts.bounds) / 32.0f)) return false;

    trellis::HY2MVDecodeOptions hier_opts;
    hier_opts.octree_resolution = 64;
    hier_opts.min_resolution = 16;
    hier_opts.bounds = 1.01f;
    hier_opts.hierarchical = true;
    hier_opts.num_chunks = 4096;
    const trellis::Mesh mh = trellis::hy2mv_extract_mesh_from_field(sphere_fn, hier_opts);
    if (!check_sphere_mesh("hier-64", mh, center, R, (2.0f * hier_opts.bounds) / 64.0f)) return false;

    return true;
}

} // namespace

int main(int argc, char** argv) {
    std::vector<const char*> pos;
    bool analytic_only = false;
    int chunk_size = 4;
    int mesh_res = 0;
    std::string dump_prefix;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--analytic-only") == 0) analytic_only = true;
        else if (std::strcmp(argv[i], "--chunk") == 0 && i + 1 < argc) chunk_size = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--res") == 0 && i + 1 < argc) mesh_res = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--dump") == 0 && i + 1 < argc) dump_prefix = argv[++i];
        else pos.push_back(argv[i]);
    }

    if (!test_fourier_embedder()) return 1;
    if (!test_analytic_sphere()) return 1;
    if (analytic_only) return 0;

    if (pos.empty()) {
        std::fprintf(stderr,
                     "usage: %s <hy2mv_shape_vae.gguf> [gpu=-1] [n_lat=16] [n_layers=16] [n_queries=8] "
                     "[--analytic-only] [--dump <prefix>]\n",
                     argv[0]);
        return 1;
    }

    const char* model_path = pos[0];
    const int gpu       = pos.size() > 1 ? std::atoi(pos[1]) : -1;
    const int n_lat     = pos.size() > 2 ? std::atoi(pos[2]) : 16;
    const int n_layers  = pos.size() > 3 ? std::atoi(pos[3]) : 16;
    const int n_queries = pos.size() > 4 ? std::atoi(pos[4]) : 8;

    trellis::Model m = trellis::Model::load(model_path, gpu);
    trellis::HY2MVVAEConfig cfg = trellis::hy2mv_parse_vae_config(m);
    std::printf("vae config: n_lat=%d embed=%d width=%d heads=%d layers=%d mlp_x=%d "
                "freqs=%d include_pi=%d ln_post=%d scale_factor=%.10f\n",
                cfg.num_latents, cfg.embed_dim, cfg.width, cfg.heads, cfg.num_decoder_layers,
                cfg.mlp_expand_ratio, cfg.num_freqs, cfg.include_pi ? 1 : 0,
                cfg.ln_post ? 1 : 0, cfg.scale_factor);

    if (cfg.num_latents != 3072 || cfg.embed_dim != 64 || cfg.width != 1024 ||
        cfg.heads != 16 || cfg.num_decoder_layers != 16 || cfg.num_freqs != 8 ||
        cfg.include_pi || !cfg.ln_post || std::fabs(cfg.scale_factor - 0.999094304f) > 1e-6f) {
        std::fprintf(stderr, "FAIL: parsed VAE config mismatch\n");
        m.free();
        return 1;
    }

    cfg.max_decoder_layers = n_layers;

    std::mt19937 rng(123);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    std::vector<float> lat((size_t)n_lat * cfg.embed_dim);
    std::vector<float> xyz((size_t)n_queries * 3);
    for (float& x : lat) x = dist(rng);
    for (float& x : xyz) x = u(rng);

    std::printf("running VAE decoder: gpu=%d n_lat=%d n_layers=%d n_queries=%d (chunk=%d)\n",
                gpu, n_lat, n_layers, n_queries, chunk_size);
    std::fflush(stdout);
    trellis::HY2MVVAEDecoder dec(m, lat, n_lat, true, &cfg, chunk_size);
    const std::vector<float> out1 = dec.eval_logits(xyz);
    const std::vector<float> out2 = dec.eval_logits(xyz);

    if (out1.size() != (size_t)n_queries || !all_finite(out1)) {
        std::fprintf(stderr, "FAIL: VAE query output invalid\n");
        m.free();
        return 1;
    }
    const double d_det = max_abs_diff(out1, out2);
    std::printf("vae logits: rms=%.6f min=%.6f max=%.6f det_diff=%.3e\n",
                rms(out1),
                *std::min_element(out1.begin(), out1.end()),
                *std::max_element(out1.begin(), out1.end()),
                d_det);
    if (d_det > 1e-6) {
        std::fprintf(stderr, "FAIL: VAE cached-KV decoder non-deterministic\n");
        m.free();
        return 1;
    }

    // Verify scale_factor division happens once: passing pre-scaled latents (matching
    // HY2MVVAEDecoder's multiply by 1.0f / scale_factor) with scale=false must match exactly.
    std::vector<float> lat_scaled = lat;
    const float inv_sf = 1.0f / cfg.scale_factor;
    for (float& x : lat_scaled) x *= inv_sf;
    trellis::HY2MVVAEDecoder dec_prescaled(m, lat_scaled, n_lat, false, &cfg, chunk_size);
    const std::vector<float> out_ps = dec_prescaled.eval_logits(xyz);
    const double d_sf = max_abs_diff(out1, out_ps);
    std::printf("scale_factor single-division diff=%.3e\n", d_sf);
    if (d_sf > 1e-5) {
        std::fprintf(stderr, "FAIL: scale_factor handling mismatch\n");
        m.free();
        return 1;
    }

    if (mesh_res > 0) {
        trellis::HY2MVDecodeOptions opts;
        opts.octree_resolution = mesh_res;
        opts.min_resolution = 63;
        opts.num_chunks = chunk_size;
        opts.bounds = 1.01f;
        opts.mc_level = 0.0f;
        opts.scale_latents = true;
        opts.hierarchical = true;
        std::printf("running hy2mv_latents_to_mesh: n_lat=%d res=%d chunk=%d\n",
                    n_lat, mesh_res, chunk_size);
        std::fflush(stdout);
        const trellis::Mesh mesh = trellis::hy2mv_latents_to_mesh(m, lat, n_lat, opts, &cfg);
        if (mesh.V() == 0 || mesh.F() == 0) {
            std::fprintf(stderr, "FAIL: hy2mv_latents_to_mesh returned empty mesh\n");
            m.free();
            return 1;
        }
        std::printf("mesh ok: V=%d F=%d\n", mesh.V(), mesh.F());
    }

    if (!dump_prefix.empty()) {
        write_f32(dump_prefix + "_lat.bin", lat);
        write_f32(dump_prefix + "_xyz.bin", xyz);
        write_f32(dump_prefix + "_out.bin", out1);
        std::printf("dumped %s_{lat,xyz,out}.bin\n", dump_prefix.c_str());
    }

    m.free();
    return 0;
}
