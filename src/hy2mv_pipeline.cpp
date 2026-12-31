#include "hy2mv_pipeline.h"
#include "hy2mv_dit.h"
#include "hy2mv_encoder.h"
#include "hy2mv_vae.h"
#include "trellis_model.h"

#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace trellis {
namespace {

constexpr const char* kEncFile = "/hy2mv_dinov2_giant_mv.gguf";
constexpr const char* kDitFile = "/hy2mv_dit_turbo.gguf";
constexpr const char* kVaeFile = "/hy2mv_shape_vae.gguf";

std::vector<float> downsample_chw(const std::vector<float>& src, int S_src, int S_dst) {
    if (S_src == S_dst) return src;
    std::vector<float> dst((size_t)3 * (size_t)S_dst * (size_t)S_dst, 0.0f);
    const double scale = (double)S_src / (double)S_dst;
    for (int c = 0; c < 3; ++c) {
        for (int y = 0; y < S_dst; ++y) {
            const int sy = std::min(S_src - 1, (int)((y + 0.5) * scale));
            for (int x = 0; x < S_dst; ++x) {
                const int sx = std::min(S_src - 1, (int)((x + 0.5) * scale));
                dst[((size_t)c * (size_t)S_dst + (size_t)y) * (size_t)S_dst + (size_t)x] =
                    src[((size_t)c * (size_t)S_src + (size_t)sy) * (size_t)S_src + (size_t)sx];
            }
        }
    }
    return dst;
}

} // namespace

Mesh hy2mv_yup_to_trellis_zup(const Mesh& yup_mesh) {
    Mesh out;
    out.verts.resize(yup_mesh.verts.size());
    out.faces = yup_mesh.faces;
    for (int i = 0; i < yup_mesh.V(); ++i) {
        const float x = yup_mesh.verts[3 * i + 0];
        const float y = yup_mesh.verts[3 * i + 1];
        const float z = yup_mesh.verts[3 * i + 2];
        // Inverse of write_glb's (xt, yt, zt) -> (xt, zt, -yt)
        out.verts[3 * i + 0] = x;
        out.verts[3 * i + 1] = -z;
        out.verts[3 * i + 2] = y;
    }
    return out;
}

Mesh hy2mv_run_stage1(
    const HY2MVPipelineParams& params,
    const std::vector<ViewSpec>& views) {
    Mesh result;
    hy2mv_candidates(params, views, {params.seed},
                     [&](uint32_t, Mesh mesh) { result = std::move(mesh); });
    return result;
}

void hy2mv_candidates(HY2MVPipelineParams params, const std::vector<ViewSpec>& views,
                      const std::vector<uint32_t>& seeds,
                      const std::function<void(uint32_t, Mesh)>& consume) {
    if (seeds.empty()) throw std::invalid_argument("HY2MV requires at least one seed");
    if (params.models_dir.empty()) {
        throw std::invalid_argument("hy2mv_run_stage1: models_dir is empty");
    }
    if (params.steps <= 0) {
        throw std::invalid_argument("hy2mv_run_stage1: steps must be >= 1");
    }
    if (params.octree_resolution < 2) {
        throw std::invalid_argument("hy2mv_run_stage1: octree_resolution must be >= 2");
    }

    const auto ordered = hy2mv_order_views(views);
    const bool test_mode =
        params.test_enc_grid > 0 || params.test_enc_layers >= 0 ||
        params.test_n_lat > 0 || params.test_dit_double >= 0 ||
        params.test_dit_single >= 0 || params.test_vae_layers >= 0;

    // --- 1. DINOv2-giant MV encoder (load -> encode -> free) ---
    std::vector<float> context;
    int n_ctx_total = 0;
    {
        const std::string path = params.models_dir + kEncFile;
        std::printf("[hy2mv 1/3] load encoder %s\n", path.c_str());
        std::fflush(stdout);
        Model enc = Model::load(path, params.gpu);
        struct Guard { Model& m; ~Guard() { m.free(); } } g{enc};

        if (!test_mode) {
            context = hy2mv_encode(enc, views);
            n_ctx_total = (int)(context.size() / 1536);
        } else {
            HY2MVEncoderConfig ec = hy2mv_parse_encoder_config(enc);
            if (params.test_enc_layers >= 0) ec.max_layers = params.test_enc_layers;
            const int S = (params.test_enc_grid > 0 ? params.test_enc_grid * ec.patch_size : ec.image_size);
            const int n_tok = (S / ec.patch_size) * (S / ec.patch_size) + 1;
            const std::vector<float> ve = hy2mv_view_embeddings(ec.hidden_size, ec.view_num);
            context.reserve(ordered.size() * (size_t)n_tok * (size_t)ec.hidden_size);
            for (const auto& entry : ordered) {
                std::vector<float> chw = hy2mv_preprocess_image(entry.second.image, ec.proc_size, ec.image_size, ec.border_ratio, entry.second.canvas.get());
                if (S != ec.image_size) chw = downsample_chw(chw, ec.image_size, S);
                std::vector<float> feat = hy2mv_encode_chw(enc, chw, S, &ec);
                const float* row_ve = ve.data() + (size_t)entry.first * (size_t)ec.hidden_size;
                for (int t = 0; t < n_tok; ++t) {
                    float* dst = feat.data() + (size_t)t * (size_t)ec.hidden_size;
                    for (int d = 0; d < ec.hidden_size; ++d) dst[d] += row_ve[d];
                }
                context.insert(context.end(), feat.begin(), feat.end());
            }
            n_ctx_total = (int)(ordered.size() * (size_t)n_tok);
        }
        std::printf("[hy2mv 1/3] encoded %zu view(s) -> %d context tokens\n", ordered.size(), n_ctx_total);
        std::fflush(stdout);
    }

    auto generate = [&]() {
        // --- 2. HY2MV Turbo DiT sampler (load -> sample -> free) ---
        std::vector<float> raw_latents;
        int n_lat = 0;
        {
            const std::string path = params.models_dir + kDitFile;
            std::printf("[hy2mv 2/3] load DiT %s (steps=%d guidance=%.2f seed=%u)\n",
                        path.c_str(), params.steps, params.guidance, params.seed);
            std::fflush(stdout);
            Model dit = Model::load(path, params.gpu);
            struct Guard { Model& m; ~Guard() { m.free(); } } g{dit};

            if (!test_mode) {
                raw_latents = hy2mv_sample(dit, context, params.steps, params.guidance, params.seed);
                n_lat = (int)(raw_latents.size() / 64);
            } else {
                HY2MVConfig dc = hy2mv_parse_config(dit);
                if (params.test_dit_double >= 0) dc.max_double_blocks = params.test_dit_double;
                if (params.test_dit_single >= 0) dc.max_single_blocks = params.test_dit_single;
                n_lat = params.test_n_lat > 0 ? params.test_n_lat : dc.num_latents;
                const std::vector<float> sigmas =
                    hy2mv_consistency_sigmas(params.steps, dc.num_train_timesteps, dc.pcm_timesteps);
                std::mt19937 rng(params.seed);
                std::normal_distribution<float> randn(0.0f, 1.0f);
                raw_latents.resize((size_t)n_lat * (size_t)dc.in_channels);
                for (float& v : raw_latents) v = randn(rng);
                for (int i = 0; i < params.steps; ++i) {
                    const float dt = sigmas[(size_t)(i + 1)] - sigmas[(size_t)i];
                    const std::vector<float> vel =
                        hy2mv_forward(dit, raw_latents, n_lat, context, n_ctx_total,
                                      sigmas[(size_t)i], params.guidance, &dc);
                    for (size_t k = 0; k < raw_latents.size(); ++k) raw_latents[k] += dt * vel[k];
                }
            }
            std::printf("[hy2mv 2/3] sampled %d latents (raw, before /scale_factor)\n", n_lat);
            std::fflush(stdout);
        }
        // --- 3. ShapeVAE decoder + Marching Cubes (load -> decode -> free) ---
        Mesh mesh;
        {
            const std::string path = params.models_dir + kVaeFile;
            std::printf("[hy2mv 3/3] load ShapeVAE %s (res=%d bounds=%.3f hier=%d)\n",
                        path.c_str(), params.octree_resolution, params.bounds, params.hierarchical ? 1 : 0);
            std::fflush(stdout);
            Model vae = Model::load(path, params.gpu);
            struct Guard { Model& m; ~Guard() { m.free(); } } g{vae};

            HY2MVVAEConfig vc = hy2mv_parse_vae_config(vae);
            if (params.test_vae_layers >= 0) vc.max_decoder_layers = params.test_vae_layers;

            HY2MVDecodeOptions opts;
            opts.octree_resolution = params.octree_resolution;
            opts.min_resolution = params.min_resolution;
            opts.num_chunks = params.num_chunks;
            opts.bounds = params.bounds;
            opts.mc_level = params.mc_level;
            opts.scale_latents = true; // divide raw DiT latents by scale_factor ONCE
            opts.hierarchical = params.hierarchical;

            mesh = hy2mv_latents_to_mesh(vae, raw_latents, n_lat, opts, &vc);
            std::printf("[hy2mv 3/3] extracted coarse mesh V=%d F=%d\n", mesh.V(), mesh.F());
            std::fflush(stdout);
        }
        return mesh;
    };
    for (size_t i = 0; i < seeds.size(); ++i) {
        params.seed = seeds[i];
        if (seeds.size() > 1)
            std::printf("[hy2mv] candidate %zu/%zu seed=%u\n", i+1, seeds.size(), params.seed);
        consume(params.seed, generate());
    }
}

} // namespace trellis
