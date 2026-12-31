// Hunyuan3D-2mv ShapeVAE decoder (FourierEmbedder + latent self-attention
// transformer + cached-KV cross-attention decoder + hierarchical Marching Cubes).
#pragma once

#include "dual_grid.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

namespace trellis {

struct Model;

struct HY2MVVAEConfig {
    int   num_latents         = 3072;
    int   embed_dim           = 64;
    int   width               = 1024;
    int   heads               = 16;
    int   num_decoder_layers  = 16;
    int   mlp_expand_ratio    = 4;
    int   num_freqs           = 8;
    bool  include_pi          = false;  // HY2MV ShapeVAE uses include_pi=false
    bool  ln_post             = true;
    float scale_factor        = 0.9990943042622529f;
    // Optional limit (<0 means all num_decoder_layers); for lightweight CPU tests only.
    int   max_decoder_layers  = -1;
};

struct HY2MVDecodeOptions {
    int   octree_resolution = 384;
    int   min_resolution    = 63;
    int   num_chunks        = 20000;
    float bounds            = 1.01f;
    float mc_level          = 0.0f;
    bool  scale_latents     = true;  // divide raw DiT latents by scale_factor ONCE
    bool  hierarchical      = true;  // coarse-to-fine near-surface sampling
};

// Parse HY2MVVAEConfig from GGUF `hy2mv.component_config_json` (`params_resolved` / `params`).
HY2MVVAEConfig hy2mv_parse_vae_config(const Model& model);

// Fourier coordinate embedder matching hy3dgen FourierEmbedder:
//   freqs = [1, 2, ..., 2^(num_freqs-1)] (* pi if include_pi)
//   out = [x, y, z, sin(x*freqs, y*freqs, z*freqs), cos(x*freqs, y*freqs, z*freqs)]
// For num_freqs=8, include_input=true: out_dim = 51.
std::vector<float> hy2mv_fourier_embed(
    const float* xyz,
    int n_pts,
    int num_freqs = 8,
    bool include_pi = false);

// Persistent cached K/V state for ShapeVAE geo_decoder across query chunks.
// Runs `post_kl` + transformer blocks + `ln_2` + `c_kv` + `k_norm` ONCE and frees
// the transformer compute graph immediately to keep peak RAM low.
class HY2MVVAEDecoder {
public:
    HY2MVVAEDecoder(
        const Model& model,
        const std::vector<float>& latents,
        int n_lat,
        bool divide_by_scale_factor = true,
        const HY2MVVAEConfig* cfg = nullptr,
        int query_chunk_size = 4096);
    ~HY2MVVAEDecoder();

    HY2MVVAEDecoder(const HY2MVVAEDecoder&) = delete;
    HY2MVVAEDecoder& operator=(const HY2MVVAEDecoder&) = delete;

    // Evaluate occupancy logits at `n_pts` 3D coordinates (xyz [n_pts * 3]).
    // Positive logits indicate interior; negative logits indicate exterior.
    std::vector<float> eval_logits(const float* xyz, int n_pts);
    std::vector<float> eval_logits(const std::vector<float>& xyz) {
        return eval_logits(xyz.data(), (int)(xyz.size() / 3));
    }

    const HY2MVVAEConfig& config() const { return cfg_; }

private:
    const Model& model_;
    HY2MVVAEConfig cfg_;
    int n_lat_ = 0;
    int chunk_size_ = 4096;
    struct State;
    std::unique_ptr<State> state_;
};

// Generic hierarchical (or dense) near-surface sampler + Marching Cubes extractor.
// `eval_fn(xyz, out_logits)` evaluates occupancy logits (positive = inside).
// Exposed directly so unit tests can validate orientation/scale/bounds with an analytic sphere.
Mesh hy2mv_extract_mesh_from_field(
    const std::function<void(const float* xyz, int n_pts, float* out_logits)>& eval_fn,
    const HY2MVDecodeOptions& opts);

// Full ShapeVAE decode: raw latents [n_lat * embed_dim] -> triangle mesh in HY2MV Y-up space
// within [-bounds, bounds]^3 (with outward-oriented normals).
Mesh hy2mv_latents_to_mesh(
    const Model& vae_model,
    const std::vector<float>& raw_latents,
    int n_lat,
    const HY2MVDecodeOptions& opts = HY2MVDecodeOptions(),
    const HY2MVVAEConfig* cfg = nullptr);

} // namespace trellis
