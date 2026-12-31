// Hunyuan3D-2mv Turbo DiT (double + single stream, guidance-distilled) and
// ConsistencyFlowMatchEulerDiscreteScheduler sampler (native GGML, B=1).
#pragma once

#include <cstdint>
#include <vector>

namespace trellis {

struct Model;

struct HY2MVConfig {
    int   in_channels         = 64;
    int   out_channels        = 64;
    int   context_in_dim      = 1536;
    int   hidden_size         = 1024;
    int   mlp_hidden_dim      = 4096;
    int   num_heads           = 16;
    int   depth               = 16;
    int   depth_single_blocks = 32;
    int   num_latents         = 3072;
    // Matches Hunyuan3DDiT.forward calling timestep_embedding(x, 256, self.time_factor),
    // where self.time_factor (1000) fills the max_period parameter and time_factor stays 1000.
    float max_period          = 1000.0f;
    float time_scale          = 1000.0f;
    bool  guidance_embed      = true;
    int   num_train_timesteps = 1000;
    int   pcm_timesteps       = 100;
    // Optional block limits (<0 means use full depth / depth_single_blocks).
    // Intended only for lightweight CPU sanity tests.
    int   max_double_blocks   = -1;
    int   max_single_blocks   = -1;
};

// Parse HY2MVConfig from the GGUF's `hy2mv.config_json` / `hy2mv.component_config_json`
// metadata (falling back to Model::config_json and standard HY2MV Turbo defaults).
HY2MVConfig hy2mv_parse_config(const Model& model);

// Build the reversed-flow sigma schedule for ConsistencyFlowMatchEulerDiscreteScheduler.
// Returns `steps + 1` values starting at 0.0 (noise) and ending at 1.0 (data).
std::vector<float> hy2mv_consistency_sigmas(
    int steps,
    int num_train_timesteps = 1000,
    int pcm_timesteps = 100);

// Sinusoidal embedding in [cos, sin] order:
//   freqs[i] = exp(-log(max_period) * i / (dim / 2))
//   args[i]  = (value * time_scale) * freqs[i]
std::vector<float> hy2mv_timestep_embedding(
    float value,
    int dim = 256,
    float max_period = 1000.0f,
    float time_scale = 1000.0f);

// Run a single B=1 DiT forward pass.
//   latents : [n_lat * in_channels] contiguous token-major
//   context : [n_ctx * context_in_dim] contiguous token-major
//   t       : normalized timestep in [0, 1]
//   guidance: guidance scale embedded by model.guidance_in (when guidance_embed is true)
// Returns [n_lat * out_channels] contiguous token-major velocity prediction.
std::vector<float> hy2mv_forward(
    const Model& model,
    const std::vector<float>& latents,
    int n_lat,
    const std::vector<float>& context,
    int n_ctx,
    float t,
    float guidance,
    const HY2MVConfig* cfg = nullptr);

// Guidance-distilled HY2MV Turbo sampling loop.
//   context : [N_tokens * 1536] contiguous token-major conditioning features
// Returns   : [3072 * 64] raw latents BEFORE dividing by vae.scale_factor.
std::vector<float> hy2mv_sample(
    const Model& model,
    const std::vector<float>& context,
    int steps,
    float guidance,
    uint32_t seed);

} // namespace trellis
