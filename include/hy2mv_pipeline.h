// Native HY2MV Turbo Stage 1 orchestration:
//   hy2mv_dinov2_giant_mv.gguf -> hy2mv_dit_turbo.gguf -> hy2mv_shape_vae.gguf
// Loads and frees each model sequentially to keep RAM/VRAM low.
#pragma once

#include "dual_grid.h"
#include "multiview.h"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace trellis {

struct HY2MVPipelineParams {
    std::string models_dir;       // directory with the three hy2mv_*.gguf files
    int         gpu               = 0;
    int         steps             = 10;
    float       guidance          = 5.0f;
    uint32_t    seed              = 42;
    int         octree_resolution = 384;
    int         min_resolution    = 63;
    int         num_chunks        = 20000;
    float       bounds            = 1.01f;
    float       mc_level          = 0.0f;
    bool        hierarchical      = true;
    // Optional overrides (<0 means full production sizes); for lightweight CPU smoke tests only.
    int         test_enc_grid     = -1;
    int         test_enc_layers   = -1;
    int         test_n_lat        = -1;
    int         test_dit_double   = -1;
    int         test_dit_single   = -1;
    int         test_vae_layers   = -1;
};

// Run native HY2MV Turbo Stage 1 sequentially across the 3 GGUF models.
// Returns a triangle mesh in HY2MV / glTF / Direct3D-V3 Y-up space within [-bounds, bounds]^3.
Mesh hy2mv_run_stage1(
    const HY2MVPipelineParams& params,
    const std::vector<ViewSpec>& views);

// Encode once. Deliver each Y-up mesh after releasing the sampler and decoder.
void hy2mv_candidates(HY2MVPipelineParams params, const std::vector<ViewSpec>& views,
                      const std::vector<uint32_t>& seeds,
                      const std::function<void(uint32_t, Mesh)>& consume);

// Convert HY2MV / glTF Y-up (x, y, z) -> TRELLIS Z-up (x, -z, y) so trellis::write_glb
// rotates it right back to the exact Y-up GLB coordinates (x, y, z).
Mesh hy2mv_yup_to_trellis_zup(const Mesh& yup_mesh);

} // namespace trellis
