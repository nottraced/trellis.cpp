#pragma once
#include "flow_runner.h"
#include "mesh_voxelize.h"
#include "multiview.h"

namespace trellis {

// View-major [V,N] in the exact order of the encoded shape tokens.
std::vector<float> texture_view_weights(const DualGrid& surface, const SurfaceVisibility& visibility,
                                        const std::vector<std::array<int,3>>& coords,
                                        const std::vector<ViewSpec>& views);

// Shared noise and geometry, a separate image condition per forward.
std::vector<float> sample_mesh_texture(const FlowFwd& forward, std::vector<float> noise,
                                       const std::vector<std::vector<float>>& conditions,
                                       const std::vector<float>& weights, const SamplerParams& sp);
} // namespace trellis
