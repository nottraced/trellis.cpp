#pragma once
#include "multiview.h"
#include <cstdint>

namespace trellis {

// Pixel coordinates denote pixel centers. World space is TRELLIS (+Z up, -Y front).
struct OrthoView {
    int width = 0, height = 0, quarter = 0;
    float scale = 0, cx = 0, cy = 0;
    std::vector<uint8_t> rgba, mask;
    std::vector<float> depth;
    float iou = 0;
    std::array<float, 3> project(const float* p) const;
    float facing(const float* normal) const;
    bool contains(const float* p, int margin = 0) const;
};

bool parse_projection_power(const char* value, float& power);
bool valid_projection_views(const std::vector<ViewSpec>& views, std::string& error);
std::vector<OrthoView> project_views(const std::vector<ViewSpec>& views,
                                    const std::vector<float>& vertices,
                                    const std::vector<int32_t>& faces);

struct MvTexture {
    std::vector<OrthoView> views;
    float power = 8;
    bool correct_materials = false;
    // Keep the neural PBR sample where projection confidence is low.
    bool blend(const float* point, const float* normal, float* pbr) const;
};

} // namespace trellis
