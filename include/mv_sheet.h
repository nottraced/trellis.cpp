#pragma once
#include "mesh_quality.h"
#include <array>

namespace trellis {
struct TrellisParams;

// Indexed by canonical azimuth / 90, regardless of quadrant order.
struct SheetView {
    int quadrant = -1;
    int x0 = 0, y0 = 0, x1 = 0, y1 = 0; // half-open, relative to cell
    int area = 0;
    int width() const { return x1-x0; }
    int height() const { return y1-y0; }
};

struct SheetRun {
    int width = 0, height = 0, side = 0;
    std::array<SheetView,4> cells;
    float height_spread = 0, baseline_spread = 0;
    float mirror_iou[2] = {};
    std::vector<std::string> warnings;
    std::vector<MeshQuality> scores;
    int best = -1;

    // Returns true for a new winner. Exact ties keep the earlier candidate.
    bool consider(const MeshQuality& candidate);
    void write(const TrellisParams& cfg, uint32_t seed, const std::string& status,
               const std::string& error = {}) const;
};

std::vector<ViewSpec> prepare_sheet(const std::string& path, const std::string& order, SheetRun& run);
} // namespace trellis
