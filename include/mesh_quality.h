#pragma once
#include "multiview.h"
#include "dual_grid.h"

namespace trellis {
struct MeshQuality {
    float mean_iou=0, min_iou=1, outside=0, low=0;
    int major=0;
    std::array<float,4> view_iou{}; // indexed by cardinal azimuth / 90
    float score() const;
};
// Inputs remain unmodified. Throw on unreadable geometry rather than silently
// substituting a shape generated with different parameters.
// Takes a copy of the Y-up mesh for normalization and projection.
MeshQuality measure_mesh(Mesh mesh, const std::vector<ViewSpec>& views);
MeshQuality measure_mesh(const std::string& path, const std::vector<ViewSpec>& views);
std::string rank_meshes(const std::vector<std::string>& paths, const std::vector<ViewSpec>& views);
}
