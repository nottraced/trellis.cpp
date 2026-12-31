// Direct3D-V3 sparse surface voxelization (mesh -> patch coords) and sparse Marching Cubes (SDF -> mesh).
#pragma once
#include <array>
#include <vector>
#include "dual_grid.h"

namespace trellis {

enum class ZBufMode { Environment, Off, Soft, Hard };

// Voxelize `coarse` into active patch coordinates [N][3] in [0, resolution/patch_size)^3.
// Centers & scales the mesh to fit 1.9 * scale in [-1, 1]^3, shrinking via binary search
// until the occupied patch count <= max_tokens (matching direct3d/utils/voxelization.py).
// Optional visibility is empty unless normals and z-buffering are enabled.
// Columns are +Z,+X,-Z,-X, independent of input order.
// Optional unit normals follow the returned patch order and final fitted scale.
std::vector<std::array<int, 3>> d3d_mesh_patches(const Mesh& coarse, int resolution,
                                                 int patch_size = 8, int max_tokens = 180000,
                                                 std::vector<std::array<float, 3>>* normals = nullptr,
                                                 std::vector<std::array<float, 4>>* visibility = nullptr,
                                                 ZBufMode mode = ZBufMode::Environment);

// Normalized positive cosine powers for up to four horizontal cameras, front first.
std::array<float, 4> d3d_view_weights(const std::array<float, 3>& normal,
                                      const std::vector<int>& yaw, float power,
                                      const std::array<float, 4>* visibility = nullptr);

// Extract a triangle mesh from sparse SDF patch predictions `sdf` ([patch_size^3 * N],
// patch-major with voxel offset dx*64 + dy*8 + dz) at `patch_coords` ([N][3]).
// Output vertices are normalized to [-0.5, 0.5]^3 (matching direct3d/utils/sparse_mc.py).
Mesh d3d_sparse_mc(const std::vector<float>& sdf,
                   const std::vector<std::array<int, 3>>& patch_coords,
                   int resolution, int patch_size = 8, float mc_threshold = 0.0f);

} // namespace trellis
