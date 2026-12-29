// SparseStructureDecoder: SS latent [8,16,16,16] -> occupancy logits [64,64,64].
#pragma once
#include <array>
#include <string>
#include <vector>

namespace trellis {
struct Model;

// z: SS latent, torch [1,8,16,16,16] memory order (== ggml channels-last [16,16,16,8]).
// Returns occupancy logits in torch [1,1,64,64,64] memory (== ggml [64,64,64,1]),
// length 64*64*64. Threshold >0 for active voxels.
std::vector<float> ss_decode(const Model& m, const std::vector<float>& z);

// Active voxel coords from occupancy logits (torch [1,1,S,S,S], flat = x*S*S+y*S+z).
// out_res<=src_res downsamples by max-pool (a coarse voxel is active iff ANY of its
// (src/out)^3 sub-voxels has logit>0), matching the reference pipeline. Returns (x,y,z)
// in row-major (z fastest) order, like torch argwhere.
std::vector<std::array<int,3>> ss_coords(const std::vector<float>& logits, int src_res, int out_res);

// Dump raw 64^3 float32 SS occupancy logits (before 2^3 pooling) to `path` and write
// companion metadata JSON (`path + ".json"`) with N64/N32 totals and per-Y-layer counts.
bool dump_ss64_logits(const std::string& path,
                      const std::vector<float>& logits,
                      const std::vector<std::array<int,3>>& coords32,
                      std::string* err = nullptr);

// Load raw 64^3 float32 SS occupancy logits (torch [1,1,64,64,64] xyz layout) from `path`.
// Validates exact byte size (64^3 * sizeof(float)) and rejects non-finite values.
bool load_ss64_logits(const std::string& path,
                      std::vector<float>& logits,
                      std::string* err = nullptr);

} // namespace trellis
