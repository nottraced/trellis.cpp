// Direct3D-V3 x0 sampler. Templated so the CPU regression can supply a deterministic runner.
#pragma once
#include "direct3d_dit.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <utility>

namespace trellis::d3d_detail {

// World to camera, +Y up, +Z front. Apply to both patch and local voxel grids.
inline std::array<int, 3> rotate_coord(std::array<int, 3> p, int grid, int yaw) {
    const auto [x,y,z] = p;
    switch (yaw) {
        case   0: return p;
        case  90: return {grid-1-z, y, x};
        case 180: return {grid-1-x, y, grid-1-z};
        case 270: return {z, y, grid-1-x};
        default: throw std::invalid_argument("d3d: expected a cardinal yaw");
    }
}

inline std::array<int, 512> voxel_permutation(int yaw) {
    std::array<int, 512> perm{};
    for (int k = 0; k < 512; ++k) {
        const auto [x,y,z] = rotate_coord({k/64, k/8%8, k%8}, 8, yaw);
        perm[k] = x*64 + y*8 + z;
    }
    return perm;
}

template<class Runner>
void blend_views(Runner& runner, const D3DParams& p, const D3DMultiView& mv,
                 const std::vector<float>& latents, float t, const float* uncond,
                 const std::vector<float>& front_uncond, std::vector<float>& out, int& n_fwd) {
    const size_t n = mv.coords.size();
    std::vector<std::array<int, 3>> coords(n);
    std::vector<float> rotated(latents.size());
    for (size_t j = 0; j < n; ++j)
        for (int k = 0; k < 512; ++k) out[j*512+k] *= mv.weights[j][0];

    for (size_t v = 1; v < mv.yaw.size(); ++v) {
        // Preserve the row identity. Only the attention windows sort tokens,
        // and their bwd indices restore the original rows within each block.
        const auto perm = voxel_permutation(mv.yaw[v]);
        for (size_t j = 0; j < n; ++j) {
            coords[j] = rotate_coord(mv.coords[j], p.resolution / 8, mv.yaw[v]);
            for (int k = 0; k < 512; ++k) rotated[j*512+perm[k]] = latents[j*512+k];
        }
        runner.set_coords(coords);
        auto positive = runner.forward(rotated, t, mv.contexts[v].data());
        ++n_fwd;
        std::vector<float> negative;
        if (uncond && !mv.shared_uncond) {
            negative = runner.forward(rotated, t, uncond);
            ++n_fwd;
        }
        // Gather at the same indices to undo the rotation. The shared
        // unconditional prediction already lives in the canonical frame.
        for (size_t j = 0; j < n; ++j) {
            const float w = mv.weights[j][v];
            if (w == 0) continue;
            for (int k = 0; k < 512; ++k) {
                const size_t dst = j*512+k, src = j*512+perm[k];
                float x0 = positive[src];
                if (uncond) {
                    const float u = mv.shared_uncond ? front_uncond[dst] : negative[src];
                    x0 = u + p.guidance_scale * (x0 - u);
                }
                out[dst] += w * std::clamp(x0, p.clamp_min, p.clamp_max);
            }
        }
    }
    runner.set_coords(mv.coords);
}

template<class Runner>
std::vector<float> sample_x0(Runner& runner, const D3DParams& p,
                             const float* cond, const float* uncond,
                             uint32_t seed, const D3DMultiView* mv) {
    if (mv && (p.patch_size != 8 || p.in_channels != 1 || p.resolution % 8 ||
               mv->coords.size() != (size_t)runner.N() || mv->weights.size() != mv->coords.size() ||
               mv->yaw.size() < 2 || mv->yaw.size() > 4 || mv->yaw.front() != 0 ||
               mv->contexts.size() != mv->yaw.size()))
        throw std::invalid_argument("d3d: invalid multi-view inputs (requires scalar 8^3 patches)");
    const int P3 = p.patch_size * p.patch_size * p.patch_size * p.in_channels;
    const size_t total = (size_t)runner.N() * P3;
    std::mt19937 rng(seed);
    std::normal_distribution<float> randn(0.0f, 1.0f);

    std::vector<float> latents(total);
    for (float& v : latents) v = randn(rng);

    const auto t0 = std::chrono::steady_clock::now();
    int n_fwd = 0;
    for (int i = 0; i < p.steps; ++i) {
        const float t      = (float)i / (float)p.steps;
        const float t_next = (float)(i + 1) / (float)p.steps;
        const bool use_cfg = uncond && p.guidance_scale > 1.0f &&
                             (t < p.cfg_high) && (p.cfg_low == 0.0f || t > p.cfg_low);

        std::vector<float> out = runner.forward(latents, t, cond);
        ++n_fwd;
        std::vector<float> x_uncond;
        if (use_cfg) {
            x_uncond = runner.forward(latents, t, uncond);
            ++n_fwd;
            for (size_t k = 0; k < total; ++k) {
                float v = x_uncond[k] + p.guidance_scale * (out[k] - x_uncond[k]);
                out[k] = std::clamp(v, p.clamp_min, p.clamp_max);
            }
        } else {
            for (float& v : out) v = std::clamp(v, p.clamp_min, p.clamp_max);
        }

        // Blend guided x0 estimates before drawing noise once for this step.
        if (mv && std::binary_search(mv->steps.begin(), mv->steps.end(), i))
            blend_views(runner, p, *mv, latents, t, use_cfg ? uncond : nullptr, x_uncond, out, n_fwd);

        if (i + 1 < p.steps) {
            for (size_t k = 0; k < total; ++k) {
                latents[k] = out[k] * t_next + (1.0f - t_next) * randn(rng);
            }
        } else {
            latents = std::move(out);
        }
        const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        printf("      [d3d %d] step %2d/%d  t=%.3f%s  %.1fs\n",
               p.resolution, i + 1, p.steps, t, use_cfg ? " (CFG)" : "", el);
        fflush(stdout);
    }
    const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("      [d3d %d] %d steps, %d forwards, %.1fs\n", p.resolution, p.steps, n_fwd, el);
    fflush(stdout);
    return latents;
}

} // namespace trellis::d3d_detail
