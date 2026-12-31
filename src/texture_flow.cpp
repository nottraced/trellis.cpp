#include "texture_flow.h"
#include "mv_projection.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace trellis {

std::vector<float> texture_view_weights(const DualGrid& surface, const SurfaceVisibility& visibility,
                                        const std::vector<std::array<int,3>>& coords,
                                        const std::vector<ViewSpec>& views) {
    std::string error;
    if (!valid_projection_views(views, error)) throw std::invalid_argument(error);
    const int grid = surface.grid / 16; // four shape encoder space-to-channel reductions
    if (grid <= 0 || grid > 64 || surface.grid % 16 || coords.empty())
        throw std::invalid_argument("invalid texture grid");
    const size_t N = coords.size();
    std::vector<int> index(grid * grid * grid, -1);
    auto key = [grid](int x, int y, int z) {
        if (x < 0 || x >= grid || y < 0 || y >= grid || z < 0 || z >= grid)
            throw std::runtime_error("texture token outside shape grid");
        return (x * grid + y) * grid + z;
    };
    for (size_t n = 0; n < N; ++n) {
        auto [x,y,z] = coords[n];
        index[key(x,y,z)] = (int)n;
    }
    std::vector<float> w(views.size() * N);
    for (size_t v = 0; v < views.size(); ++v) {
        const int yaw = (int)views[v].az_deg / 90;
        const int axis = (yaw % 2) ? 0 : 1;
        const auto& hits = visibility.hits[yaw];
        if (hits.size() != (size_t)surface.grid * surface.grid)
            throw std::runtime_error("missing mesh visibility buffer");
        for (const auto& hit : hits) {
            if (hit.voxel < 0) continue;
            const auto& c = surface.coords.at(hit.voxel);
            // Each ray already measures projected area. Attenuate grazing
            // surfaces by cos^3, giving area * cos^4 independent of tessellation.
            const float mass = .25f * hit.cosine2 * std::sqrt(hit.cosine2);
            for (int i = 0; i < 4; ++i) {
                auto p = c;
                p[(axis+1)%3] += i & 1;
                p[(axis+2)%3] += i >> 1;
                int n = index[key(p[0]/16, p[1]/16, p[2]/16)];
                if (n < 0) throw std::runtime_error("visible voxel missing from shape SLAT");
                w[v*N+n] += mass;
            }
        }
    }

    // One full token face covers 16*16 rays. Fade isolated hits (<4
    // equivalent frontal rays) to the single-view prior. Fully hidden
    // tokens have no evidence and never divide by zero.
    size_t hidden = 0;
    for (size_t n = 0; n < N; ++n) {
        float total = 0;
        for (size_t v = 0; v < views.size(); ++v) total += w[v*N+n];
        if (total == 0) ++hidden;
        const float denom = std::max(total, 4.f);
        for (size_t v = 0; v < views.size(); ++v) w[v*N+n] /= denom;
        w[n] += 1.f - total / denom;
    }
    const auto means = mean_view_weights(w, (int)views.size());
    std::printf("[tex-mv] hidden=%zu/%zu mean weights", hidden, N);
    for (size_t v = 0; v < views.size(); ++v)
        std::printf(" %.0f=%.4f", views[v].az_deg, means[v]);
    std::printf("\n");
    if (hidden == N) throw std::runtime_error("no mesh surface visible to texture views");
    return w;
}

std::vector<float> sample_mesh_texture(const FlowFwd& forward, std::vector<float> noise,
                                       const std::vector<std::vector<float>>& conditions,
                                       const std::vector<float>& weights, const SamplerParams& sp) {
    if (conditions.empty() || conditions[0].empty() || noise.empty() || noise.size() % 32)
        throw std::invalid_argument("invalid mesh texture conditions or latent");
    MultiViewCond mv;
    mv.n_tok = (int)(noise.size() / 32);
    for (const auto& c : conditions) {
        if (c.size() != conditions[0].size()) throw std::invalid_argument("texture context size mismatch");
        mv.cond.emplace_back(c.data());
    }
    if (conditions.size() > 1 && weights.size() != conditions.size() * mv.n_tok)
        throw std::invalid_argument("missing texture view weights");
    mv.weights = weights.data();
    std::vector<float> neg(conditions[0].size(), 0.f);
    mv.neg = FlowCond(neg.data());
    return sample_flow_mv(forward, std::move(noise), mv, sp);
}
} // namespace trellis
