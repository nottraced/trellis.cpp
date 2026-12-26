#pragma once
#include "flat_u64_map.h"
#include "uv_bake.h"
#include "tri_bvh.h"
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace trellis::detail {
struct VoxSampler {
    FlatU64Map map;
    const std::vector<float>* feats;
    int res;
    const TriBvh* snap;
    const float* snap_verts;
    const int32_t* snap_faces;
    bool project_first;
    // Mask each coordinate to 20 bits so negative coordinates during neighbor/fallback
    // probes cannot bleed into upper bits (and top 4 bits stay 0, keeping UINT64_MAX free).
    static inline uint64_t key(int x, int y, int z) {
        return ((uint64_t)(uint32_t)(x & 0xFFFFF) << 40) |
               ((uint64_t)(uint32_t)(y & 0xFFFFF) << 20) |
               (uint64_t)(uint32_t)(z & 0xFFFFF);
    }
    explicit VoxSampler(const VoxelPbr& v)
        : feats(v.feats), res(v.res), snap(v.snap),
          snap_verts(v.snap_verts), snap_faces(v.snap_faces), project_first(v.project_first) {
        map.reserve(v.coords->size());
        for (size_t i = 0; i < v.coords->size(); ++i) {
            const auto& c = (*v.coords)[i];
            map.emplace(key(c[0], c[1], c[2]), (int32_t)i);
        }
    }
    bool trilinear(const float p[3], float out[6]) const {
        float w[3]; int b[3];
        for (int a = 0; a < 3; ++a) {
            const float gf = (p[a] + 0.5f) * res - 0.5f;
            b[a] = (int)std::floor(gf);
            w[a] = gf - b[a];
        }
        float acc[6] = {0,0,0,0,0,0}, wsum = 0.f;
        for (int dz = 0; dz < 2; ++dz) for (int dy = 0; dy < 2; ++dy) for (int dx = 0; dx < 2; ++dx) {
            const float ww = (dx ? w[0] : 1-w[0]) * (dy ? w[1] : 1-w[1]) * (dz ? w[2] : 1-w[2]);
            if (ww <= 0.f) continue;
            const int32_t idx = map.find(key(b[0]+dx, b[1]+dy, b[2]+dz));
            if (idx < 0) continue;
            const float* f = &(*feats)[(size_t)idx * 6];
            for (int k = 0; k < 6; ++k) acc[k] += ww * f[k];
            wsum += ww;
        }
        if (wsum <= 1e-6f) return false;
        for (int k = 0; k < 6; ++k) out[k] = acc[k] / wsum;
        return true;
    }
    struct FacingFilter {
        const float* verts;
        const int32_t* faces;
        float n[3];
        float min_dot;
        static bool accept(void* ctx, int32_t f, const float[3]) {
            const FacingFilter* c = (const FacingFilter*)ctx;
            const int32_t* hf = &c->faces[3*(size_t)f];
            const float* a = &c->verts[3*(size_t)hf[0]];
            const float* b = &c->verts[3*(size_t)hf[1]];
            const float* d = &c->verts[3*(size_t)hf[2]];
            const float e1[3] = { b[0]-a[0], b[1]-a[1], b[2]-a[2] };
            const float e2[3] = { d[0]-a[0], d[1]-a[1], d[2]-a[2] };
            const float fn[3] = { e1[1]*e2[2]-e1[2]*e2[1], e1[2]*e2[0]-e1[0]*e2[2], e1[0]*e2[1]-e1[1]*e2[0] };
            const float len = std::sqrt(fn[0]*fn[0] + fn[1]*fn[1] + fn[2]*fn[2]);
            if (len <= 1e-20f) return false;
            const float dot = fn[0]*c->n[0] + fn[1]*c->n[1] + fn[2]*c->n[2];
            return std::fabs(dot) >= c->min_dot * len;
        }
    };
    bool sample(const float p[3], float out[6], const float* normal_hint = nullptr) const {
        if (project_first && snap) {
            const TriBvh::Hit hit = snap->closest(p);
            if (hit.face >= 0 && trilinear(hit.point, out)) return true;
            // Keep the existing recovery path for holes in the sparse field.
        }
        if (trilinear(p, out)) return true;
        if (snap) {
            const float max_d = 8.0f / res;
            if (normal_hint && snap_verts && snap_faces) {
                FacingFilter flt{ snap_verts, snap_faces, {normal_hint[0], normal_hint[1], normal_hint[2]}, 0.2588f };
                const TriBvh::Hit hf = snap->closest_filtered(p, &FacingFilter::accept, &flt, max_d);
                if (hf.face >= 0 && trilinear(hf.point, out)) return true;
            }
            const TriBvh::Hit h = snap->closest(p, max_d);
            if (h.face >= 0 && trilinear(h.point, out)) return true;
        }
        int b[3];
        float fraction[3];
        for (int a = 0; a < 3; ++a) {
            const float grid = (p[a] + 0.5f) * res - 0.5f;
            b[a] = (int)std::floor(grid);
            fraction[a] = grid - b[a];
        }
        // Radius 8 matches the snap search (max_d = 8/res): mixed res-1024 mesh vs res-512 PBR
        // drifts up to ~4.8 voxels at flat walls (measured 7.5% miss at r=3, 0.0% at r=5..8).
        for (int r = 1; r <= 8; ++r) {
            float racc[6] = {0,0,0,0,0,0}; int hits = 0;
            for (int dz = -r; dz <= r+1; ++dz) for (int dy = -r; dy <= r+1; ++dy) for (int dx = -r; dx <= r+1; ++dx) {
                const float distance = std::max({std::abs(dx-fraction[0]),
                    std::abs(dy-fraction[1]), std::abs(dz-fraction[2])});
                if (distance > r+0.5f || (r>1 && distance <= r-0.5f)) continue;
                const int32_t idx = map.find(key(b[0]+dx, b[1]+dy, b[2]+dz));
                if (idx < 0) continue;
                const float* f = &(*feats)[(size_t)idx * 6];
                for (int k = 0; k < 6; ++k) racc[k] += f[k];
                ++hits;
            }
            if (hits) {
                for (int k = 0; k < 6; ++k) out[k] = racc[k] / hits;
                return true;
            }
        }
        return false;
    }
};
}
