#include "direct3d_geom.h"
#include "mc_cases_classic.h"
#include "uv_bake.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <vector>

namespace trellis {

namespace {

struct P3 {
    float x, y, z;
};

static inline P3 sub3(const P3& a, const P3& b) { return { a.x - b.x, a.y - b.y, a.z - b.z }; }
static inline P3 cross3(const P3& a, const P3& b) {
    return { a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x };
}
static inline float dot3(const P3& a, const P3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

struct ZBufConfig {
    ZBufMode mode = ZBufMode::Off;
    int res = 256;
    float eps_voxels = 4.0f;
};

static ZBufConfig read_zbuf_config(int dim, ZBufMode mode) {
    ZBufConfig cfg;
    const char* env = std::getenv("TRELLIS_D3D_MV_ZBUF");
    if (mode == ZBufMode::Environment) {
        if (!env || env[0] == '\0' || std::strcmp(env, "0") == 0 ||
            std::strcmp(env, "off") == 0 || std::strcmp(env, "false") == 0) {
            return cfg;
        }
        mode = std::strcmp(env, "hard") == 0 ? ZBufMode::Hard : ZBufMode::Soft;
    }
    if (mode == ZBufMode::Off) return cfg;
    cfg.mode = mode;

    cfg.res = std::min(dim, 256);
    if (const char* r = std::getenv("TRELLIS_D3D_MV_ZBUF_RES")) {
        int v = std::atoi(r);
        if (v >= 64) cfg.res = std::min({v, dim, 1024});
    }
    cfg.eps_voxels = std::max(1.0f, 4.0f * (float)dim / 512.0f);
    if (const char* e = std::getenv("TRELLIS_D3D_MV_ZBUF_EPS")) {
        char* end = nullptr;
        float v = std::strtof(e, &end);
        if (end != e && v >= 0.0f && std::isfinite(v)) cfg.eps_voxels = v;
    }
    return cfg;
}

static inline bool overlap_on_axis(const P3 tv[3], const P3& half, const P3& ax) {
    if (ax.x == 0.0f && ax.y == 0.0f && ax.z == 0.0f) return true;
    float p0 = dot3(tv[0], ax), p1 = dot3(tv[1], ax), p2 = dot3(tv[2], ax);
    float mn = std::min({ p0, p1, p2 });
    float mx = std::max({ p0, p1, p2 });
    float r = half.x * std::fabs(ax.x) + half.y * std::fabs(ax.y) + half.z * std::fabs(ax.z);
    return !(mn > r || mx < -r);
}

// Exact 13-axis SAT triangle-cube intersection (matching third_party/voxelization/src/voxel_kernel.cu).
static inline bool tri_intersects_cube(const P3& v0, const P3& v1, const P3& v2,
                                       const P3& cube_min, float inv_dim_m1) {
    const float h = 0.5f * inv_dim_m1;
    const P3 center = { cube_min.x + h, cube_min.y + h, cube_min.z + h };
    const P3 box_half = { h, h, h };
    const P3 tv[3] = { sub3(v0, center), sub3(v1, center), sub3(v2, center) };
    const P3 e0 = sub3(tv[1], tv[0]);
    const P3 e1 = sub3(tv[2], tv[1]);
    const P3 e2 = sub3(tv[0], tv[2]);

    const P3 axes[13] = {
        { 1, 0, 0 }, { 0, 1, 0 }, { 0, 0, 1 },
        cross3(e0, e1),
        { 0, -e0.z, e0.y }, { 0, -e1.z, e1.y }, { 0, -e2.z, e2.y },
        { e0.z, 0, -e0.x }, { e1.z, 0, -e1.x }, { e2.z, 0, -e2.x },
        { -e0.y, e0.x, 0 }, { -e1.y, e1.x, 0 }, { -e2.y, e2.x, 0 },
    };
    for (int i = 0; i < 13; ++i) {
        if (!overlap_on_axis(tv, box_half, axes[i])) return false;
    }
    return true;
}

static std::vector<std::array<int, 3>> voxelize_patches_once(
    const std::vector<float>& centered_verts, const std::vector<int32_t>& faces,
    float scale, int dim, int patch_size) {
    const int grid = dim / patch_size;
    const size_t g3 = (size_t)grid * grid * grid;
    std::vector<uint8_t> occupied(g3, 0);

    const float mult = 0.5f * scale;
    const float inv_dm1 = 1.0f / (float)(dim - 1);
    const int F = (int)faces.size() / 3;

    // Directly mark dilated patch occupancy from intersecting voxels (avoids 3.6 GB dense 1536^3 grid).
    auto mark_range = [&](int f0, int f1, std::vector<uint8_t>& occ) {
        for (int f = f0; f < f1; ++f) {
            const int i0 = faces[3 * f + 0], i1 = faces[3 * f + 1], i2 = faces[3 * f + 2];
            const P3 v0 = { centered_verts[3 * i0 + 0] * mult, centered_verts[3 * i0 + 1] * mult, centered_verts[3 * i0 + 2] * mult };
            const P3 v1 = { centered_verts[3 * i1 + 0] * mult, centered_verts[3 * i1 + 1] * mult, centered_verts[3 * i1 + 2] * mult };
            const P3 v2 = { centered_verts[3 * i2 + 0] * mult, centered_verts[3 * i2 + 1] * mult, centered_verts[3 * i2 + 2] * mult };

            float minX = std::min({ v0.x, v1.x, v2.x }), maxX = std::max({ v0.x, v1.x, v2.x });
            float minY = std::min({ v0.y, v1.y, v2.y }), maxY = std::max({ v0.y, v1.y, v2.y });
            float minZ = std::min({ v0.z, v1.z, v2.z }), maxZ = std::max({ v0.z, v1.z, v2.z });

            // Cube for voxel i spans [i/(dim-1)-0.5, (i+1)/(dim-1)-0.5]. Padding by 1 voxel on each side
            // covers every voxel that could possibly pass SAT intersection.
            int iMin = std::max(0, (int)std::floor((minX + 0.5f) * (dim - 1)) - 1);
            int jMin = std::max(0, (int)std::floor((minY + 0.5f) * (dim - 1)) - 1);
            int kMin = std::max(0, (int)std::floor((minZ + 0.5f) * (dim - 1)) - 1);
            int iMax = std::min(dim - 1, (int)std::floor((maxX + 0.5f) * (dim - 1)) + 1);
            int jMax = std::min(dim - 1, (int)std::floor((maxY + 0.5f) * (dim - 1)) + 1);
            int kMax = std::min(dim - 1, (int)std::floor((maxZ + 0.5f) * (dim - 1)) + 1);
            // Every possible write falls in the padded patch box, including +1 dilation.
            const int hiX = std::min(dim - 1, iMax + 1) / patch_size;
            const int hiY = std::min(dim - 1, jMax + 1) / patch_size;
            const int hiZ = std::min(dim - 1, kMax + 1) / patch_size;
            bool covered = true;
            for (int x = iMin / patch_size; x <= hiX && covered; ++x)
                for (int y = jMin / patch_size; y <= hiY && covered; ++y)
                    for (int z = kMin / patch_size; z <= hiZ; ++z)
                        if (!occ[((size_t)x * grid + y) * grid + z]) {
                            covered = false;
                            break;
                        }
            if (covered) continue;

            for (int ix = iMin; ix <= iMax; ++ix) {
                const float qx = (float)ix * inv_dm1 - 0.5f;
                const int px0 = ix / patch_size;
                const int px1 = std::min(dim - 1, ix + 1) / patch_size;
                for (int iy = jMin; iy <= jMax; ++iy) {
                    const float qy = (float)iy * inv_dm1 - 0.5f;
                    const int py0 = iy / patch_size;
                    const int py1 = std::min(dim - 1, iy + 1) / patch_size;
                    for (int iz = kMin; iz <= kMax; ++iz) {
                        const float qz = (float)iz * inv_dm1 - 0.5f;
                        if (!tri_intersects_cube(v0, v1, v2, { qx, qy, qz }, inv_dm1)) continue;
                        const int pz0 = iz / patch_size;
                        const int pz1 = std::min(dim - 1, iz + 1) / patch_size;
                        // Dilate by +1 along each axis in voxel space and mark covering patches.
                        occ[((size_t)px0 * grid + py0) * grid + pz0] = 1;
                        if (pz1 != pz0) occ[((size_t)px0 * grid + py0) * grid + pz1] = 1;
                        if (py1 != py0) {
                            occ[((size_t)px0 * grid + py1) * grid + pz0] = 1;
                            if (pz1 != pz0) occ[((size_t)px0 * grid + py1) * grid + pz1] = 1;
                        }
                        if (px1 != px0) {
                            occ[((size_t)px1 * grid + py0) * grid + pz0] = 1;
                            if (pz1 != pz0) occ[((size_t)px1 * grid + py0) * grid + pz1] = 1;
                            if (py1 != py0) {
                                occ[((size_t)px1 * grid + py1) * grid + pz0] = 1;
                                if (pz1 != pz0) occ[((size_t)px1 * grid + py1) * grid + pz1] = 1;
                            }
                        }
                    }
                }
            }
        }
    };

    const int hw = (int)std::max(1u, std::min(8u, std::thread::hardware_concurrency()));
    const int nt = (F >= 4096 && g3 <= 8 * 1024 * 1024) ? std::min(hw, F / 1024) : 1;
    if (nt <= 1) {
        mark_range(0, F, occupied);
    } else {
        std::vector<std::vector<uint8_t>> locals((size_t)(nt - 1), std::vector<uint8_t>(g3, 0));
        std::vector<std::thread> workers;
        workers.reserve((size_t)(nt - 1));
        struct JoinGuard {
            std::vector<std::thread>& w;
            ~JoinGuard() { for (auto& th : w) if (th.joinable()) th.join(); }
        } guard{ workers };
        const int chunk = (F + nt - 1) / nt;
        for (int t = 1; t < nt; ++t) {
            const int f0 = t * chunk;
            const int f1 = std::min(F, f0 + chunk);
            if (f0 >= f1) break;
            workers.emplace_back([&, t, f0, f1]() { mark_range(f0, f1, locals[(size_t)(t - 1)]); });
        }
        mark_range(0, std::min(F, chunk), occupied);
        for (auto& th : workers) th.join();
        for (const auto& loc : locals) {
            for (size_t i = 0; i < g3; ++i) occupied[i] |= loc[i];
        }
    }

    std::vector<std::array<int, 3>> coords;
    for (int x = 0; x < grid; ++x)
        for (int y = 0; y < grid; ++y)
            for (int z = 0; z < grid; ++z)
                if (occupied[((size_t)x * grid + y) * grid + z])
                    coords.push_back({ x, y, z });
    return coords;
}

// Compute per-patch orthographic visibility for cardinal cameras {+Z, +X, -Z, -X}
// using a two-sided triangle rasterized z-buffer in voxel units.
static std::vector<std::array<float, 4>> compute_patch_visibility(
    const std::vector<float>& centered, const std::vector<int32_t>& faces, float scale,
    int dim, int size, const std::vector<std::array<int, 3>>& coords,
    const std::vector<int>& index, const ZBufConfig& cfg) {
    const int grid = dim / size;
    const float mid = 0.5f * (dim - 1);
    const int zres = cfg.res;
    const float to_px = (float)zres / (float)(dim - 1);
    const size_t plane = (size_t)zres * (size_t)zres;

    auto key = [grid](int x, int y, int z) { return (x * grid + y) * grid + z; };
    auto cell = [&](float x) { return std::clamp((int)std::floor((x + mid + 0.5f) / size), 0, grid - 1); };
    auto vertex = [&](int i) {
        const float* v = centered.data() + 3 * i;
        return P3{v[0] * scale * mid, v[1] * scale * mid, v[2] * scale * mid};
    };

    // Orthographic projections aligned with voxel grid:
    // v=0 (+Z): (u,w,d) = (x,y,z), v=1 (+X): (z,y,x), v=2 (-Z): (x,y,-z), v=3 (-X): (z,y,-x).
    auto project = [](const P3& p, int v, float& u, float& w, float& d) {
        switch (v) {
            case 0: u = p.x; w = p.y; d =  p.z; break;
            case 1: u = p.z; w = p.y; d =  p.x; break;
            case 2: u = p.x; w = p.y; d = -p.z; break;
            default: u = p.z; w = p.y; d = -p.x; break;
        }
    };

    auto raster_tri = [&](const P3& a, const P3& b, const P3& c, int v, auto&& emit) {
        float au, aw, ad, bu, bw, bd, cu, cw, cd;
        project(a, v, au, aw, ad);
        project(b, v, bu, bw, bd);
        project(c, v, cu, cw, cd);
        const float ax = (au + mid) * to_px, ay = (aw + mid) * to_px;
        const float bx = (bu + mid) * to_px, by = (bw + mid) * to_px;
        const float cx = (cu + mid) * to_px, cy = (cw + mid) * to_px;
        const float mnx = std::min({ax, bx, cx}), mxx = std::max({ax, bx, cx});
        const float mny = std::min({ay, by, cy}), mxy = std::max({ay, by, cy});
        const int x0 = std::max(0, (int)std::floor(mnx));
        const int x1 = std::min(zres - 1, (int)std::floor(mxx));
        const int y0 = std::max(0, (int)std::floor(mny));
        const int y1 = std::min(zres - 1, (int)std::floor(mxy));
        const float area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
        bool hit = false;
        if (std::fabs(area) > 1e-6f) {
            const float inv_area = 1.0f / area;
            for (int py = y0; py <= y1; ++py) {
                const float sy = (float)py + 0.5f;
                for (int px = x0; px <= x1; ++px) {
                    const float sx = (float)px + 0.5f;
                    const float w0 = ((bx - sx) * (cy - sy) - (by - sy) * (cx - sx)) * inv_area;
                    const float w1 = ((cx - sx) * (ay - sy) - (cy - sy) * (ax - sx)) * inv_area;
                    const float w2 = 1.0f - w0 - w1;
                    if (w0 >= -1e-4f && w1 >= -1e-4f && w2 >= -1e-4f) {
                        const float d = w0 * ad + w1 * bd + w2 * cd;
                        emit(px, py, d, w0, w1, w2);
                        hit = true;
                    }
                }
            }
        }
        // Keep tiny sub-pixel triangles from punching pinholes in the depth buffer.
        if (!hit && (x1 - x0 <= 1) && (y1 - y0 <= 1) && std::fabs(area) > 0.0f) {
            const int px = std::clamp((int)std::floor((ax + bx + cx) / 3.0f), 0, zres - 1);
            const int py = std::clamp((int)std::floor((ay + by + cy) / 3.0f), 0, zres - 1);
            const float d = std::max({ad, bd, cd});
            emit(px, py, d, 1.0f / 3.0f, 1.0f / 3.0f, 1.0f / 3.0f);
        }
    };

    const float neg_inf = -std::numeric_limits<float>::infinity();
    std::array<std::vector<float>, 4> zbuf;
    for (int v = 0; v < 4; ++v) zbuf[v].assign(plane, neg_inf);

    // Pass 1: build two-sided nearest-surface orthographic z-buffer for each cardinal camera.
    for (size_t f = 0; f < faces.size(); f += 3) {
        const P3 a = vertex(faces[f]), b = vertex(faces[f + 1]), c = vertex(faces[f + 2]);
        for (int v = 0; v < 4; ++v) {
            auto& zb = zbuf[v];
            raster_tri(a, b, c, v, [&](int px, int py, float d, float, float, float) {
                float& cur = zb[(size_t)py * zres + px];
                if (d > cur) cur = d;
            });
        }
    }

    // Pass 2: count visible vs total projected surface samples per patch and camera.
    const size_t N = coords.size();
    std::vector<std::array<uint32_t, 4>> tot_cnt(N);
    std::vector<std::array<uint32_t, 4>> vis_cnt(N);
    const float eps = cfg.eps_voxels;

    for (size_t f = 0; f < faces.size(); f += 3) {
        const P3 a = vertex(faces[f]), b = vertex(faces[f + 1]), c = vertex(faces[f + 2]);
        for (int v = 0; v < 4; ++v) {
            const auto& zb = zbuf[v];
            raster_tri(a, b, c, v, [&](int px, int py, float d, float w0, float w1, float w2) {
                const float x = w0 * a.x + w1 * b.x + w2 * c.x;
                const float y = w0 * a.y + w1 * b.y + w2 * c.y;
                const float z = w0 * a.z + w1 * b.z + w2 * c.z;
                const int idx = index[key(cell(x), cell(y), cell(z))];
                if (idx < 0) return;
                tot_cnt[(size_t)idx][v] += 1;
                if (d >= zb[(size_t)py * zres + px] - eps) {
                    vis_cnt[(size_t)idx][v] += 1;
                }
            });
        }
    }

    // Fallback for dilated/grazing patches that had zero rasterized surface samples in view v:
    // test the patch center against the z-buffer so empty neighbor patches don't drop blindly.
    std::vector<std::array<float, 4>> vis(N);
    for (size_t i = 0; i < N; ++i) {
        const P3 center = {
            (coords[i][0] + 0.5f) * size - mid - 0.5f,
            (coords[i][1] + 0.5f) * size - mid - 0.5f,
            (coords[i][2] + 0.5f) * size - mid - 0.5f,
        };
        for (int v = 0; v < 4; ++v) {
            if (tot_cnt[i][v] > 0) {
                vis[i][v] = (float)vis_cnt[i][v] / (float)tot_cnt[i][v];
            } else {
                float cu, cw, cd;
                project(center, v, cu, cw, cd);
                const int px = std::clamp((int)std::floor((cu + mid) * to_px), 0, zres - 1);
                const int py = std::clamp((int)std::floor((cw + mid) * to_px), 0, zres - 1);
                const float z = zbuf[v][(size_t)py * zres + px];
                vis[i][v] = (z == neg_inf || cd >= z - eps - 0.5f * size) ? 1.0f : 0.0f;
            }
        }
    }
    return vis;
}

// Accumulate each intersecting face once per patch, weighted by its area. Use
// the final fitted mesh, not the occupancy shortcut (which skips covered faces).
static std::vector<std::array<float, 3>> patch_normals(
    const std::vector<float>& centered, std::vector<int32_t> faces, float scale,
    int dim, int size, const std::vector<std::array<int, 3>>& coords,
    const ZBufConfig& zbuf_cfg, std::vector<std::array<float, 4>>* visibility) {
    // A raw dual grid can have mixed winding. Repair a private copy only,
    // leaving the mesh used for occupancy and the single-view path untouched.
    clean_mesh((int)centered.size() / 3, faces, centered.data());
    const int grid = dim / size;
    auto key = [grid](int x, int y, int z) { return (x * grid + y) * grid + z; };
    std::vector<int> index((size_t)grid * grid * grid, -1);
    for (size_t i = 0; i < coords.size(); ++i)
        index[key(coords[i][0], coords[i][1], coords[i][2])] = (int)i;

    // In voxel units, patch p has sample centers p*size ... (p+1)*size-1.
    const float mid = 0.5f * (dim - 1);
    auto vertex = [&](int i) {
        const float* v = centered.data() + 3 * i;
        return P3{v[0] * scale * mid, v[1] * scale * mid, v[2] * scale * mid};
    };
    auto cell = [&](float x) { return std::clamp((int)std::floor((x + mid + 0.5f) / size), 0, grid - 1); };
    auto lower = [&](int i) { return i * size - mid - 0.5f; };
    std::vector<P3> sum(coords.size());
    for (size_t f = 0; f < faces.size(); f += 3) {
        const P3 a = vertex(faces[f]), b = vertex(faces[f+1]), c = vertex(faces[f+2]);
        const P3 n = cross3(sub3(b, a), sub3(c, a));
        const int xmax = cell(std::max({a.x,b.x,c.x}));
        const int ymax = cell(std::max({a.y,b.y,c.y}));
        const int zmax = cell(std::max({a.z,b.z,c.z}));
        for (int x = cell(std::min({a.x,b.x,c.x})); x <= xmax; ++x)
            for (int y = cell(std::min({a.y,b.y,c.y})); y <= ymax; ++y)
                for (int z = cell(std::min({a.z,b.z,c.z})); z <= zmax; ++z) {
                    const int i = index[key(x,y,z)];
                    if (i < 0 || !tri_intersects_cube(a,b,c, {lower(x),lower(y),lower(z)}, (float)size)) continue;
                    sum[i].x += n.x;
                    sum[i].y += n.y;
                    sum[i].z += n.z;
                }
    }
    std::vector<std::array<float, 3>> normals(coords.size());
    for (size_t i = 0; i < coords.size(); ++i) {
        P3 n = sum[i];
        float length = std::sqrt(dot3(n,n));
        if (length <= 1e-10f) {
            const auto& p = coords[i];
            n = {p[0] + 0.5f - grid/2.f, p[1] + 0.5f - grid/2.f, p[2] + 0.5f - grid/2.f};
            length = std::sqrt(dot3(n,n));
        }
        if (length != 0) normals[i] = {n.x/length, n.y/length, n.z/length};
    }
    if (zbuf_cfg.mode != ZBufMode::Off) {
        *visibility = compute_patch_visibility(centered, faces, scale, dim, size, coords, index, zbuf_cfg);
        if (zbuf_cfg.mode == ZBufMode::Hard)
            for (auto& patch : *visibility)
                for (auto& value : patch) value = value > 0.f ? 1.f : 0.f;
        std::printf("      [d3d-mv-zbuf] mode=%s res=%d eps=%.2f patches=%zu\n",
                    zbuf_cfg.mode == ZBufMode::Hard ? "hard" : "soft",
                    zbuf_cfg.res, zbuf_cfg.eps_voxels, coords.size());
        std::fflush(stdout);
    }
    return normals;
}

} // namespace

std::vector<std::array<int, 3>> d3d_mesh_patches(const Mesh& coarse, int resolution,
                                                 int patch_size, int max_tokens,
                                                 std::vector<std::array<float, 3>>* normals,
                                                 std::vector<std::array<float, 4>>* visibility,
                                                 ZBufMode mode) {
    if (visibility) visibility->clear();
    const ZBufConfig zbuf_cfg = normals && visibility ? read_zbuf_config(resolution, mode) : ZBufConfig{};
    const int V = coarse.V();
    if (V == 0 || coarse.F() == 0)
        throw std::runtime_error("d3d_mesh_patches: empty coarse mesh");
    float lo[3] = { std::numeric_limits<float>::max(), std::numeric_limits<float>::max(), std::numeric_limits<float>::max() };
    float hi[3] = { -std::numeric_limits<float>::max(), -std::numeric_limits<float>::max(), -std::numeric_limits<float>::max() };
    for (int i = 0; i < V; ++i) {
        for (int a = 0; a < 3; ++a) {
            float v = coarse.verts[3 * i + a];
            if (v < lo[a]) lo[a] = v;
            if (v > hi[a]) hi[a] = v;
        }
    }
    float ext = std::max({ hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2] });
    if (ext <= 0.0f) throw std::runtime_error("d3d_mesh_patches: zero-extent coarse mesh");
    float mid[3] = { 0.5f * (lo[0] + hi[0]), 0.5f * (lo[1] + hi[1]), 0.5f * (lo[2] + hi[2]) };
    const float norm_s = 1.9f / ext;
    std::vector<float> centered(coarse.verts.size());
    for (int i = 0; i < V; ++i)
        for (int a = 0; a < 3; ++a)
            centered[3 * i + a] = (coarse.verts[3 * i + a] - mid[a]) * norm_s;

    auto coords = voxelize_patches_once(centered, coarse.faces, 1.0f, resolution, patch_size);
    if (coords.empty())
        throw std::runtime_error("d3d_mesh_patches: no occupied patches produced");
    if ((int)coords.size() <= max_tokens) {
        if (normals) *normals = patch_normals(centered, coarse.faces, 1.f, resolution, patch_size, coords, zbuf_cfg, visibility);
        return coords;
    }

    const float min_scale = 1.0f / (float)(resolution - 1);
    float lo_s = min_scale, hi_s = 1.0f;
    float best_scale = 0.0f;
    std::vector<std::array<int, 3>> best_coords;
    printf("      [d3d] stage %d^3: %zu patches > max_tokens (%d); binary-searching scale\n",
           resolution, coords.size(), max_tokens);
    std::fflush(stdout);
    for (int it = 0; it < 12; ++it) {
        if (hi_s - lo_s < 0.01f * hi_s && !best_coords.empty()) break;
        const float mid_s = 0.5f * (lo_s + hi_s);
        auto c = voxelize_patches_once(centered, coarse.faces, mid_s, resolution, patch_size);
        if (c.empty()) {
            lo_s = mid_s;
            continue;
        }
        if ((int)c.size() <= max_tokens) {
            best_scale = mid_s;
            best_coords = std::move(c);
            lo_s = mid_s;
        } else {
            hi_s = mid_s;
        }
    }
    if (best_coords.empty()) {
        auto c = voxelize_patches_once(centered, coarse.faces, min_scale, resolution, patch_size);
        if (c.empty())
            throw std::runtime_error("d3d_mesh_patches: no occupied patches produced");
        if ((int)c.size() <= max_tokens) {
            best_scale = min_scale;
            best_coords = std::move(c);
        } else {
            throw std::runtime_error("d3d_mesh_patches: cannot fit mesh within max_tokens");
        }
    }
    printf("      [d3d] stage %d^3: fitted scale=%.4f -> %zu patches (<= %d)\n",
           resolution, best_scale, best_coords.size(), max_tokens);
    std::fflush(stdout);
    if (normals) *normals = patch_normals(centered, coarse.faces, best_scale, resolution, patch_size, best_coords, zbuf_cfg, visibility);
    return best_coords;
}

std::array<float, 4> d3d_view_weights(const std::array<float, 3>& normal,
                                      const std::vector<int>& yaw, float power,
                                      const std::array<float, 4>* vis_ptr) {
    // CLI camera directions in order of increasing azimuth: +Z, +X, -Z, -X.
    const std::array<float, 4> dot = {normal[2], normal[0], -normal[2], -normal[0]};
    std::array<float, 4> raw{};
    float raw_peak = 0;
    for (size_t i = 0; i < yaw.size(); ++i) {
        raw.at(i) = std::max(0.f, dot.at(yaw[i] / 90));
        raw_peak = std::max(raw_peak, raw[i]);
    }

    if (vis_ptr) {
        std::array<float, 4> vis{};
        float peak = 0.0f;
        float neg_peak = 0.0f;
        int best_vis = -1;
        float best_score = -2.0f;
        for (size_t i = 0; i < yaw.size(); ++i) {
            const int dir = yaw[i] / 90;
            const float raw_v = std::clamp((*vis_ptr)[dir], 0.0f, 1.0f);
            vis[i] = raw_v;
            if (vis[i] > 0.0f) {
                peak = std::max(peak, raw[i]);
                neg_peak = std::max(neg_peak, -dot[dir]);
                // Fallback tie-break when all visible cameras have dot <= 0:
                // prefer the visible camera most aligned with the flipped normal (-n),
                // weighted by visibility.
                const float score = std::max(0.0f, -dot[dir]) * vis[i] + 1e-4f * vis[i];
                if (score > best_score) {
                    best_score = score;
                    best_vis = (int)i;
                }
            }
        }
        if (peak > 0.0f) {
            std::array<float, 4> w{};
            float sum = 0.0f;
            for (size_t i = 0; i < yaw.size(); ++i) {
                if (vis[i] > 0.0f && raw[i] > 0.0f) {
                    w[i] = std::pow(raw[i] / peak, power) * vis[i];
                    sum += w[i];
                }
            }
            if (sum > 0.0f) {
                for (float& v : w) v /= sum;
                return w;
            }
        }
        // Every visible camera faces the back side of the mesh normal (likely flipped
        // winding on a non-manifold coarse sheet): blend visible cameras using -dot.
        if (neg_peak > 0.0f) {
            std::array<float, 4> w{};
            float sum = 0.0f;
            for (size_t i = 0; i < yaw.size(); ++i) {
                if (vis[i] > 0.0f && dot[yaw[i] / 90] < 0.0f) {
                    w[i] = std::pow(-dot[yaw[i] / 90] / neg_peak, power) * vis[i];
                    sum += w[i];
                }
            }
            if (sum > 0.0f) {
                for (float& v : w) v /= sum;
                return w;
            }
        }
        if (best_vis >= 0) {
            std::array<float, 4> w{};
            w[best_vis] = 1.0f;
            return w;
        }
        // All requested cameras occluded: fall through to unmasked cosine weights.
    }

    if (!raw_peak) return {1, 0, 0, 0};
    // Rescale before pow to avoid underflow for grazing angles or high powers.
    std::array<float, 4> w{};
    float sum = 0;
    for (size_t i = 0; i < yaw.size(); ++i) {
        w[i] = std::pow(raw[i] / raw_peak, power);
        sum += w[i];
    }
    for (float& v : w) v /= sum;
    return w;
}

Mesh d3d_sparse_mc(const std::vector<float>& sdf,
                   const std::vector<std::array<int, 3>>& patch_coords,
                   int resolution, int patch_size, float mc_threshold) {
    const int N = (int)patch_coords.size();
    const int P3 = patch_size * patch_size * patch_size;
    if (N == 0 || sdf.size() != (size_t)N * P3)
        throw std::runtime_error("d3d_sparse_mc: invalid SDF size");

    const int64_t R = resolution;
    const int64_t R2 = R * R;

    struct Sample { uint64_t key; float val; };
    std::vector<Sample> samples;
    samples.reserve((size_t)N * P3);

    for (int p = 0; p < N; ++p) {
        const int ox = patch_coords[p][0] * patch_size;
        const int oy = patch_coords[p][1] * patch_size;
        const int oz = patch_coords[p][2] * patch_size;
        const float* psdf = sdf.data() + (size_t)p * P3;
        for (int dx = 0; dx < patch_size; ++dx) {
            const int x = ox + dx;
            if (x < 0 || x >= resolution - 1) continue;
            for (int dy = 0; dy < patch_size; ++dy) {
                const int y = oy + dy;
                if (y < 0 || y >= resolution - 1) continue;
                for (int dz = 0; dz < patch_size; ++dz) {
                    const int z = oz + dz;
                    if (z < 0 || z >= resolution - 1) continue;
                    const int loc = (dx * patch_size + dy) * patch_size + dz;
                    uint64_t key = (uint64_t)x * R2 + (uint64_t)y * R + (uint64_t)z;
                    samples.push_back({ key, psdf[loc] - mc_threshold });
                }
            }
        }
    }
    if (samples.empty()) throw std::runtime_error("d3d_sparse_mc: no valid SDF samples");
    std::sort(samples.begin(), samples.end(), [](const Sample& a, const Sample& b) { return a.key < b.key; });

    const size_t M = samples.size();
    const int64_t corner_off[8] = { 0, 1, R + 1, R, R2, R2 + 1, R2 + R + 1, R2 + R };
    static constexpr int EDGES[12][2] = {
        {0, 1}, {1, 2}, {2, 3}, {3, 0},
        {4, 5}, {5, 6}, {6, 7}, {7, 4},
        {0, 4}, {1, 5}, {2, 6}, {3, 7},
    };

    // Fast lookup via sorted binary search (keys are monotonic).
    auto find_key = [&](uint64_t k) -> int64_t {
        size_t lo = 0, hi = M;
        while (lo < hi) {
            size_t mid = lo + ((hi - lo) >> 1);
            if (samples[mid].key < k) lo = mid + 1;
            else hi = mid;
        }
        return (lo < M && samples[lo].key == k) ? (int64_t)lo : -1;
    };

    // Edge-pair deduplication map -> vertex index.
    std::unordered_map<uint64_t, int32_t> edge_vert;
    edge_vert.reserve(M / 4);
    Mesh mesh;
    const float inv_rm1 = 1.0f / (float)(resolution - 1);

    auto get_edge_vert = [&](int64_t ia, int64_t ib) -> int32_t {
        int64_t a = std::min(ia, ib), b = std::max(ia, ib);
        uint64_t pk = ((uint64_t)a << 32) | (uint64_t)(uint32_t)b;
        auto it = edge_vert.find(pk);
        if (it != edge_vert.end()) return it->second;

        uint64_t ka = samples[(size_t)a].key, kb = samples[(size_t)b].key;
        float ax = (float)(ka / (uint64_t)R2), ay = (float)((ka / (uint64_t)R) % (uint64_t)R), az = (float)(ka % (uint64_t)R);
        float bx = (float)(kb / (uint64_t)R2), by = (float)((kb / (uint64_t)R) % (uint64_t)R), bz = (float)(kb % (uint64_t)R);
        float sa = samples[(size_t)a].val, sb = samples[(size_t)b].val;
        float denom = sa - sb;
        float t = std::fabs(denom) > 1e-20f ? (sa / denom) : 0.5f;
        int32_t vid = (int32_t)mesh.V();
        mesh.verts.push_back((ax + t * (bx - ax)) * inv_rm1 - 0.5f);
        mesh.verts.push_back((ay + t * (by - ay)) * inv_rm1 - 0.5f);
        mesh.verts.push_back((az + t * (bz - az)) * inv_rm1 - 0.5f);
        edge_vert.emplace(pk, vid);
        return vid;
    };

    for (size_t i = 0; i < M; ++i) {
        const uint64_t base_k = samples[i].key;
        int64_t cidx[8];
        cidx[0] = (int64_t)i;
        int cid = (samples[i].val < 0.0f) ? 1 : 0;
        bool ok = true;
        for (int c = 1; c < 8; ++c) {
            int64_t j = find_key(base_k + (uint64_t)corner_off[c]);
            if (j < 0) { ok = false; break; }
            cidx[c] = j;
            if (samples[(size_t)j].val < 0.0f) cid |= (1 << c);
        }
        if (!ok || cid == 0 || cid == 255) continue;

        const int8_t* row = MC_CASES_CLASSIC[cid];
        for (int s = 0; s < 16 && row[s] >= 0; s += 3) {
            int e0 = row[s], e1 = row[s + 1], e2 = row[s + 2];
            if (e1 < 0 || e2 < 0) break;
            mesh.faces.push_back(get_edge_vert(cidx[EDGES[e0][0]], cidx[EDGES[e0][1]]));
            mesh.faces.push_back(get_edge_vert(cidx[EDGES[e1][0]], cidx[EDGES[e1][1]]));
            mesh.faces.push_back(get_edge_vert(cidx[EDGES[e2][0]], cidx[EDGES[e2][1]]));
        }
    }

    if (mesh.F() > 0) {
        fill_holes(mesh.verts, mesh.faces, 0.30f);
    }
    return mesh;
}

} // namespace trellis
