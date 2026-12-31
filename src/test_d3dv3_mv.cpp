// CPU-only regression for selective Direct3D-V3 multi-view. No model files.
#include "direct3d_geom.h"
#include "direct3d_sampler.h"
#include "trellis_args.h"

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <numeric>

using namespace trellis;
using namespace trellis::d3d_detail;
using Coord = std::array<int, 3>;
using Normal = std::array<float, 3>;
using Floats = std::vector<float>;

#define CHECK(...) do { if (!(__VA_ARGS__)) { \
    std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #__VA_ARGS__); std::exit(1); } } while (0)

static void rotations() {
    // Axe on +X, backpack on -Z, shield on -X. Check horizontal sign too.
    CHECK(rotate_coord({63,17,29}, 64, 90) == Coord{34,17,63});
    CHECK(rotate_coord({21,38,0}, 64, 180) == Coord{42,38,63});
    CHECK(rotate_coord({0,14,39}, 64, 270) == Coord{39,14,63});
    CHECK(voxel_permutation(90)[7*64+3*8+1] == 6*64+3*8+7);
    CHECK(voxel_permutation(180)[2*64+4*8] == 5*64+4*8+7);
    CHECK(voxel_permutation(270)[5*8+2] == 2*64+5*8+7);

    for (int yaw : {0,90,180,270}) {
        const int inv = (360-yaw)%360;
        const auto perm = voxel_permutation(yaw), undo = voxel_permutation(inv);
        for (int g : {8,64,128,192}) {
            for (int x = 0; x < g; ++x)
                for (int z = 0; z < g; ++z) {
                    const Coord a{x, (x+z)%g, z}, b = rotate_coord(a, g, yaw);
                    CHECK(b[0] >= 0 && b[0] < g && b[1] == a[1] && b[2] >= 0 && b[2] < g);
                    CHECK(rotate_coord(b, g, inv) == a);
                }
        }
        Floats data(3*512), rotated(data.size()), back(data.size());
        std::iota(data.begin(), data.end(), 0.f);
        data[0] = -0.f;
        for (int j = 0; j < 3; ++j) {
            for (int k = 0; k < 512; ++k) rotated[j*512+perm[k]] = data[j*512+k];
            for (int k = 0; k < 512; ++k) back[j*512+undo[k]] = rotated[j*512+k];
        }
        CHECK(std::memcmp(data.data(), back.data(), data.size()*sizeof(float)) == 0);
    }
}

static void weights() {
    const std::vector<int> yaw{0,90,180,270};
    const Normal face[] = {{0,0,1},{1,0,0},{0,0,-1},{-1,0,0}};
    for (int i = 0; i < 4; ++i) {
        const auto w = d3d_view_weights(face[i], yaw, 8);
        CHECK(w[i] == 1 && std::accumulate(w.begin(), w.end(), 0.f) == 1);
    }
    for (float power : {2.f,4.f,8.f}) {
        const auto w = d3d_view_weights({0.4f,0,0.8f}, yaw, power);
        CHECK(std::abs(w[0]+w[1]-1) < 1e-6f && w[2] == 0 && w[3] == 0);
        CHECK(std::abs(w[0]/w[1]-std::pow(2.f,power)) < 1e-5f);
    }
    CHECK(d3d_view_weights({0,1,0}, yaw, 8)[0] == 1);
    CHECK(d3d_view_weights({-1,0,0}, {0,90}, 8)[0] == 1);
    CHECK(d3d_view_weights({-1,0,0}, {0,270,90}, 8)[1] == 1);

    const std::array<float, 4> rear_only{0,0,1,0}, hidden{}, partial{1,.5f,0,0};
    CHECK(d3d_view_weights(face[0], yaw, 8, &rear_only)[2] == 1);
    CHECK(d3d_view_weights(face[0], {0,180}, 8, &rear_only)[1] == 1);
    CHECK(d3d_view_weights(face[0], yaw, 8, &hidden)[0] == 1);
    CHECK(std::abs(d3d_view_weights({1,0,1}, yaw, 8, &partial)[0] - 2.f/3) < 1e-6f);

    // Degenerate triangles still mark patches but contribute no normal.
    Mesh line{{-1,0,0, 0,0,0, 1,0,0}, {0,1,2}};
    std::vector<Normal> radial;
    auto cells = d3d_mesh_patches(line,64,8,1000,&radial);
    CHECK(!cells.empty() && cells.size() == radial.size());
    for (size_t i = 0; i < cells.size(); ++i) {
        float r2 = 0;
        for (int j = 0; j < 3; ++j) r2 += (cells[i][j]-3.5f)*(cells[i][j]-3.5f);
        for (int j = 0; j < 3; ++j)
            CHECK(std::abs(radial[i][j] - (cells[i][j]-3.5f)/std::sqrt(r2)) < 1e-6f);
    }

    // Flat walls of a cube have axis normals even away from face centers.
    // Exercise both winding conventions, including after max-token fitting.
    Mesh cube{{-1,-1,-1, 1,-1,-1, 1,1,-1, -1,1,-1, -1,-1,1, 1,-1,1, 1,1,1, -1,1,1},
              {0,2,1, 0,3,2, 4,5,6, 4,6,7, 0,1,5, 0,5,4, 2,3,7, 2,7,6,
               1,2,6, 1,6,5, 3,0,4, 3,4,7}};
    for (int limit : {1000, 180}) {
        std::vector<Normal> normals;
        auto coords = d3d_mesh_patches(cube, 64, 8, limit, &normals);
        CHECK(coords == d3d_mesh_patches(cube, 64, 8, limit));
        std::vector<std::array<float, 4>> visibility;
        CHECK(coords == d3d_mesh_patches(cube, 64, 8, limit, &normals, &visibility, ZBufMode::Soft));
        CHECK(visibility.size() == coords.size());
        CHECK(coords == d3d_mesh_patches(cube, 64, 8, limit, &normals, &visibility, ZBufMode::Off));
        CHECK(visibility.empty());
        CHECK(coords.size() == normals.size() && coords.size() <= (size_t)limit);
        int faces = 0;
        for (size_t i = 0; i < coords.size(); ++i) {
            const auto [x,y,z] = coords[i];
            if (y != 3 || x != 3) continue;
            CHECK(normals[i] == Normal{0,0,z < 4 ? -1.f : 1.f});
            ++faces;
        }
        CHECK(faces == 2);
        std::reverse(cube.faces.begin(), cube.faces.end());
        std::swap(cube.faces[0],cube.faces[1]); // also break local winding
        std::swap(cube.faces[24],cube.faces[25]);
    }
}

static bool cli(std::vector<std::string> args, TrellisParams& p) {
    std::vector<char*> argv;
    for (auto& s : args) argv.push_back(s.data());
    std::string err;
    std::vector<ViewSpec> views;
    return parse_args((int)argv.size(), argv.data(), p) && resolve_views(p, views, err);
}

static void arguments() {
    std::vector<int> steps;
    CHECK(parse_d3d_mv_steps("last",15,steps) && steps == std::vector<int>{14});
    CHECK(parse_d3d_mv_steps("mid",15,steps) && steps == std::vector<int>{10});
    CHECK(parse_d3d_mv_steps("mid",12,steps) && steps == std::vector<int>{8});
    CHECK(parse_d3d_mv_steps("mid",1,steps) && steps == std::vector<int>{0});
    CHECK(parse_d3d_mv_steps("8,10,12",15,steps) && steps == std::vector<int>{8,10,12});
    for (auto bad : {"","-1","15","10,","2,,3","1,1","mid,2","3x","99999999999"})
        CHECK(!parse_d3d_mv_steps(bad,15,steps));
    TrellisParams pipeline;
    CHECK(cli({"test","--direct3d","f","--view","b:180","--res","512","--models","geometry",
               "--texture-models","smd","--remesh-res","1024","--tex-res","1024",
               "--d3d-mv-steps","all","--d3d-mv-zbuf","soft"},pipeline));
    const auto tex = pipeline.texture_stage();
    CHECK(pipeline.models == "geometry" && pipeline.hr_res == 512 && !pipeline.cascade);
    CHECK(tex.models == "smd" && tex.hr_res == 1024 && tex.cascade);
    CHECK(pipeline.d3d_mv_zbuf == ZBufMode::Soft && pipeline.d3d_mv_steps.size() == 10);
    for (auto args : std::vector<std::vector<std::string>>{
        {"test","--direct3d","f","--remesh-res","0"},
        {"test","--direct3d","f","--texture-mesh","m.glb"},
        {"test","--direct3d","f","--no-texture","--texture-models","smd"},
        {"test","--direct3d","f","--d3d-mv-zbuf","soft"},
        {"test","f","--remesh-res","1024"}}) {
        TrellisParams invalid;
        CHECK(!cli(args, invalid));
    }
    TrellisParams rank, rank_bad;
    CHECK(cli({"test","--direct3d","f","--view","b:180","--view","r:90","--view","l:270",
               "--coarse-candidate","m","--coarse-candidate","n","--rank-only"},rank));
    CHECK(rank.rank_only && rank.coarse_candidates.size()==2);
    CHECK(!cli({"test","--direct3d","f","--rank-only"},rank_bad));
    TrellisParams paint, auto_paint, solo, full;
    CHECK(cli({"test","f","--texture-mesh","m","--view","b:180","--mv-texture","flow"},paint));
    CHECK(paint.require_mv_flow);
    CHECK(cli({"test","f","--texture-mesh","m","--view","b:180"},auto_paint));
    CHECK(cli({"test","f","--texture-mesh","m"},solo));
    CHECK(cli({"test","--direct3d","--hy2mv-models","hy","f","--view","r:90","--view","b:180",
               "--view","l:270","--mv-texture","flow","--texture-models","smd"},full));
    CHECK(full.texture_stage().views.size() == 3 && full.texture_stage().image == "f");
    for (auto args : std::vector<std::vector<std::string>>{
        {"test","f","--texture-mesh","m","--view","b:180","--mv-texture","project"},
        {"test","f","--direct3d","--view","b:180","--mv-texture","project"},
        {"test","f","--texture-mesh","m","--view","b:180","--mv-texture-power","2"},
        {"test","f","--direct3d","--view","b:180","--mv-materials","chroma"},
        {"test","f","--texture-mesh","m","--mv-texture","flow"},
        {"test","f","--direct3d","--view","b:180","--no-texture","--mv-texture","flow"},
        {"test","f","--view","b:180","--mv-texture","flow"},
        {"test","f","--texture-mesh","m","--view","b:45"},
        {"test","f","--texture-mesh","m","--view","b:0"},
        {"test","f","--texture-mesh","m","--view","b:180","--mv-stages","none"}}) {
        TrellisParams invalid;
        CHECK(!cli(args, invalid));
    }
    TrellisParams single, multi, pair;
    CHECK(cli({"test","--model","direct3d","front.png"},single));
    CHECK(single.image == "front.png" && single.views.empty() && single.d3d_steps == 10 &&
          single.d3d_cfg == 7 && single.d3d_max_tokens == 20000 && single.d3d_mv_steps.empty() &&
          !single.d3d_mv_shared_uncond && single.d3d_mv_power == 8);
    CHECK(cli({"test","--direct3d","--view","f:0","--view","r:right","--view","b:180:0",
               "--view","l:left","--d3d-mv-steps","mid","--d3d-steps","15",
               "--d3d-mv-power","4","--d3d-mv-shared-uncond"},multi));
    CHECK(multi.d3d_mv_steps == std::vector<int>{10} && multi.d3d_mv_power == 4 && multi.d3d_mv_shared_uncond);
    for (int i = 0; i < 4; ++i) CHECK(multi.views[i].az_deg == 90*i);
    CHECK(cli({"test","--direct3d","f","--view","b:back"},pair));
    for (auto bad : {"r:45","r:90:1","r:top","r:0","r:360","r:-90"}) {
        TrellisParams p;
        CHECK(!cli({"test","--direct3d","f","--view",bad},p));
    }
    TrellisParams many, wrong, offset;
    CHECK(!cli({"test","--direct3d","f","--view","r:90","--yaw-offset","15"},offset));
    CHECK(!cli({"test","--direct3d","f","--view","r:90","--view","b:180","--view","l:270","--view","f:0"},many));
    CHECK(!cli({"test","--direct3d","--view","r:90","--view","b:180"},wrong));
}

// A coordinate-sensitive stand-in for the DiT. Every camera must see the
// very same noisy sample, with both its patch and voxel indices rotated.
struct Probe {
    std::vector<Coord> canonical{{62,5,21},{1,45,33}}, coords = canonical;
    std::vector<Floats> history;
    int calls = 0, changes = 0;
    int N() const { return (int)coords.size(); }
    void set_coords(const std::vector<Coord>& c) { coords = c; ++changes; }
    Floats forward(const Floats& x, float, const float* ctx) {
        ++calls;
        int view = 0;
        while (view < 4 && coords[0] != rotate_coord(canonical[0],64,90*view)) ++view;
        CHECK(view < 4 && (*ctx == 0 || *ctx == view+1));
        if (view == 0 && *ctx) history.push_back(x);
        const auto perm = voxel_permutation(90*view);
        Floats result(x.size());
        for (int j = 0; j < N(); ++j) {
            CHECK(coords[j] == rotate_coord(canonical[j],64,90*view));
            for (int k = 0; k < 512; ++k) {
                const int src = j*512+perm[k];
                CHECK(x[src] == history.back()[j*512+k]);
                result[src] = (*ctx ? *ctx/16 : view/32.f) + k/8192.f;
            }
        }
        return result;
    }
};

static void trajectory(int steps, const char* spec, int expected, bool shared = false) {
    Probe probe;
    D3DParams p;
    p.steps = steps;
    D3DMultiView mv;
    mv.shared_uncond = shared;
    mv.coords = probe.canonical;
    mv.yaw = {0,90,180,270};
    mv.contexts = {{1},{2},{3},{4}};
    mv.weights = {{0,1,0,0},{0.5f,0,0.25f,0.25f}};
    if (spec) CHECK(parse_d3d_mv_steps(spec, steps, mv.steps));
    const float zero = 0;
    auto result = sample_x0(probe,p,mv.contexts[0].data(),&zero,42,spec ? &mv : nullptr);
    CHECK(probe.calls == expected && probe.coords == probe.canonical);
    CHECK(probe.changes == 4*(int)mv.steps.size() && probe.history.size() == (size_t)steps);

    // Independent canonical reference. Compare every input and final x0,
    // including the original single-view noise stream and CFG interval.
    std::mt19937 rng(42);
    std::normal_distribution<float> randn(0.f,1.f);
    Floats x(result.size());
    for (float& f : x) f = randn(rng);
    for (int i = 0; i < steps; ++i) {
        CHECK(x == probe.history[i]);
        const float t = float(i)/steps, next = float(i+1)/steps;
        const bool active = std::count(mv.steps.begin(),mv.steps.end(),i) != 0;
        for (size_t k = 0; k < x.size(); ++k) {
            float x0 = 0;
            for (int v = 0; v < 4; ++v) {
                const float offset = (k%512)/8192.f;
                const float pos = (v+1)/16.f + offset, neg = (shared ? 0 : v)/32.f + offset;
                const float guided = t > 0.1f && t < 0.9f ? neg + 4*(pos-neg) : pos;
                const float w = active ? mv.weights[k/512][v] : float(v == 0);
                x0 += w * std::clamp(guided,-1.f,1.f);
            }
            x[k] = i+1 == steps ? x0 : x0*next + (1-next)*randn(rng);
        }
    }
    CHECK(x == result);
}

// Reference copy of the pre-optimization blend_views loop for equivalence tests and CPU benchmarks.
template<class Runner>
static void blend_views_ref(Runner& runner, const D3DParams& p, const D3DMultiView& mv,
                            const Floats& latents, float t, const float* uncond,
                            const Floats& front_uncond, Floats& out, int& n_fwd) {
    const size_t n = mv.coords.size();
    std::vector<Coord> coords(n);
    Floats rotated(latents.size());
    for (size_t j = 0; j < n; ++j)
        for (int k = 0; k < 512; ++k) out[j*512+k] *= mv.weights[j][0];

    for (size_t v = 1; v < mv.yaw.size(); ++v) {
        const auto perm = voxel_permutation(mv.yaw[v]);
        for (size_t j = 0; j < n; ++j) {
            coords[j] = rotate_coord(mv.coords[j], p.resolution / 8, mv.yaw[v]);
            for (int k = 0; k < 512; ++k) rotated[j*512+perm[k]] = latents[j*512+k];
        }
        runner.set_coords(coords);
        const auto& positive = runner.forward(rotated, t, mv.contexts[v].data());
        ++n_fwd;
        const bool need_neg = uncond && !mv.shared_uncond;
        const Floats* negative = nullptr;
        if (need_neg) {
            negative = &runner.forward(rotated, t, uncond);
            ++n_fwd;
        }
        for (size_t j = 0; j < n; ++j) {
            const float w = mv.weights[j][v];
            if (w == 0) continue;
            for (int k = 0; k < 512; ++k) {
                const size_t dst = j*512+k, src = j*512+perm[k];
                float x0 = positive[src];
                if (uncond) {
                    const float u = mv.shared_uncond ? front_uncond[dst] : (*negative)[src];
                    x0 = u + p.guidance_scale * (x0 - u);
                }
                out[dst] += w * std::clamp(x0, p.clamp_min, p.clamp_max);
            }
        }
    }
    runner.set_coords(mv.coords);
}

static void rope_ref(const std::vector<Coord>& coords, int hidden_size, int num_heads,
                     Floats& rcos, Floats& rsin) {
    const int n = (int)coords.size();
    const int hd = hidden_size / num_heads;
    const int half = hd / 2;
    const int fd = half / 3;
    Floats freqs(fd);
    for (int j = 0; j < fd; ++j) freqs[j] = 1.0f / std::pow(10000.0f, (float)j / (float)fd);
    rcos.assign((size_t)n * half, 1.0f);
    rsin.assign((size_t)n * half, 0.0f);
    for (int i = 0; i < n; ++i) {
        int cx = coords[i][0], cy = coords[i][1], cz = coords[i][2];
        for (int pp = 0; pp < 3 * fd; ++pp) {
            float ang = (pp < fd) ? (cx * freqs[pp])
                      : (pp < 2 * fd) ? (cy * freqs[pp - fd])
                      : (cz * freqs[pp - 2 * fd]);
            rcos[(size_t)i * half + pp] = std::cos(ang);
            rsin[(size_t)i * half + pp] = std::sin(ang);
        }
    }
}

static bool same_partition(const D3DWindowPartition& a, const D3DWindowPartition& b) {
    return a.fwd == b.fwd && a.bwd == b.bwd && a.starts == b.starts && a.lens == b.lens;
}

static std::vector<Coord> make_shell_coords(size_t n, int grid) {
    std::vector<Coord> coords;
    coords.reserve(n);
    std::mt19937 rng(12345);
    std::uniform_int_distribution<int> dist(0, grid - 1);
    for (size_t i = 0; i < n; ++i) {
        coords.push_back({dist(rng), dist(rng), dist(rng)});
    }
    return coords;
}

static void coord_cache_and_rope() {
    // 1. Bitwise equivalence for standard Direct3D-V3 dimensions (512/1024/1536) and odd tail.
    for (int grid : {64, 128, 192}) {
        const auto base = make_shell_coords(512, grid);
        D3DRopeTable table;
        table.init(1536, 16, grid);
        Floats rcos_ref, rsin_ref, rcos_new, rsin_new;
        for (int yaw : {0, 90, 180, 270}) {
            std::vector<Coord> rotated(base.size());
            for (size_t i = 0; i < base.size(); ++i) rotated[i] = rotate_coord(base[i], grid, yaw);
            rope_ref(rotated, 1536, 16, rcos_ref, rsin_ref);
            table.fill(rotated, rcos_new, rsin_new);
            CHECK(rcos_new.size() == rcos_ref.size() && rsin_new.size() == rsin_ref.size());
            CHECK(std::memcmp(rcos_new.data(), rcos_ref.data(), rcos_ref.size() * sizeof(float)) == 0);
            CHECK(std::memcmp(rsin_new.data(), rsin_ref.data(), rsin_ref.size() * sizeof(float)) == 0);
        }
    }
    // Non-multiple-of-3 half (hd=16, half=8, fd=2, tail=2) plus negative & >512 fallback coords.
    {
        const std::vector<Coord> edge{{-3, 0, 5}, {600, 17, 511}, {10, -1, 512}, {0, 0, 0}};
        D3DRopeTable table;
        table.init(128, 8, 64);
        Floats rcos_ref, rsin_ref, rcos_new, rsin_new;
        rope_ref(edge, 128, 8, rcos_ref, rsin_ref);
        table.fill(edge, rcos_new, rsin_new);
        CHECK(std::memcmp(rcos_new.data(), rcos_ref.data(), rcos_ref.size() * sizeof(float)) == 0);
        CHECK(std::memcmp(rsin_new.data(), rsin_ref.data(), rsin_ref.size() * sizeof(float)) == 0);
        // Second call reuses existing buffer; tail must still be 1.0 / 0.0.
        table.fill(edge, rcos_new, rsin_new);
        CHECK(std::memcmp(rcos_new.data(), rcos_ref.data(), rcos_ref.size() * sizeof(float)) == 0);
        CHECK(std::memcmp(rsin_new.data(), rsin_ref.data(), rsin_ref.size() * sizeof(float)) == 0);
    }

    // 2. D3DWindowCache: zero extra copies on single-view, exact match across cycling and eviction.
    const auto base = make_shell_coords(256, 64);
    std::vector<std::vector<Coord>> frames(5);
    for (int v = 0; v < 4; ++v) {
        frames[v].resize(base.size());
        for (size_t i = 0; i < base.size(); ++i) frames[v][i] = rotate_coord(base[i], 64, 90 * v);
    }
    frames[4] = make_shell_coords(256, 64);
    for (auto& c : frames[4]) c[0] = (c[0] + 1) % 64; // ensure distinct from view 0

    D3DWindowCache cache;
    D3DWindowPartition w0, w1;
    // Call 1 (constructor / single-view): miss, no cached copies allocated.
    CHECK(cache.select(frames[0], 32, 16, w0, w1));
    CHECK(cache.entries.empty());
    CHECK(same_partition(w0, d3d_window_partition(frames[0], 32, 0)));
    CHECK(same_partition(w1, d3d_window_partition(frames[0], 32, 16)));

    // First sweep over views 1, 2, 3, 0 fills all 4 cache slots.
    int misses = 0, hits = 0;
    for (int step = 0; step < 3; ++step) {
        for (int v : {1, 2, 3, 0}) {
            const bool miss = cache.select(frames[v], 32, 16, w0, w1);
            if (miss) ++misses; else ++hits;
            CHECK(same_partition(w0, d3d_window_partition(frames[v], 32, 0)));
            CHECK(same_partition(w1, d3d_window_partition(frames[v], 32, 16)));
        }
    }
    CHECK(misses == 4 && hits == 8 && cache.entries.size() == 4);

    // Repeating active view hits immediately without swapping.
    CHECK(!cache.select(frames[0], 32, 16, w0, w1));
    CHECK(same_partition(w0, d3d_window_partition(frames[0], 32, 0)));
    CHECK(same_partition(w1, d3d_window_partition(frames[0], 32, 16)));

    // Adding a 5th distinct frame evicts one slot and stays exact for all frames.
    CHECK(cache.select(frames[4], 32, 16, w0, w1));
    CHECK(cache.entries.size() == 4);
    CHECK(same_partition(w0, d3d_window_partition(frames[4], 32, 0)));
    CHECK(same_partition(w1, d3d_window_partition(frames[4], 32, 16)));
    for (int v = 0; v < 5; ++v) {
        cache.select(frames[v], 32, 16, w0, w1);
        CHECK(same_partition(w0, d3d_window_partition(frames[v], 32, 0)));
        CHECK(same_partition(w1, d3d_window_partition(frames[v], 32, 16)));
    }
}

struct BenchStubRunner {
    std::vector<Coord> last_coords;
    Floats pos, neg;
    const Floats& forward(const Floats&, float, const float* ctx) {
        return (*ctx == 0.0f) ? neg : pos;
    }
    void set_coords(const std::vector<Coord>& c) {
        if (!c.empty()) last_coords = {c.front()};
    }
};

static void blend_equivalence() {
    D3DParams p;
    p.resolution = 512;
    p.guidance_scale = 4.0f;
    p.clamp_min = -1.0f;
    p.clamp_max = 1.0f;

    D3DMultiView mv;
    mv.coords = make_shell_coords(16, 64);
    mv.yaw = {0, 90, 180, 270};
    mv.contexts = {{1}, {2}, {3}, {4}};
    mv.weights.resize(mv.coords.size());
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    std::normal_distribution<float> randn(0.0f, 1.0f);
    for (size_t j = 0; j < mv.coords.size(); ++j) {
        if (j == 0) mv.weights[j] = {1.0f, 0.0f, 0.0f, 0.0f};
        else if (j == 1) mv.weights[j] = {0.0f, 1.0f, 0.0f, 0.0f};
        else {
            float s = 0;
            for (int v = 0; v < 4; ++v) { mv.weights[j][v] = u01(rng); s += mv.weights[j][v]; }
            for (int v = 0; v < 4; ++v) mv.weights[j][v] /= s;
        }
    }
    const size_t total = mv.coords.size() * 512;
    Floats latents(total), base_out(total), front_uncond(total);
    BenchStubRunner r_ref, r_new;
    r_ref.pos.resize(total);
    r_ref.neg.resize(total);
    for (size_t k = 0; k < total; ++k) {
        latents[k] = randn(rng);
        base_out[k] = std::clamp(randn(rng), -1.0f, 1.0f);
        front_uncond[k] = randn(rng);
        r_ref.pos[k] = randn(rng);
        r_ref.neg[k] = randn(rng);
    }
    latents[0] = -0.0f;
    base_out[0] = -0.0f;
    r_new.pos = r_ref.pos;
    r_new.neg = r_ref.neg;

    const float zero = 0.0f;
    for (int mode = 0; mode < 3; ++mode) {
        const float* uncond = (mode == 0) ? nullptr : &zero;
        mv.shared_uncond = (mode == 2);
        Floats out_ref = base_out, out_new = base_out;
        int f_ref = 0, f_new = 0;
        blend_views_ref(r_ref, p, mv, latents, 0.5f, uncond, front_uncond, out_ref, f_ref);
        auto scratch = prepare_multiview(p, mv);
        blend_views(r_new, p, mv, scratch, latents, 0.5f, uncond, front_uncond, out_new, f_new);
        CHECK(f_ref == f_new);
        CHECK(std::memcmp(out_ref.data(), out_new.data(), total * sizeof(float)) == 0);
    }
}

static double median_ms(std::vector<double>& v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

static void run_benchmark() {
    const size_t N = 20000;
    const int grid = 64;
    const int steps = 10;
    const int iters = 5;
    D3DParams p;
    p.resolution = 512;
    p.steps = steps;
    p.guidance_scale = 4.0f;
    p.clamp_min = -1.0f;
    p.clamp_max = 1.0f;
    p.hidden_size = 1536;
    p.num_heads = 16;
    p.window_size = 32;
    p.shift_window = 16;

    D3DMultiView mv;
    mv.coords = make_shell_coords(N, grid);
    mv.yaw = {0, 90, 180, 270};
    mv.contexts = {{1}, {2}, {3}, {4}};
    mv.weights.resize(N);
    std::mt19937 rng(42);
    std::normal_distribution<float> randn(0.0f, 1.0f);
    for (size_t j = 0; j < N; ++j) {
        const std::array<float, 3> nrm{randn(rng), randn(rng), randn(rng)};
        mv.weights[j] = d3d_view_weights(nrm, mv.yaw, 8.0f);
    }
    const size_t total = N * 512;
    Floats latents(total), base_out(total), front_uncond(total);
    BenchStubRunner r_ref, r_new;
    r_ref.pos.resize(total);
    r_ref.neg.resize(total);
    for (size_t k = 0; k < total; ++k) {
        latents[k] = randn(rng);
        base_out[k] = std::clamp(randn(rng), -1.0f, 1.0f);
        front_uncond[k] = randn(rng);
        r_ref.pos[k] = randn(rng);
        r_ref.neg[k] = randn(rng);
    }
    r_new.pos = r_ref.pos;
    r_new.neg = r_ref.neg;

    const float zero = 0.0f;
    std::printf("CPU benchmark: N=%zu grid=%d steps=%d views=4 iters=%d\n", N, grid, steps, iters);

    for (bool shared : {false, true}) {
        mv.shared_uncond = shared;
        std::vector<double> t_old, t_new;
        Floats check_old(total), check_new(total);

        for (int it = -1; it < iters; ++it) {
            Floats out = base_out;
            int nf = 0;
            const auto a0 = std::chrono::steady_clock::now();
            for (int s = 0; s < steps; ++s) {
                blend_views_ref(r_ref, p, mv, latents, float(s) / steps, &zero, front_uncond, out, nf);
            }
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a0).count();
            if (it == 0) check_old = out;
            if (it >= 0) t_old.push_back(ms);
        }

        for (int it = -1; it < iters; ++it) {
            Floats out = base_out;
            int nf = 0;
            const auto b0 = std::chrono::steady_clock::now();
            auto scratch = prepare_multiview(p, mv);
            for (int s = 0; s < steps; ++s) {
                blend_views(r_new, p, mv, scratch, latents, float(s) / steps, &zero, front_uncond, out, nf);
            }
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - b0).count();
            if (it == 0) check_new = out;
            if (it >= 0) t_new.push_back(ms);
        }

        CHECK(std::memcmp(check_old.data(), check_new.data(), total * sizeof(float)) == 0);
        const double mo = median_ms(t_old), mn = median_ms(t_new);
        std::printf("  blend_views (shared_uncond=%d): old=%.2f ms (min=%.2f max=%.2f)  new=%.2f ms (min=%.2f max=%.2f)  speedup=%.2fx\n",
                    (int)shared, mo, t_old.front(), t_old.back(), mn, t_new.front(), t_new.back(), mo / mn);
    }

    // Benchmark set_coords work (window partition x2 + RoPE table fill) across 1 initial + 4*steps view switches.
    std::vector<std::vector<Coord>> view_coords(4);
    for (int v = 0; v < 4; ++v) {
        view_coords[v].resize(N);
        for (size_t j = 0; j < N; ++j) view_coords[v][j] = rotate_coord(mv.coords[j], grid, mv.yaw[v]);
    }
    std::vector<double> sc_old, sc_new;
    D3DWindowPartition ref_w0, ref_w1, new_w0, new_w1;
    Floats ref_cos, ref_sin, new_cos, new_sin;
    for (int it = -1; it < iters; ++it) {
        const auto a0 = std::chrono::steady_clock::now();
        ref_w0 = d3d_window_partition(view_coords[0], p.window_size, 0);
        ref_w1 = d3d_window_partition(view_coords[0], p.window_size, p.shift_window);
        rope_ref(view_coords[0], p.hidden_size, p.num_heads, ref_cos, ref_sin);
        for (int s = 0; s < steps; ++s) {
            for (int v : {1, 2, 3, 0}) {
                ref_w0 = d3d_window_partition(view_coords[v], p.window_size, 0);
                ref_w1 = d3d_window_partition(view_coords[v], p.window_size, p.shift_window);
                rope_ref(view_coords[v], p.hidden_size, p.num_heads, ref_cos, ref_sin);
            }
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a0).count();
        if (it >= 0) sc_old.push_back(ms);
    }
    for (int it = -1; it < iters; ++it) {
        D3DWindowCache cache;
        D3DRopeTable rope;
        const auto b0 = std::chrono::steady_clock::now();
        cache.select(view_coords[0], p.window_size, p.shift_window, new_w0, new_w1);
        rope.init(p.hidden_size, p.num_heads, grid);
        rope.fill(view_coords[0], new_cos, new_sin);
        for (int s = 0; s < steps; ++s) {
            for (int v : {1, 2, 3, 0}) {
                cache.select(view_coords[v], p.window_size, p.shift_window, new_w0, new_w1);
                rope.fill(view_coords[v], new_cos, new_sin);
            }
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - b0).count();
        if (it >= 0) sc_new.push_back(ms);
    }
    CHECK(same_partition(ref_w0, new_w0) && same_partition(ref_w1, new_w1));
    CHECK(std::memcmp(ref_cos.data(), new_cos.data(), ref_cos.size() * sizeof(float)) == 0);
    CHECK(std::memcmp(ref_sin.data(), new_sin.data(), ref_sin.size() * sizeof(float)) == 0);
    const double so = median_ms(sc_old), sn = median_ms(sc_new);
    std::printf("  set_coords_cpu (41 calls):      old=%.2f ms (min=%.2f max=%.2f)  new=%.2f ms (min=%.2f max=%.2f)  speedup=%.2fx\n",
                so, sc_old.front(), sc_old.back(), sn, sc_new.front(), sc_new.back(), so / sn);

    const size_t scratch_bytes = 3 * (N * sizeof(Coord) + 2 * 512 * sizeof(int)) + total * sizeof(float);
    const size_t win_cache_bytes = 4 * (N * sizeof(Coord) + 4 * N * sizeof(int32_t));
    const size_t rope_lut_bytes = 2 * (size_t)grid * (size_t)(p.hidden_size / p.num_heads / 6) * sizeof(float);
    std::printf("  extra memory (N=%zu): coords+perms=%.2f MB (rotated=%.2f MB reused), win_cache=%.2f MB (0 on single-view), rope_lut=%.1f KB\n",
                N,
                (double)(3 * (N * sizeof(Coord) + 2 * 512 * sizeof(int))) / (1024.0 * 1024.0),
                (double)(total * sizeof(float)) / (1024.0 * 1024.0),
                (double)win_cache_bytes / (1024.0 * 1024.0),
                (double)rope_lut_bytes / 1024.0);
    (void)scratch_bytes;
}

int main(int argc, char** argv) {
    rotations();
    weights();
    arguments();
    coord_cache_and_rope();
    blend_equivalence();
    trajectory(10,"all",68);
    trajectory(10,"all",47,true);
    trajectory(15,nullptr,27);
    trajectory(15,"last",30);
    trajectory(15,"mid",33);
    trajectory(12,"mid",27);
    trajectory(15,"mid",30,true);
    trajectory(15,"8,10,12",45);
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
        run_benchmark();
    }
    std::puts("PASS");
}
