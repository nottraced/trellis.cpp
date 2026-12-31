// CPU-only regression for selective Direct3D-V3 multi-view. No model files.
#include "direct3d_geom.h"
#include "direct3d_sampler.h"
#include "trellis_args.h"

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
    TrellisParams paint, invalid_paint, invalid_power;
    CHECK(cli({"test","f","--texture-mesh","m","--view","b:180","--mv-texture","project"},paint));
    CHECK(!cli({"test","f","--texture-mesh","m","--view","b:180"},invalid_paint));
    CHECK(!cli({"test","f","--mv-texture-power","2"},invalid_power));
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

int main() {
    rotations();
    weights();
    arguments();
    trajectory(10,"all",68);
    trajectory(10,"all",47,true);
    trajectory(15,nullptr,27);
    trajectory(15,"last",30);
    trajectory(15,"mid",33);
    trajectory(12,"mid",27);
    trajectory(15,"mid",30,true);
    trajectory(15,"8,10,12",45);
    std::puts("PASS");
}
