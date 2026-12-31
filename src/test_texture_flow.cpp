#include "texture_flow.h"
#include "mesh_io.h"
#include "uv_bake.h"
#include "trellis_model.h"
#include "dinov3.h"
#include "preprocess.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <stdexcept>

using namespace trellis;
using Coord = std::array<int,3>;
using Floats = std::vector<float>;
#define CHECK(x) do { if (!(x)) throw std::runtime_error(#x); } while (0)
static const std::vector<ViewSpec> cameras{{"front",0},{"right",90},{"back",180},{"left",270}};

static std::vector<Coord> parents(const DualGrid& dg) {
    std::vector<Coord> coords;
    for (auto c : dg.coords) coords.push_back({c[0]/16, c[1]/16, c[2]/16});
    std::sort(coords.begin(), coords.end());
    coords.erase(std::unique(coords.begin(), coords.end()), coords.end());
    return coords;
}

static void check_weights(const Floats& w, size_t N) {
    CHECK(w.size() == 4*N);
    for (size_t n = 0; n < N; ++n) {
        float total = 0;
        for (size_t v = 0; v < 4; ++v) {
            CHECK(w[v*N+n] >= 0 && w[v*N+n] <= 1);
            total += w[v*N+n];
        }
        CHECK(std::abs(total-1) < 1e-5f);
    }
    for (double mean : mean_view_weights(w, 4)) CHECK(mean > 0);
}

static void geometry() {
    // Closed outer shell and a second fully occluded shell.
    Mesh mesh;
    for (float r : {.47f, .16f}) {
        int base = mesh.V();
        for (int i = 0; i < 8; ++i)
            mesh.verts.insert(mesh.verts.end(), {i&1 ? r : -r, i&2 ? r : -r, i&4 ? r : -r});
        for (int f : {0,2,1,1,2,3, 4,5,6,6,5,7, 0,1,4,4,1,5, 2,6,3,3,6,7,
                      0,4,2,2,4,6, 1,3,5,5,3,7}) mesh.faces.push_back(base+f);
    }
    SurfaceVisibility vis;
    auto voxelize = [&](SurfaceVisibility* out) {
        return mesh_to_flexible_dual_grid(mesh.verts.data(), mesh.V(), mesh.faces.data(),
                                         mesh.F(), 96, false, 1, .2f, .01f, out);
    };
    auto dg = voxelize(&vis), baseline = voxelize(nullptr);
    CHECK(dg.coords == baseline.coords && dg.intersected == baseline.intersected && dg.dual == baseline.dual);
    auto coords = parents(dg);
    std::reverse(coords.begin(), coords.end()); // indexing must follow the actual token order
    auto w = texture_view_weights(dg, vis, coords, cameras);
    const size_t N = coords.size();
    check_weights(w, N);
    auto at = [&](Coord c) {
        auto it = std::find(coords.begin(), coords.end(), c);
        CHECK(it != coords.end());
        return (size_t)(it - coords.begin());
    };
    CHECK(w[at({2,0,2})] == 1 && w[N+at({5,2,2})] == 1);
    CHECK(w[2*N+at({2,5,2})] == 1 && w[3*N+at({0,2,2})] == 1);
    CHECK(w[at({2,3,2})] == 1); // inner back face cannot see the rear camera
    CHECK(std::abs(w[at({5,0,2})] - .5f) < .01f);
    const auto pair = texture_view_weights(dg, vis, coords, {cameras[0], cameras[2]});
    CHECK(pair[N+at({2,5,2})] == 1 && pair[at({5,2,2})] == 1);
    // Reduce right-facing confidence on the shared corner without changing depth.
    for (auto& h : vis.hits[1]) h.cosine2 *= .25f;
    const auto tilted = texture_view_weights(dg, vis, coords, cameras);
    CHECK(tilted[at({5,0,2})] > .85f);
    std::reverse(mesh.faces.begin(), mesh.faces.end());
    auto reversed = voxelize(&vis);
    CHECK(texture_view_weights(reversed, vis, coords, cameras) == w);
}

static void sampler() {
    SamplerParams sp;
    sp.steps = 4;
    sp.guidance_strength = 1;
    sp.rescale_t = 3;
    std::vector<Floats> c{{1},{2},{3},{4}};
    Floats x(4*32, .25f), w(16), front(16);
    for (int i = 0; i < 4; ++i) w[i*4+i] = front[i] = 1;
    int calls = 0;
    Floats state;
    auto run = [&](const std::vector<Floats>& inputs, const Floats& weights) {
        calls = 0;
        FlowFwd f = [&](const Floats& sample, float t, const FlowCond& cond) {
            const float times[] = {1000,900,750,500};
            CHECK(calls < 4*(int)inputs.size() && t == times[calls/inputs.size()]);
            CHECK(cond.cond == inputs[calls%inputs.size()].data());
            if (calls%inputs.size() == 0) state = sample;
            CHECK(state == sample);
            ++calls;
            Floats y = sample;
            for (float& value : y) value = value*.5f + cond.cond[0];
            return y;
        };
        auto result = sample_mesh_texture(f, x, inputs, weights, sp);
        CHECK(calls == 4*(int)inputs.size());
        return result;
    };
    CHECK(run({c[0]}, {}) == run(c, front));
    auto a = run(c, w);
    c[2][0] = 7;
    auto b = run(c, w);
    for (size_t i = 0; i < x.size(); ++i) CHECK((a[i] != b[i]) == (i/32 == 2));
}

// Optional CPU smoke with real checkpoints, tiny DINO contexts and synthetic shape channels.
static void smoke(const std::string& models, const std::string& images) {
    auto dino = Model::load(models + "/dinov3.gguf", -1);
    std::vector<Floats> conditions;
    for (const auto& view : cameras) {
        int side = 0;
        auto rgba = threshold_cutout(images + "/" + view.image + ".png", side);
        CHECK(!rgba.empty());
        conditions.push_back(dinov3_encode(dino, normalize_cutout(rgba, side, 32), 32));
        CHECK(conditions.back().size() == 9*1024);
    }
    dino.free();
    auto model = Model::load(models + "/tex_flow_1024.gguf", -1);
    DiTParams p;
    p.in_ch = 64; p.out_ch = 32; p.cache_cross_kv = false;
    std::vector<Coord> coords{{32,4,32},{59,32,32},{32,59,32},{4,32,32}};
    std::unique_ptr<DitRunner> runner(make_sparse_runner(model, p, coords, 9));
    Floats first_back;
    FlowFwd f = [&](const Floats& x, float t, const FlowCond& c) {
        Floats input(64*coords.size());
        for (size_t i = 0; i < coords.size(); ++i)
            std::copy_n(x.data()+32*i, 32, input.data()+64*i);
        auto y = runner->forward(input, t, c);
        for (auto v : y) CHECK(std::isfinite(v));
        if (t == 1000 && c.cond == conditions[2].data()) first_back = y;
        return y;
    };
    SamplerParams sp;
    sp.steps = 4; sp.guidance_strength = 1; sp.rescale_t = 3;
    Floats w(16);
    for (int i = 0; i < 4; ++i) w[5*i] = 1;
    auto out = sample_mesh_texture(f, Floats(128, .125f), conditions, w, sp);
    CHECK(out.size() == 128 && out[0] != out[32]);
    const auto original = first_back;
    conditions[2] = conditions[0];
    auto changed = sample_mesh_texture(f, Floats(128, .125f), conditions, w, sp);
    CHECK(!original.empty() && original != first_back && changed != out);
    for (size_t n = 0; n < coords.size(); ++n) {
        float delta = 0;
        for (size_t k = n*32; k < n*32+32; ++k) delta += std::abs(changed[k]-out[k]);
        std::printf("back substitution: token %zu final latent MAE %g\n", n, delta/32);
    }
    runner.reset();
    model.free();
}

int main(int argc, char** argv) {
    geometry();
    sampler();
    if (argc == 3) smoke(argv[1], argv[2]);
    if (argc == 2) {
        Mesh mesh;
        MeshNorm transform;
        std::string error;
        CHECK(load_mesh(argv[1], mesh, error) && normalize_mesh_trellis(mesh, transform));
        weld_vertices(mesh.verts, mesh.faces, nullptr, 1e-6f);
        drop_small_components(mesh.verts, mesh.faces, .005f);
        fill_holes(mesh.verts, mesh.faces, .03f);
        SurfaceVisibility vis;
        auto dg = mesh_to_flexible_dual_grid(mesh.verts.data(), mesh.V(), mesh.faces.data(),
                                             mesh.F(), 1024, true, 1, .2f, .01f, &vis);
        auto coords = parents(dg);
        check_weights(texture_view_weights(dg, vis, coords, cameras), coords.size());
    }
    puts("PASS");
}
