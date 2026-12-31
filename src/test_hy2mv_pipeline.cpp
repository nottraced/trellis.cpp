// End-to-end lightweight CPU smoke test across ALL THREE real HY2MV GGUFs
// (sequentially loaded and freed) plus Y-up <-> GLB axis roundtrip verification.
//
// NOTE: Uses reduced token/layer/resolution settings strictly to validate pipeline
// wiring, memory hygiene, finiteness, and coordinate conventions within 5.8 GB RAM.
// It does NOT represent full-resolution geometry quality.
//
// Usage:
//   trellis-test-hy2mv-pipeline <models_hy2mv_dir> <views_dir> [gpu=-1]
#include "hy2mv_pipeline.h"
#include "mesh_glb.h"
#include "mesh_io.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <models_hy2mv_dir> <views_dir> [gpu=-1]\n", argv[0]);
        return 1;
    }
    const std::string models_dir = argv[1];
    const std::string views_dir = argv[2];
    const int gpu = argc > 3 ? std::atoi(argv[3]) : -1;

    // 1. Verify Y-up -> TRELLIS Z-up -> write_glb -> load_mesh preserves exact Y-up axes.
    trellis::Mesh tri;
    tri.verts = {
        0.1f,  0.2f,  0.3f,
       -0.4f,  0.5f, -0.2f,
        0.6f, -0.1f,  0.4f,
    };
    tri.faces = { 0, 1, 2 };
    const trellis::Mesh zup = trellis::hy2mv_yup_to_trellis_zup(tri);
    const std::string tmp_glb = "/tmp/hy2mv_axis_roundtrip.glb";
    if (!trellis::write_glb(tmp_glb.c_str(), zup.verts.data(), zup.V(), zup.faces.data(), zup.F())) {
        std::fprintf(stderr, "FAIL: write_glb failed\n");
        return 1;
    }
    trellis::Mesh loaded;
    std::string err;
    if (!trellis::load_mesh(tmp_glb, loaded, err)) {
        std::fprintf(stderr, "FAIL: load_mesh failed: %s\n", err.c_str());
        return 1;
    }
    std::remove(tmp_glb.c_str());
    double max_axis_err = 0.0;
    for (size_t i = 0; i < tri.verts.size(); ++i) {
        max_axis_err = std::max(max_axis_err, std::fabs((double)tri.verts[i] - (double)loaded.verts[i]));
    }
    std::printf("axis roundtrip (direct Y-up vs GLB): max|d|=%.3e  %s\n",
                max_axis_err, max_axis_err < 1e-6 ? "OK" : "FAIL");
    if (max_axis_err >= 1e-6) return 1;

    // 2. Run tiny sequential 3-GGUF smoke (encoder -> DiT -> ShapeVAE).
    const std::vector<trellis::ViewSpec> views = {
        { views_dir + "/front.png", 0.0f, 0.0f },
        { views_dir + "/right.png", 90.0f, 0.0f },
        { views_dir + "/back.png", 180.0f, 0.0f },
        { views_dir + "/left.png", 270.0f, 0.0f },
    };
    trellis::HY2MVPipelineParams p;
    p.models_dir = models_dir;
    p.gpu = gpu;
    p.steps = 2;
    p.guidance = 5.0f;
    p.seed = 42;
    p.octree_resolution = 8;
    p.min_resolution = 8;
    p.num_chunks = 1024;
    p.bounds = 1.01f;
    p.hierarchical = false;
    // Tiny test-only dimensions so all 3 GGUFs run end-to-end on CPU in seconds.
    p.test_enc_grid = 2;     // 2x2 + 1 = 5 tokens/view (20 total)
    p.test_enc_layers = 1;
    p.test_n_lat = 4;
    p.test_dit_double = 1;
    p.test_dit_single = 1;
    p.test_vae_layers = 1;

    // Reduced random/truncated weights may produce an empty isosurface at res=8;
    // what matters for this smoke test is clean sequential load/compute/free and finite vertices.
    const trellis::Mesh mesh = trellis::hy2mv_run_stage1(p, views);
    for (float v : mesh.verts) {
        if (!std::isfinite(v)) {
            std::fprintf(stderr, "FAIL: non-finite vertex in smoke mesh\n");
            return 1;
        }
    }
    std::printf("3-GGUF CPU smoke OK: V=%d F=%d (finite, sequential load/free)\n", mesh.V(), mesh.F());
    return 0;
}
