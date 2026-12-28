// CPU regression for Direct3D attention graph shortcuts. No model files needed.
#include "direct3d_attn.h"
#include "ggml-cpu.h"
#include <cmath>
#include <initializer_list>
#include <cstdio>

static void fill(ggml_tensor* x, float phase) {
    for (int i = 0; i < ggml_nelements(x); ++i)
        ggml_get_data_f32(x)[i] = std::sin(i * 0.173f + phase);
}

static bool compare(ggml_context* c, ggml_tensor* a, ggml_tensor* b) {
    if (!ggml_are_same_shape(a, b)) return false;
    auto* g = ggml_new_graph(c);
    ggml_build_forward_expand(g, a);
    ggml_build_forward_expand(g, b);
    if (ggml_graph_compute_with_ctx(c, g, 2) != GGML_STATUS_SUCCESS) return false;
    for (int i = 0; i < ggml_nelements(a); ++i) {
        if (!(std::fabs(ggml_get_data_f32(a)[i] - ggml_get_data_f32(b)[i]) <= 1e-5f))
            return false;
    }
    return true;
}

static bool window_test(int n) {
    auto* c = ggml_init({ 64u << 20, nullptr, false });
    constexpr int hd = 96, heads = 8;
    const float scale = 1.f / std::sqrt(float(hd));
    auto* q = ggml_new_tensor_3d(c, GGML_TYPE_F32, hd, n, heads);
    auto* k = ggml_dup_tensor(c, q);
    auto* v = ggml_dup_tensor(c, q);
    fill(q, 0); fill(k, 1); fill(v, 2);
    auto* probs = ggml_soft_max_ext(c, ggml_mul_mat(c, k, q), nullptr, scale, 0.f);
    auto* vt = ggml_cont(c, ggml_permute(c, v, 1, 0, 2, 3));
    auto* ref = ggml_cont(c, ggml_permute(c, ggml_mul_mat(c, vt, probs), 0, 2, 1, 3));
    auto* got = trellis::d3d_detail::small_window(c, q, k, v, scale);
    bool ok = compare(c, ggml_reshape_2d(c, ref, hd * heads, n), got);
    ggml_free(c);
    return ok;
}

int main() {
    for (int n : { 1, 7, 31, 33, 54, 96, 105, 109, 140, 149, 255 }) {
        if (!window_test(n)) {
            std::fprintf(stderr, "window length %d failed\n", n);
            return 1;
        }
    }
    std::puts("PASS");
}
