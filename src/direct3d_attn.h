#pragma once

#include "ggml.h"
#include "direct3d_dit.h"
#include "trellis_model.h"

namespace trellis::d3d_detail {

struct PadMaskCache;

bool zero_context(const float* cond, size_t count);
bool can_skip_cross(const Model& m, const std::string& block, bool is_zero_cond);

ggml_tensor* cross_residual(ggml_context* c, const Model& m, const std::string& block,
                            ggml_tensor* h, ggml_tensor* cond, int64_t Lc, const D3DParams& p,
                            ggml_tensor* cached_k, ggml_tensor* cached_v, PadMaskCache* masks);

// Only the small, exact SDPA windows use strided batched GEMM with FA enabled.
// The batch is heads, not windows. Align the local matrix dimensions for rocBLAS
// on gfx1031 without changing the spatial partition or global patch count.
inline int64_t window_pad(int64_t len) {
    return len < 256 ? (64 - len % 64) % 64 : 0;
}

inline ggml_tensor* small_window(ggml_context* c, ggml_tensor* q, ggml_tensor* k,
                                 ggml_tensor* v, float scale) {
    const int64_t hd = q->ne[0], len = q->ne[1], nh = q->ne[2];
    const int pad = (int)window_pad(len);
    auto padded = [&](ggml_tensor* x) { return ggml_pad(c, x, 0, pad, 0, 0); };
    auto crop = [&](ggml_tensor* x, int64_t width) {
        return ggml_cont(c, ggml_view_3d(c, x, width, len, nh, x->nb[1], x->nb[2], 0));
    };
    // Remove dummy keys before softmax, then zero-pad probabilities.
    // No finite mask sentinel or padded query can affect a real token.
    auto* logits = crop(ggml_mul_mat(c, padded(k), padded(q)), len);
    auto* probs = ggml_soft_max_ext(c, logits, nullptr, scale, 0.0f);
    auto* vt = ggml_cont(c, ggml_permute(c, padded(v), 1, 0, 2, 3));
    auto* out = crop(ggml_mul_mat(c, vt, ggml_pad(c, probs, pad, pad, 0, 0)), hd);
    return ggml_reshape_2d(c, ggml_cont(c, ggml_permute(c, out, 0, 2, 1, 3)), hd * nh, len);
}

} // namespace trellis::d3d_detail
