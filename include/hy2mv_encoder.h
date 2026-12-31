// Hunyuan3D-2mv DinoImageEncoderMV (DINOv2-giant SwiGLU + MVImageProcessorV2
// preprocessing + sinusoidal view embeddings, native GGML).
#pragma once

#include "multiview.h"

#include <string>
#include <utility>
#include <vector>

namespace trellis {

struct Model;

struct HY2MVEncoderConfig {
    int   hidden_size       = 1536;
    int   mlp_hidden_dim    = 4096;   // SwiGLU inner dim (weights_in outputs 2 * 4096 = 8192)
    int   num_heads         = 24;
    int   num_hidden_layers = 40;
    int   patch_size        = 14;
    int   image_size        = 518;    // 37 x 37 = 1369 patches + 1 CLS = 1370 tokens
    int   proc_size         = 512;    // MVImageProcessorV2 intermediate resize
    float border_ratio      = 0.15f;  // MVImageProcessorV2 border_ratio
    float layer_norm_eps    = 1e-6f;
    bool  use_cls_token     = true;
    int   view_num          = 4;
    // Optional limit (<0 means all num_hidden_layers); for lightweight CPU tests only.
    int   max_layers        = -1;
};

// Parse HY2MVEncoderConfig from GGUF `hy2mv.component_config_json` / `hy2mv.config_json`.
HY2MVEncoderConfig hy2mv_parse_encoder_config(const Model& model);

// Map TRELLIS ViewSpec azimuth (0=front, 90=right, 180=back, 270=left; el=0)
// to HY2MV MVImageProcessorV2 view index (0=front, 1=left, 2=back, 3=right).
// Throws std::invalid_argument on unsupported azimuth or non-zero elevation.
int hy2mv_view_index(const ViewSpec& view);

// Validate and sort views into HY2MV canonical order (front=0, left=1, back=2, right=3).
// Rejects empty list, >4 views, unsupported angles, and duplicate view slots.
std::vector<std::pair<int, ViewSpec>> hy2mv_order_views(const std::vector<ViewSpec>& views);

// 1D sinusoidal view embeddings matching DinoImageEncoderMV:
//   get_1d_sincos_pos_embed_from_grid(hidden_size, [0..view_num-1]) in [sin, cos] order.
// Returns [view_num * hidden_size] row-major (view_idx * hidden_size + d).
std::vector<float> hy2mv_view_embeddings(int hidden_size = 1536, int view_num = 4);

// Load an RGBA/RGB image, recenter onto a white canvas leaving `border_ratio` margin,
// resize to `proc_size` (bicubic), resize to `image_size` (bilinear), and apply ImageNet
// normalization. Returns CHW float32 [3 * image_size * image_size].
std::vector<float> hy2mv_preprocess_image(
    const std::string& path,
    int proc_size = 512,
    int image_size = 518,
    float border_ratio = 0.15f,
    const ViewCanvas* canvas = nullptr);

// Encode a single preprocessed CHW [3 * S * S] image (S divisible by patch_size;
// S == cfg.image_size for full inference, smaller S slices position_embeddings for tests).
// Returns [n_tokens * hidden_size] contiguous token-major (without view embedding).
std::vector<float> hy2mv_encode_chw(
    const Model& model,
    const std::vector<float>& chw,
    int image_size,
    const HY2MVEncoderConfig* cfg = nullptr);

// Full multi-view conditioning contract for `trellis::hy2mv_sample`.
// Validates/orders views (front, left, back, right), preprocesses each image, encodes
// with DINOv2-giant, adds sinusoidal view embeddings, and concatenates token-major:
//   output size = views.size() * 1370 * 1536.
std::vector<float> hy2mv_encode(
    const Model& model,
    const std::vector<ViewSpec>& views);

} // namespace trellis
