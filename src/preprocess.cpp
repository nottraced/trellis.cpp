#include "preprocess.h"
#include "birefnet.h"
#include "trellis_model.h"
#include <cstdio>
#include <cmath>
#include <memory>
#include <vector>
#include <algorithm>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_RESIZE_IMPLEMENTATION
#include "stb_image_resize.h"

namespace trellis {

// Pillow-style Lanczos-3. Filter one axis and transpose, so both passes use
// the same pixel centers, edge renormalization and 8-bit intermediate rounding.
static std::vector<unsigned char> lanczos_axis(const unsigned char* src, int width, int height,
                                              int channels, int target) {
    constexpr double pi = 3.14159265358979323846;
    constexpr int unit = 1 << 22;
    const double ratio = double(width) / target, scale = std::max(1.0, ratio);
    std::vector<unsigned char> out((size_t)target * height * channels);
    std::vector<double> kernel;
    std::vector<int> weights;
    for (int x = 0; x < target; ++x) {
        const double center = (x + .5) * ratio;
        const int lo = std::max(0, int(center - 3 * scale + .5));
        const int hi = std::min(width, int(center + 3 * scale + .5));
        kernel.resize(hi - lo);
        weights.resize(hi - lo);
        double sum = 0;
        for (int k = lo; k < hi; ++k) {
            const double a = pi * ((k + .5 - center) / scale);
            const double w = (a == 0) ? 1 : (std::sin(a) / a) * (std::sin(a / 3) / (a / 3));
            sum += kernel[k - lo] = w;
        }
        for (int k = 0; k < hi - lo; ++k)
            weights[k] = (int)std::lround(kernel[k] / sum * unit);
        for (int y = 0; y < height; ++y) {
            const auto* row = src + ((size_t)y * width + lo) * channels;
            auto* dst = out.data() + ((size_t)x * height + y) * channels;
            for (int c = 0; c < channels; ++c) {
                int v = unit / 2;
                for (int k = 0; k < hi - lo; ++k) v += row[k * channels + c] * weights[k];
                dst[c] = (unsigned char)std::clamp(v / unit, 0, 255);
            }
        }
    }
    return out;
}

static std::vector<unsigned char> lanczos(const unsigned char* src, int w, int h,
                                          int channels, int out_w, int out_h) {
    const auto tmp = lanczos_axis(src, w, h, channels, out_w);
    return lanczos_axis(tmp.data(), h, out_w, channels, out_h);
}

// Before the crop, Pillow filters straight RGBA in premultiplied space, then
// converts back. Reuse the larger input allocation for the reduced image.
static void cap_reference_size(unsigned char* img, int& w, int& h, bool use_alpha) {
    if (std::max(w, h) <= 1024) return;
    const double scale = 1024.0 / std::max(w, h);
    const int nw = std::max(1, int(w * scale)), nh = std::max(1, int(h * scale));
    if (use_alpha) {
        for (size_t i = 0; i < (size_t)w * h * 4; i += 4)
            for (int c = 0; c < 3; ++c) img[i+c] = (img[i+c] * img[i+3] + 127) / 255;
    }
    auto scaled = lanczos(img, w, h, 4, nw, nh);
    if (use_alpha) {
        for (size_t i = 0; i < scaled.size(); i += 4) {
            const int a = scaled[i+3];
            if (a > 0 && a < 255)
                for (int c = 0; c < 3; ++c) scaled[i+c] = std::min(255, scaled[i+c] * 255 / a);
        }
    }
    std::copy(scaled.begin(), scaled.end(), img);
    w = nw;
    h = nh;
}

std::vector<float> normalize_cutout(const std::vector<unsigned char>& rgb, int sz, int S, bool reference) {
    const size_t pixels = (size_t)sz * sz;
    const int channels = rgb.size() == pixels * 4 ? 4 : 3;
    if (sz <= 0 || S <= 0 || rgb.size() != pixels * channels) return {};
    std::vector<unsigned char> rs;
    if (reference) {
        // RGB has already been composited over black by alpha_to_cutout.
        rs = lanczos(rgb.data(), sz, sz, channels, S, S);
    } else {
        rs.resize((size_t)S*S*channels);
        stbir_resize_uint8(rgb.data(), sz, sz, 0, rs.data(), S, S, 0, channels);
    }
    const float mean[3] = {0.485f,0.456f,0.406f}, std[3] = {0.229f,0.224f,0.225f};
    std::vector<float> out((size_t)3*S*S);
    for (int c = 0; c < 3; ++c) for (int y = 0; y < S; ++y) for (int x = 0; x < S; ++x) {
        float v = rs[((size_t)y*S + x)*channels + c] / 255.0f;
        out[((size_t)c*S + y)*S + x] = (v - mean[c]) / std[c];
    }
    return out;
}

std::vector<float> cutout_to_chw01(const std::vector<unsigned char>& rgb, int sz, int S) {
    const size_t pixels = (size_t)sz * sz;
    const int channels = rgb.size() == pixels * 4 ? 4 : 3;
    if (sz <= 0 || S <= 0 || rgb.size() != pixels * channels) return {};
    std::vector<unsigned char> rs((size_t)S*S*channels);
    stbir_resize_uint8(rgb.data(), sz, sz, 0, rs.data(), S, S, 0, channels);
    std::vector<float> out((size_t)3*S*S);
    for (int c = 0; c < 3; ++c) for (int y = 0; y < S; ++y) for (int x = 0; x < S; ++x)
        out[((size_t)c*S + y)*S + x] = rs[((size_t)y*S + x)*channels + c] / 255.0f;
    return out;
}

std::vector<float> normalize_cutout_direct3d(const std::vector<unsigned char>& rgba, int sz, int S) {
    const size_t pixels = (size_t)sz * sz;
    const int ch = rgba.size() == pixels * 4 ? 4 : 3;
    if (sz <= 0 || S <= 0 || rgba.size() != pixels * ch) return {};

    // Tight crop to alpha > 0 foreground bbox (if foreground >= 0.1% of image).
    int xmin = sz, ymin = sz, xmax = -1, ymax = -1;
    size_t fg_cnt = 0;
    if (ch == 4) {
        for (int y = 0; y < sz; ++y)
            for (int x = 0; x < sz; ++x) {
                if (rgba[((size_t)y * sz + x) * 4 + 3] > 0) {
                    ++fg_cnt;
                    xmin = std::min(xmin, x); ymin = std::min(ymin, y);
                    xmax = std::max(xmax, x); ymax = std::max(ymax, y);
                }
            }
    }
    if (ch != 4 || (double)fg_cnt / (double)pixels < 0.001 || xmax < xmin) {
        xmin = 0; ymin = 0; xmax = sz - 1; ymax = sz - 1;
    }
    const int cw = xmax - xmin + 1;
    const int ch_h = ymax - ymin + 1;
    const int side = std::max(cw, ch_h);
    const int left = (side - cw) / 2;
    const int top  = (side - ch_h) / 2;

    // Pad to square with white (255), composite premultiplied foreground over gray (127),
    // and swap R<->B to match Direct3D-V3's prepare_image().
    std::vector<unsigned char> sq((size_t)side * side * 3, 255);
    for (int y = 0; y < ch_h; ++y) {
        for (int x = 0; x < cw; ++x) {
            const size_t src = ((size_t)(ymin + y) * sz + (xmin + x)) * ch;
            const size_t dst = ((size_t)(top + y) * side + (left + x)) * 3;
            float a = (ch == 4) ? (rgba[src + 3] / 255.0f) : 1.0f;
            float bg = 127.0f * (1.0f - a);
            // Input cutout RGB is already premultiplied by alpha.
            float r = std::clamp(bg + (float)rgba[src + 0], 0.0f, 255.0f);
            float g = std::clamp(bg + (float)rgba[src + 1], 0.0f, 255.0f);
            float b = std::clamp(bg + (float)rgba[src + 2], 0.0f, 255.0f);
            // BGR order
            sq[dst + 0] = (unsigned char)b;
            sq[dst + 1] = (unsigned char)g;
            sq[dst + 2] = (unsigned char)r;
        }
    }

    std::vector<unsigned char> rs((size_t)S * S * 3);
    stbir_resize_uint8(sq.data(), side, side, 0, rs.data(), S, S, 0, 3);
    const float mean[3] = { 0.485f, 0.456f, 0.406f };
    const float stdv[3] = { 0.229f, 0.224f, 0.225f };
    std::vector<float> out((size_t)3 * S * S);
    for (int c = 0; c < 3; ++c)
        for (int y = 0; y < S; ++y)
            for (int x = 0; x < S; ++x) {
                float v = rs[((size_t)y * S + x) * 3 + c] / 255.0f;
                out[((size_t)c * S + y) * S + x] = (v - mean[c]) / stdv[c];
            }
    return out;
}

// alpha [W*H] (>0.8 = foreground) -> bbox crop + premultiplied square RGBA uint8.
static std::vector<unsigned char> alpha_to_cutout(const unsigned char* rgba, int W, int H,
                                                  const std::vector<float>& alpha, int& sz, bool reference) {
    int xmin = W, ymin = H, xmax = -1, ymax = -1;
    for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x)
        if (alpha[(size_t)y*W + x] > 0.8f) { xmin=std::min(xmin,x); ymin=std::min(ymin,y); xmax=std::max(xmax,x); ymax=std::max(ymax,y); }
    if (xmax < 0) { xmin=0; ymin=0; xmax=W-1; ymax=H-1; }
    const int radius = std::max(xmax-xmin, ymax-ymin) / 2;
    const int half = reference ? std::max(1, radius) : (int)((radius + 1) * 1.10f);
    // PIL.Image.crop rounds the half-integer box endpoints to the nearest even
    // integer. Compute the left/top edges directly to preserve that convention.
    auto origin = [=](int a, int b) {
        const int start = (a + b) / 2 - half;
        return start + int(reference && (a+b)%2 && start%2);
    };
    const int left = origin(xmin, xmax), top = origin(ymin, ymax);
    sz = 2*half;
    std::vector<unsigned char> crop((size_t)sz*sz*4, 0);
    for (int y = 0; y < sz; ++y) for (int x = 0; x < sz; ++x) {
        int sx=left+x, sy=top+y;
        if (sx<0||sy<0||sx>=W||sy>=H) continue;
        float a = std::clamp(alpha[(size_t)sy*W + sx], 0.0f, 1.0f);
        const size_t dst = ((size_t)y*sz + x)*4;
        for (int c = 0; c < 3; ++c) {
            const auto v = rgba[((size_t)sy*W + sx)*4 + c];
            crop[dst+c] = (unsigned char)(reference ? (v / 255.f) * a * 255.f : v * a);
        }
        crop[dst + 3] = (unsigned char)std::lround(255.0f * a);
    }
    return crop;
}

static bool has_transparency(const unsigned char* img, size_t count, bool reference) {
    const int opaque = reference ? 255 : 250;
    for (size_t i = 0; i < count; ++i) if (img[4*i+3] < opaque) return true;
    return false;
}

bool image_has_alpha(const std::string& path, bool reference) {
    int W, H, ch;
    unsigned char* img = stbi_load(path.c_str(), &W, &H, &ch, 4);
    if (!img) return false;
    const bool has_alpha = has_transparency(img, (size_t)W * H, reference);
    stbi_image_free(img);
    return has_alpha;
}

std::vector<unsigned char> threshold_cutout(const std::string& path, int& sz, bool reference) {
    int W, H, ch;
    unsigned char* img = stbi_load(path.c_str(), &W, &H, &ch, 4);   // force RGBA
    if (!img) { fprintf(stderr, "preprocess: cannot load %s\n", path.c_str()); sz = 0; return {}; }

    // alpha: use existing alpha if the image has one and isn't all opaque; else white-bg removal.
    const bool has_alpha = has_transparency(img, (size_t)W * H, reference);
    if (reference) cap_reference_size(img, W, H, has_alpha);
    std::vector<float> alpha((size_t)W * H);
    for (size_t i = 0; i < (size_t)W * H; ++i) {
        if (has_alpha) alpha[i] = img[4*i+3] / 255.0f;
        else { int mn = std::min({img[4*i], img[4*i+1], img[4*i+2]}); alpha[i] = mn < 232 ? 1.0f : 0.0f; }
    }
    std::vector<unsigned char> crop = alpha_to_cutout(img, W, H, alpha, sz, reference);
    stbi_image_free(img);
    return crop;
}

std::vector<float> preprocess_image(const std::string& path, int S) {
    int sz;
    std::vector<unsigned char> crop = threshold_cutout(path, sz);
    if (crop.empty()) return {};
    return normalize_cutout(crop, sz, S);
}

std::vector<unsigned char> birefnet_cutout(const std::string& path, const Model& bm, int gpu, int& sz) {
    std::vector<float> logits;
    return birefnet_cutout(path, [&]() -> const Model& { return bm; }, gpu, sz, logits);
}

std::vector<unsigned char> birefnet_cutout(const std::string& path, const std::function<const Model&()>& load,
                                          int gpu, int& sz, std::vector<float>& logits, bool reference) {
    int W, H, ch;
    unsigned char* img = stbi_load(path.c_str(), &W, &H, &ch, 4);
    if (!img) { fprintf(stderr, "birefnet_cutout: cannot load %s\n", path.c_str()); sz = 0; return {}; }
    std::unique_ptr<unsigned char, decltype(&stbi_image_free)> owned(img, stbi_image_free);
    // BiRefNet is evaluated at its fixed square size, but its matte is resized
    // back to the source dimensions before cropping. Applying it to the 1024x1024
    // inference image would permanently squash non-square inputs.
    const int R = 1024;
    if (logits.size() != (size_t)R*R) {
        std::vector<unsigned char> r1024((size_t)R*R*4);
        stbir_resize_uint8(img, W, H, 0, r1024.data(), R, R, 0, 4);
        // ImageNet-normalized CHW for the matte
        const float mean[3] = {0.485f,0.456f,0.406f}, std[3] = {0.229f,0.224f,0.225f};
        std::vector<float> chw((size_t)3*R*R);
        for (int c = 0; c < 3; ++c) for (int i = 0; i < R*R; ++i)
            chw[(size_t)c*R*R + i] = (r1024[(size_t)i*4 + c] / 255.0f - mean[c]) / std[c];
        logits = birefnet_matte(load(), chw, gpu);
        if (logits.size() != (size_t)R*R) { sz = 0; return {}; }
    }
    // Keep the BiRefNet input and cached logits identical between crop modes.
    if (reference) cap_reference_size(img, W, H, false);
    std::vector<float> alpha1024((size_t)R*R);
    for (size_t i = 0; i < alpha1024.size(); ++i) alpha1024[i] = 1.0f / (1.0f + std::exp(-logits[i]));
    std::vector<float> alpha((size_t)W*H);
    if (!stbir_resize_float(alpha1024.data(), R, R, 0, alpha.data(), W, H, 0, 1)) {
        sz = 0;
        return {};
    }
    std::vector<unsigned char> crop = alpha_to_cutout(img, W, H, alpha, sz, reference);
    return crop;
}

} // namespace trellis
