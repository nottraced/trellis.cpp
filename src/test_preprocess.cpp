#include "preprocess.h"
#include "stb_image_write.h"

#include <cstdio>
#include <cmath>
#include <vector>

int main(int argc, char** argv) {
    // tools/parity_crop.py provides a losslessly decoded RGBA fixture.
    if (argc == 4 && std::string(argv[1]) == "--dump-chw") {
        for (bool ref : {false, true}) {
            int side = 0;
            const auto crop = trellis::threshold_cutout(argv[2], side, ref);
            if (crop.empty()) return 1;
            const std::string prefix = std::string(argv[3]) + (ref ? "-reference" : "-legacy");
            std::printf("%s crop side=%d\n", ref ? "reference" : "legacy", side);
            for (int size : {512, 1024}) {
                const auto x = trellis::normalize_cutout(crop, side, size, ref);
                const auto name = prefix + "-" + std::to_string(size) + ".f32";
                FILE* f = std::fopen(name.c_str(), "wb");
                if (!f) return 1;
                const size_t written = std::fwrite(x.data(), sizeof(float), x.size(), f);
                if (std::fclose(f) || written != size_t(3)*size*size) return 1;
            }
        }
        return 0;
    }
    if (argc != 1) return 2;
    constexpr int W = 4;
    constexpr int H = 8;
    const char* path = "trellis-preprocess-test.png";
    std::vector<unsigned char> rgba((size_t)W * H * 4, 0);
    for (int y = 1; y < H - 1; ++y) {
        for (int x = 1; x < W - 1; ++x) {
            const size_t i = ((size_t)y * W + x) * 4;
            rgba[i + 0] = 200;
            rgba[i + 1] = 100;
            rgba[i + 2] = 50;
            rgba[i + 3] = 255;
        }
    }
    if (!stbi_write_png(path, W, H, 4, rgba.data(), W * 4)) {
        std::fprintf(stderr, "failed to create test image\n");
        return 1;
    }

    int size = 0;
    const std::vector<unsigned char> cutout = trellis::threshold_cutout(path, size);
    // At alpha=204 the edge pixel must not expand the tight box. A marker
    // inside it checks half-pixel rounding and composition on black.
    rgba[3] = 204;
    rgba[(2 * W + 1) * 4 + 3] = 128;
    if (!stbi_write_png(path, W, H, 4, rgba.data(), W * 4)) return 1;
    int tight = 0;
    const auto ref = trellis::threshold_cutout(path, tight, true);
    std::remove(path);
    if (tight != 4 || ref.size() != 4 * 4 * 4 || ref[4] != 100 || ref[5] != 50 ||
            ref[6] != 25 || ref[7] != 128) {
        std::fprintf(stderr, "reference alpha crop or premultiplication failed\n");
        return 1;
    }
    if (size != 6 || cutout.size() != (size_t)size * size * 4) {
        std::fprintf(stderr, "cutout is not RGBA: size=%d bytes=%zu\n", size, cutout.size());
        return 1;
    }
    bool transparent = false;
    bool opaque = false;
    for (size_t i = 3; i < cutout.size(); i += 4) {
        transparent |= cutout[i] == 0;
        opaque |= cutout[i] == 255;
    }
    if (!transparent || !opaque) {
        std::fprintf(stderr, "cutout alpha does not preserve foreground/background\n");
        return 1;
    }

    const std::vector<float> chw = trellis::normalize_cutout(cutout, size, 16);
    if (chw.size() != 3 * 16 * 16) {
        std::fprintf(stderr, "RGBA normalization failed: values=%zu\n", chw.size());
        return 1;
    }
    // Reference resizes the long side to 1024 before measuring the alpha bbox.
    // An almost opaque image should still use its supplied alpha.
    std::vector<unsigned char> wide(2048 * 8 * 4, 254);
    if (!stbi_write_png(path, 2048, 8, 4, wide.data(), 2048 * 4)) return 1;
    const bool alpha_ok = trellis::image_has_alpha(path, true) && !trellis::image_has_alpha(path);
    const auto capped = trellis::threshold_cutout(path, tight, true);
    std::remove(path);
    if (!alpha_ok || tight != 1022 || capped.size() != (size_t)tight * tight * 4 ||
            capped[((size_t)(tight / 2) * tight + tight / 2) * 4 + 3] != 254) {
        std::fprintf(stderr, "reference size cap or alpha detection failed\n");
        return 1;
    }

    // Pillow LANCZOS golden values. Cutout RGB is already premultiplied; the
    // zero alpha here must not cause another multiplication during DINO resize.
    const unsigned char values[] = {0,40,100,255,155,80,40,20,75,100,99,82,0,255,255,0};
    std::vector<unsigned char> pixels(4 * 4 * 4, 0);
    for (int i = 0; i < 16; ++i) pixels[4*i] = values[i];
    const int expected[] = {44,60,168,120,70,43,56,222,74};
    const auto resized = trellis::normalize_cutout(pixels, 4, 3, true);
    if (resized.size() != 27) return 1;
    for (int i = 0; i < 9; ++i) {
        if (std::abs(resized[i] - (expected[i] / 255.f - .485f) / .229f) > 1e-6f) {
            std::fprintf(stderr, "reference Lanczos mismatch at %d\n", i);
            return 1;
        }
    }
    std::printf("PASS: legacy and reference RGBA crop, size cap and DINO normalization\n");
    return 0;
}
