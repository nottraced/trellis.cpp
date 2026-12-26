#pragma once
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif
#include "sha256.h"
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>
#include <vector>

namespace trellis::bg_cache {
namespace fs = std::filesystem;
constexpr uint32_t count = 1024 * 1024;
static_assert(sizeof(float) == 4, "BiRefNet cache requires float32");

inline fs::path directory() {
    if (const char* dir = std::getenv("TRELLIS_BG_CACHE"); dir && *dir) return dir;
#ifdef _WIN32
    const char* base = std::getenv("LOCALAPPDATA");
#else
    const char* base = std::getenv("XDG_CACHE_HOME");
    if (!base || !*base) {
        const char* home = std::getenv("HOME");
        if (!home || !*home) return {};
        return fs::path(home) / ".cache" / "trellis-cpp" / "bg_cache";
    }
#endif
    if (!base || !*base) return {};
    return fs::path(base) / "trellis-cpp" / "bg_cache";
}

inline fs::path entry(const std::string& image, const std::string& model, const std::string& backend) noexcept {
    try {
        const auto dir = directory();
        if (dir.empty()) return {};
        const auto tag = "birefnet-matte-v1/" + std::to_string(fs::file_size(model)) + "/" +
                         std::to_string(fs::last_write_time(model).time_since_epoch().count()) + "/" + backend;
        Sha256 hash;
#ifdef TRELLIS_BUILD_BACKEND
        hash.update(TRELLIS_BUILD_BACKEND, sizeof(TRELLIS_BUILD_BACKEND));
#endif
        hash.update(tag.c_str(), tag.size() + 1);
        std::ifstream in(image, std::ios::binary);
        if (!in) return {};
        char block[32768];
        while (in) {
            in.read(block, sizeof block);
            hash.update(block, (size_t)in.gcount());
        }
        if (in.bad() || !in.eof()) return {};
        return dir / (hash.finish() + ".bin");
    } catch (...) { return {}; }
}

constexpr uint32_t magic = 0x314d4742;
inline uint32_t checksum(const std::vector<float>& matte) {
    const auto* p = reinterpret_cast<const unsigned char*>(matte.data());
    uint32_t sum = 2166136261u;
    for (size_t i = 0; i < count * sizeof(float); ++i) sum = (sum ^ p[i]) * 16777619u;
    return sum;
}

inline std::vector<float> read(const fs::path& path) noexcept {
    try {
        if (path.empty()) return {};
        std::ifstream in(path, std::ios::binary);
        uint32_t hdr[4];
        if (!in.read(reinterpret_cast<char*>(hdr), sizeof hdr) ||
            hdr[0] != magic || hdr[1] != 1 || hdr[2] != count) return {};
        std::vector<float> matte(count);
        if (!in.read(reinterpret_cast<char*>(matte.data()), sizeof(float)*count) ||
            in.peek() != std::char_traits<char>::eof() || checksum(matte) != hdr[3]) return {};
        return matte;
    } catch (...) { return {}; }
}

inline void write(const fs::path& path, const std::vector<float>& matte) noexcept {
    if (path.empty() || matte.size() != count) return;
    try {
        fs::create_directories(path.parent_path());
        static std::atomic<uint64_t> serial{0};
#ifdef _WIN32
        const auto pid = GetCurrentProcessId();
#else
        const auto pid = getpid();
#endif
        fs::path tmp = path;
        tmp += "." + std::to_string(pid) + "." + std::to_string(serial++) + ".tmp";
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) return;
        const uint32_t hdr[] = {magic, 1, count, checksum(matte)};
        out.write(reinterpret_cast<const char*>(hdr), sizeof hdr);
        out.write(reinterpret_cast<const char*>(matte.data()), count*sizeof(float));
        out.close();
        std::error_code ec;
        if (out) {
#ifdef _WIN32
            if (MoveFileExW(tmp.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING)) return;
#else
            fs::rename(tmp, path, ec);
            if (!ec) return;
#endif
        }
        fs::remove(tmp, ec);
    } catch (...) {} // cache I/O must never fail inference
}
} // namespace trellis::bg_cache
