#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace trellis {

// TRELLIS.2, 1024 cascade only. Keep the normalized shape latent and the exact
// initial texture noise so replay is independent of the preceding RNG draws.
struct ShapeCheckpoint {
    uint32_t seed = 0;
    int64_t tex_seed = -1;
    std::vector<std::array<int,3>> coords;
    std::vector<float> latent, noise;

    static constexpr uint32_t magic = 0x31534854; // THS1, little endian
    static constexpr size_t grid = 64;
    static_assert(sizeof(std::array<int,3>) == 12 && sizeof(float) == 4);

    void validate() const {
        if (!seed || tex_seed < -1 || tex_seed > UINT32_MAX || coords.empty() ||
            coords.size() > grid*grid*grid || latent.size() != 32*coords.size() ||
            noise.size() != latent.size())
            throw std::runtime_error("invalid shape checkpoint dimensions or seed");
        std::vector<bool> used(grid*grid*grid);
        for (auto c : coords) {
            for (int i : c) if (unsigned(i) >= grid)
                throw std::runtime_error("shape checkpoint coordinate outside 64^3");
            const size_t k = (c[0]*grid + c[1])*grid + c[2];
            if (used[k]) throw std::runtime_error("duplicate shape checkpoint coordinate");
            used[k] = true;
        }
        for (auto* values : {&latent, &noise})
            for (float x : *values) if (!std::isfinite(x))
                throw std::runtime_error("nonfinite shape checkpoint data");
    }

    void write(std::ostream& out) const {
        validate();
        const uint32_t header[] = {magic, seed, uint32_t(coords.size())};
        out.write(reinterpret_cast<const char*>(header), sizeof(header));
        out.write(reinterpret_cast<const char*>(&tex_seed), sizeof(tex_seed));
        out.write(reinterpret_cast<const char*>(coords.data()), coords.size()*sizeof(coords[0]));
        for (auto* v : {&latent, &noise})
            out.write(reinterpret_cast<const char*>(v->data()), v->size()*sizeof(float));
        if (!out) throw std::runtime_error("cannot write shape checkpoint");
    }

    void read(std::istream& in) {
        uint32_t header[3] = {};
        in.read(reinterpret_cast<char*>(header), sizeof(header));
        in.read(reinterpret_cast<char*>(&tex_seed), sizeof(tex_seed));
        if (!in || header[0] != magic || !header[2] || header[2] > grid*grid*grid)
            throw std::runtime_error("missing or invalid TRELLIS.2 1024 shape checkpoint");
        seed = header[1];
        coords.resize(header[2]);
        in.read(reinterpret_cast<char*>(coords.data()), coords.size()*sizeof(coords[0]));
        for (auto* v : {&latent, &noise}) {
            v->resize(32*coords.size());
            in.read(reinterpret_cast<char*>(v->data()), v->size()*sizeof(float));
        }
        if (!in || in.peek() != std::char_traits<char>::eof())
            throw std::runtime_error("incorrect shape checkpoint length");
        validate();
    }
};
} // namespace trellis
