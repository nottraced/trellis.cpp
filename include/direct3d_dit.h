// Direct3D-V3 SparseDiT + PixelAttentionDecoder + x0-prediction sampler (native GGML).
#pragma once
#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct ggml_context;
struct ggml_tensor;

namespace trellis {
struct Model;

struct D3DParams {
    int   resolution          = 512;
    float mc_threshold        = 0.1f;
    int   image_size          = 512;
    int   in_channels         = 1;
    int   hidden_size         = 1536;
    int   context_dim         = 5120;
    int   depth               = 22;    // 17 in v1.0, 22 in v1.1
    int   num_heads           = 16;
    int   patch_size          = 8;
    int   decoder_hidden_size = 4;     // 8 in v1.0, 4 in v1.1
    int   num_decoder_blocks  = 2;
    int   window_size         = 32;
    int   shift_window        = 16;
    float time_factor         = 1000.0f;
    int   steps               = 15;
    float guidance_scale      = 4.0f;
    float cfg_low             = 0.1f;
    float cfg_high            = 0.9f;
    float clamp_min           = -1.0f;
    float clamp_max           = 1.0f;
    bool  cast_f32            = false;
};

// Parse D3DParams from a Direct3D-V3 GGUF's embedded `trellis.config_json` (with fallback defaults).
D3DParams parse_d3d_config(const Model& m);

// Precomputed 3D window partition for Direct3D-V3 sparse self-attention.
struct D3DWindowPartition {
    std::vector<int32_t> fwd;      // [N] sorted token indices
    std::vector<int32_t> bwd;      // [N] inverse permutation
    std::vector<int32_t> starts;   // [n_win] start offset in sorted order
    std::vector<int32_t> lens;     // [n_win] token count per non-empty window
};

D3DWindowPartition d3d_window_partition(const std::vector<std::array<int, 3>>& coords,
                                        int window_size, int shift_window);

// Precomputed 1D trig lookup table for Direct3D-V3 3D interleaved RoPE.
// Bitwise-equivalent to computing cos/sin(coord * freq) per token while
// avoiding repeated trig calls across view switches.
struct D3DRopeTable {
    int half = 0;
    int fd = 0;
    int max_coord = 0; // exclusive upper bound covered by LUT
    std::vector<float> freqs;
    std::vector<float> cos_lut; // [max_coord * fd]
    std::vector<float> sin_lut; // [max_coord * fd]

    void init(int hidden_size, int num_heads, int initial_max_coord = 0);
    void ensure_coord(int needed_max_coord); // exclusive upper bound
    void fill(const std::vector<std::array<int, 3>>& coords,
              std::vector<float>& rcos, std::vector<float>& rsin);
};

// Bounded cache of 3D window partitions keyed by exact patch coordinates.
// Keeps zero cached copies for single-view runs; caches up to kMaxEntries
// distinct coordinate frames when set_coords switches views repeatedly.
struct D3DWindowCache {
    static constexpr size_t kMaxEntries = 4;
    struct Entry {
        std::vector<std::array<int, 3>> coords;
        D3DWindowPartition win0;
        D3DWindowPartition win1;
    };
    std::vector<Entry> entries;
    int active = -1;
    int evict_ = 0;
    int calls_ = 0;
    int window_size = 0;
    int shift_window = 0;

    // Updates win0/win1 for `coords`. Returns true on cache miss (freshly partitioned).
    bool select(const std::vector<std::array<int, 3>>& coords,
                int win_size, int shift_win,
                D3DWindowPartition& win0, D3DWindowPartition& win1);
};

// Direct3D-V3 single-stage SparseDiT + PixelAttentionDecoder forward pass.
//   x_in: [patch_size^3 * N] patch-major noisy SDF latents
//   t   : scalar timestep in [0, 1] (multiplied internally by p.time_factor)
//   cond: [context_dim * Lc] channel-major DINOv3 ViT-H/16+ features
// Returns predicted x0 SDF [patch_size^3 * N] clamped to [-1, 1].
class D3DRunner {
public:
    D3DRunner(const Model& m, const D3DParams& p,
              const std::vector<std::array<int, 3>>& coords, int n_cond);
    ~D3DRunner();

    std::vector<float> forward(const std::vector<float>& x_in, float t, const float* cond);
    // Change the camera frame without reallocating the runner or reordering rows.
    void set_coords(const std::vector<std::array<int, 3>>& coords);
    int N() const { return N_; }

private:
    const Model& m_;
    D3DParams p_;
    int N_ = 0, Lc_ = 0;
    D3DWindowPartition win0_, win1_;
    D3DWindowCache win_cache_;
    D3DRopeTable rope_table_;
    std::vector<float> rcos_, rsin_;   // [N * (head_dim/2)]
    struct Persistent;
    std::unique_ptr<Persistent> persistent_;

    void upload_coords();
    std::vector<float> run_t_embed(float t_scaled, bool use_persistent);
    std::vector<float> run_x_embed(const std::vector<float>& x_in, bool use_persistent);
    std::vector<float> run_block(int layer, const std::vector<float>& s_in,
                                 const std::vector<float>* skip_in,
                                 const std::vector<float>& t_emb, const float* cond, bool is_zero_cond);
    std::vector<float> run_windowed_attn_only(const std::string& pre, const std::vector<float>& compact);
    std::vector<float> run_decoder(const std::vector<float>& x_raw, const std::vector<float>& s);
    std::vector<float> run_decoder_gpu(const std::vector<float>& x_raw, int cur_h);
};

struct D3DMultiView {
    std::vector<int> steps;  // sorted zero-based step indices
    bool shared_uncond = false;
    std::vector<int> yaw;    // degrees, front first
    std::vector<std::vector<float>> contexts; // DINO host buffers including front
    std::vector<std::array<int, 3>> coords;   // canonical patch order
    std::vector<std::array<float, 4>> weights; // [patch][view]
};

// Direct3D-V3 x0-prediction diffusion sampler (matching direct3d/schedulers/x0_prediction_sampler.py).
// Returns predicted sparse SDF [patch_size^3 * N].
std::vector<float> d3d_sample_x0(D3DRunner& runner, const D3DParams& p,
                                 const float* cond, const float* uncond,
                                 uint32_t seed, const D3DMultiView* mv = nullptr);

} // namespace trellis
