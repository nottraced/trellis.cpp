#include "trellis_args.h"
#include "mv_projection.h"

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <climits>
#include <numeric>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <stdexcept>

namespace trellis {

bool parse_seed(const std::string& value, uint32_t& result) {
    auto end = value.data() + value.size();
    auto r = std::from_chars(value.data(), end, result);
    return r.ec == std::errc{} && r.ptr == end;
}

bool parse_camera_arg(const std::string& name, const char* value, TrellisParams& p, std::string& error) {
    char* end = nullptr;
    errno = 0;
    if (name == "extend-pixel") {
        const long n = std::strtol(value, &end, 10);
        if (end == value || *end || errno == ERANGE || n < 0 || n > INT_MAX) {
            error = "extend-pixel must be a nonnegative integer";
            return false;
        }
        p.extend_pixel = (int)n;
        return true;
    }
    const float n = std::strtof(value, &end);
    if (end == value || *end || errno == ERANGE || !std::isfinite(n) || n <= 0 ||
        (name == "fov" && n >= 180)) {
        error = name == "fov" ? "fov must be finite and between 0 and 180 degrees"
                              : "mesh-scale must be finite and positive";
        return false;
    }
    if (name == "fov") p.fov_deg = n;
    else p.mesh_scale = n;
    return true;
}

bool parse_faces_arg(const char* value, TrellisParams& p, std::string& error) {
    if (std::string(value) == "auto") { p.faces = -1; return true; }
    char* end = nullptr;
    errno = 0;
    const long n = std::strtol(value, &end, 10);
    if (end == value || *end || errno == ERANGE || n < kQemFacesMin || n > INT_MAX) {
        error = "faces must be an integer >= " + std::to_string(kQemFacesMin) + " (or auto)";
        return false;
    }
    p.faces = (int)n;
    return true;
}

bool parse_atlas_arg(const char* value, TrellisParams& p, std::string& error) {
    if (std::string(value) == "auto") { p.tex = -1; return true; }
    char* end = nullptr;
    errno = 0;
    const long n = std::strtol(value, &end, 10);
    if (end == value || *end || errno == ERANGE || n < kAtlasMin || n > kAtlasMax) {
        error = "atlas must be an integer from " + std::to_string(kAtlasMin) + " to " +
                std::to_string(kAtlasMax) + " (or auto)";
        return false;
    }
    p.tex = (int)n;
    return true;
}

bool check_faces_compat(const TrellisParams& p, std::string& error) {
    if (p.faces > 0 && p.decim >= 0) {
        error = "faces sets the QEM decimation target and cannot be combined with --decim";
        return false;
    }
    return true;
}

bool parse_mv_stages(const std::string& value, unsigned& out, std::string& error) {
    if (value == "all")  { out = 7; return true; }
    if (value == "none") { out = 0; return true; }
    unsigned bits = 0;
    size_t b = 0;
    while (b <= value.size()) {
        size_t e = value.find(',', b);
        if (e == std::string::npos) e = value.size();
        const std::string t = value.substr(b, e - b);
        if      (t == "ss")    bits |= 1u;
        else if (t == "shape") bits |= 2u;
        else if (t == "tex")   bits |= 4u;
        else { error = "mv-stages expects a comma list of ss,shape,tex (or all / none), got '" + value + "'"; return false; }
        b = e + 1;
    }
    out = bits;
    return true;
}

bool blend_params_of(const TrellisParams& p, BlendParams& out, std::string& error) {
    BlendParams bp;
    if (!(p.blend_temp > 0.0f) || !std::isfinite(p.blend_temp)) {
        error = "blend-temp must be a positive number";
        return false;
    }
    if (!std::isfinite(p.yaw_offset)) { error = "yaw-offset must be finite"; return false; }
    if (!parse_front_axis(p.front_axis, bp.front)) {
        error = "front-axis must be one of -y, +y, +x, -x, ref-z, ref-x (got '" + p.front_axis + "')";
        return false;
    }
    bp.temperature = p.blend_temp;
    bp.yaw_offset = p.yaw_offset;
    out = bp;
    return true;
}

bool parse_d3d_mv_steps(const std::string& spec, int steps, std::vector<int>& out) {
    if (steps <= 0) return false;
    if (spec == "all") {
        if (steps > 10000) return false;
        out.resize(steps);
        std::iota(out.begin(), out.end(), 0);
        return true;
    }
    if (spec == "last") { out = {steps - 1}; return true; }
    if (spec == "mid") { out = {std::min(steps - 1, (int)std::round(2.0 * steps / 3))}; return true; }
    std::vector<int> indices;
    const char* pos = spec.data();
    const char* end = pos + spec.size();
    for (;;) {
        int i;
        auto r = std::from_chars(pos, end, i);
        if (r.ec != std::errc{} || *pos == '-' || i >= steps) return false;
        indices.push_back(i);
        if (r.ptr == end) break;
        if (*r.ptr != ',') return false;
        pos = r.ptr + 1;
    }
    std::sort(indices.begin(), indices.end());
    if (std::adjacent_find(indices.begin(), indices.end()) != indices.end()) return false;
    out = std::move(indices);
    return true;
}

bool resolve_views(const TrellisParams& p, std::vector<ViewSpec>& out, std::string& error) {
    std::vector<ViewSpec> v;
    if (!p.image.empty()) v.push_back(ViewSpec{ p.image, 0.0f, 0.0f });
    for (const ViewSpec& s : p.views) v.push_back(s);
    if (!p.mv_sheet.empty()) {
        const bool candidates = p.family == ModelFamily::HY2MV && !p.direct3d;
        const bool refine = p.direct3d && ((!p.hy2mv_models.empty() && p.texture) || !p.coarse_mesh.empty());
        const bool bake = p.family == ModelFamily::Trellis && !p.texture_mesh.empty() &&
                          p.coarse_mesh.empty() && p.hy2mv_models.empty();
        if (!v.empty() || (!candidates && !refine && !bake) || p.bg_only || !p.refine_mesh.empty() ||
            !p.geom_image.empty() || p.birefnet==1 || p.retopo || !p.dump_post.empty()) {
            error = "--mv-sheet requires HY2MV, Direct3D with --hy2mv-models or --coarse-mesh, or TRELLIS with --texture-mesh";
            return false;
        }
        // Validate camera constraints before loading the actual canvases.
        for (int i=0; i<4; ++i) v.push_back({p.mv_sheet,90.f*i});
    }
    if (v.empty()) {
        error = p.refine_mesh.empty() ? "no input image (give <image.png>, --image or --view)"
                                      : "--refine-mesh needs at least one view image (--image or --view)";
        return false;
    }
    const bool direct3d = p.family == ModelFamily::Direct3D || p.direct3d;
    const bool use_hy2mv = p.family == ModelFamily::HY2MV || !p.hy2mv_models.empty();
    const int limit = (direct3d || use_hy2mv) ? 4 : kMaxViews;
    if ((int)v.size() > limit) {
        error = "at most " + std::to_string(limit) + " views are supported (got " + std::to_string(v.size()) + ")";
        return false;
    }
    if (use_hy2mv) {
        if (!p.coarse_mesh.empty() || !p.coarse_candidates.empty()) {
            error = "--hy2mv-models / --model hy2mv cannot be combined with --coarse-mesh or --coarse-candidate";
            return false;
        }
        if (!p.texture_mesh.empty() || !p.refine_mesh.empty() || p.bg_only) {
            error = "--hy2mv-models / --model hy2mv cannot be combined with --texture-mesh, --refine-mesh or --bg-only";
            return false;
        }
        bool seen[4] = { false, false, false, false };
        for (const ViewSpec& s : v) {
            if (!std::isfinite(s.az_deg) || !std::isfinite(s.el_deg) || std::fabs(s.el_deg) > 0.5f) {
                error = "HY2MV requires el=0 views with azimuth 0/90/180/270";
                return false;
            }
            float az = std::fmod(s.az_deg, 360.0f);
            if (az < 0.0f) az += 360.0f;
            int idx = -1;
            if (std::fabs(az) <= 0.5f || std::fabs(az - 360.0f) <= 0.5f) idx = 0;
            else if (std::fabs(az - 270.0f) <= 0.5f) idx = 1;
            else if (std::fabs(az - 180.0f) <= 0.5f) idx = 2;
            else if (std::fabs(az - 90.0f) <= 0.5f) idx = 3;
            if (idx < 0 || seen[idx]) {
                error = "HY2MV requires unique orthogonal azimuths (0, 90, 180, 270)";
                return false;
            }
            seen[idx] = true;
        }
    }
    BlendParams bp;
    if (!blend_params_of(p, bp, error)) return false;
    if (p.family == ModelFamily::Pixal3D && !p.refine_mesh.empty()) {
        error = "--model pixal3d does not support --refine-mesh";
        return false;
    }
    if (p.family == ModelFamily::Pixal3D && v.size() > 1 && p.mv_stages != 1 && p.mv_stages != 7) {
        error = "Pixal3D multi-view requires --mv-stages ss (default all also uses SS only)";
        return false;
    }
    if (p.rank_only || !p.coarse_candidates.empty()) {
        if (!direct3d || p.coarse_candidates.empty() || !p.coarse_mesh.empty() || v.size()!=4 || p.bg_only) {
            error="use --coarse-candidate with Direct3D and four views, without --coarse-mesh";
            return false;
        }
    }
    const bool mesh_pbr = direct3d || !p.texture_mesh.empty();
    if (p.require_mv_flow && (!mesh_pbr || !p.texture || p.bg_only || p.rank_only || v.size() < 2)) {
        error = "--mv-texture flow requires textured Direct3D or --texture-mesh with 2-4 RGB views";
        return false;
    }
    if (!p.texture_mesh.empty() && (!p.refine_mesh.empty() || !p.texture || p.bg_only ||
                                    p.family != ModelFamily::Trellis)) {
        error = "--texture-mesh requires TRELLIS.2 texturing without --refine-mesh or --bg-only";
        return false;
    }
    if (mesh_pbr && v.size() > 1 && p.texture && !p.rank_only) {
        if (p.front_axis != "-y" || p.yaw_offset != 0 || !(p.mv_stages & 4)) {
            error = "mesh texture flow requires canonical cameras and the texture stage enabled";
            return false;
        }
        if (!valid_projection_views(v, error)) return false;
    }
    if (direct3d && !p.texture_mesh.empty()) {
        error = "Direct3D uses --coarse-mesh, not --texture-mesh";
        return false;
    }
    if ((!p.texture_models.empty() || p.remesh_res) &&
        (!p.texture || (!direct3d && p.texture_mesh.empty()) || p.bg_only)) {
        error = "--texture-models and --remesh-res require textured Direct3D or --texture-mesh";
        return false;
    }
    if (direct3d) {
        if (!p.refine_mesh.empty()) {
            error = "--model direct3d uses --coarse-mesh instead of --refine-mesh";
            return false;
        }
        if (v.front().az_deg != 0) {
            error = "Direct3D requires the front image (0 degrees) first";
            return false;
        }
        if (v.size() > 1 && (p.yaw_offset != 0 || p.front_axis != "-y")) {
            error = "Direct3D uses fixed camera axes and does not support --yaw-offset or --front-axis";
            return false;
        }
        bool seen[4] = {};
        for (const auto& view : v) {
            const float az = view.az_deg;
            if (view.el_deg != 0 || (az != 0 && az != 90 && az != 180 && az != 270)) {
                error = "Direct3D --view requires azimuth 0, 90, 180 or 270 and elevation 0";
                return false;
            }
            if (seen[(int)az / 90]) {
                error = "Direct3D --view azimuths must be unique";
                return false;
            }
            seen[(int)az / 90] = true;
        }
    }
    out = std::move(v);
    return true;
}

const char* model_family_name(ModelFamily f) {
    if (f == ModelFamily::Pixal3D) return "pixal3d";
    if (f == ModelFamily::Direct3D) return "direct3d";
    if (f == ModelFamily::HY2MV) return "hy2mv";
    return "trellis";
}

void print_usage(const char* argv0, bool server) {
    if (server) {
        fprintf(stderr,
            "usage: %s [--host H] [--port P] [--models DIR] [--gpu N] [generation defaults...]\n",
            argv0);
    } else {
        fprintf(stderr,
            "usage: %s <image.png> <out.glb> [options]\n"
            "   or: %s --image <image.png> --output <out.glb> [options]\n",
            argv0, argv0);
    }
    fprintf(stderr,
        "\n"
        "  -i, --image PATH        input image                  (image->3D)\n"
        "  -o, --output PATH       output .glb                  (default model.glb)\n"
        "      --view PATH[:AZ[:EL]]  add a view of the same object (repeatable; multi-view\n"
        "                          conditioning). AZ/EL in degrees: 0 front, 90 camera on the\n"
        "                          object's right as seen from the front (viewer +X), 180 back,\n"
        "                          270 left; EL +90 top. AZ may be a name: front|back|left|\n"
        "                          right|top|bottom. The positional/--image input is view 0\n"
        "                          (front). Up to 12 views; TRELLIS uses one forward per view per step.\n"
        "                            trellis-cli front.png out.glb --view back.png:180\n"
        "                            trellis-cli --view f.png:0 --view r.png:90 --view b.png:180\n"
        "                                        --view l.png:270 -o out.glb\n"
        "      --blend-temp F      multi-view blend sharpness (softmax temperature, default 2.0)\n"
        "      --front-axis NAME   where the object's front lies on the latent grid: -y (default,\n"
        "                          TRELLIS canonical) | +y | +x | -x | ref-z | ref-x (the last two\n"
        "                          reproduce ComfyUI-Trellis2's front_axis 'z' / 'x' exactly)\n"
        "      --yaw-offset DEG    added to every view's azimuth (default 0)\n"
        "      --mv-stages LIST    stages that blend views: ss,shape,tex | all | none (default all;\n"
        "                          the others use the first view only)\n"
        "                          Pixal3D accepts ss or all. Both average features for SS only,\n"
        "                          require pixal3d_ss_flow_mv.gguf and use view 0 for shape/tex.\n"
        "                          Defaults to Sprint3D 512, one shape step, --gsh 1. Blend flags\n"
        "                          and yaw offset apply only to TRELLIS.\n"
        "      --refine-mesh PATH  re-generate an existing mesh (.glb/.gltf/.obj) from the view(s):\n"
        "                          its voxels fix the shape SLAT coordinates; the sparse-structure\n"
        "                          and LR stages are skipped\n"
        "      --refine-coords M   auto (default) | encoder | voxel: where the refine coordinates\n"
        "                          come from (encoder needs shape_enc.gguf; auto falls back to voxel)\n"
        "      --refine-restore-transform on|off\n"
        "                          map the refined mesh back to the input's position and scale\n"
        "                          (default on)\n"
        "      --copyright TEXT    glTF asset.copyright metadata\n"
        "  -m, --models DIR        GGUF model directory\n"
        "      --model FAMILY      trellis (default) | pixal3d | direct3d — which model family\n"
        "                          to run. pixal3d swaps DINOv3 cross-attention for view-aligned\n"
        "                          projection; direct3d runs Direct3D-V3 sparse surface refinement\n"
        "                          (paired with TRELLIS.2 PBR texturing unless --no-texture).\n"
        "      --mv-texture flow   require multi-view mesh PBR (Direct3D or --texture-mesh)\n"
        "                          automatic for 2-4 RGB views, front first then distinct\n"
        "                          90/180/270 at elevation 0. One image uses single-view PBR.\n"
        "      --texture-models DIR  independent GGUF directory for mesh PBR (default --models)\n"
        "      --remesh-res N      mesh PBR remesh grid, independent of geometry (512 or 1024)\n"
        "      --texture-mesh PATH texture an existing mesh (.glb/.gltf/.obj/.ply) from the input\n"
        "                          image(s) using TRELLIS.2 shape_enc + tex_flow + tex_dec\n"
        "      --direct3d          alias for --model direct3d\n"
        "      --coarse-candidate PATH  rank coarse inputs against four views (repeatable)\n"
        "      --rank-only         print ranking and exit before inference\n"
        "      --coarse-mesh PATH  coarse input mesh (.glb/.gltf/.obj/.ply) for Direct3D-V3\n"
        "                          (if omitted, TRELLIS.2 Stage-1 generates one automatically)\n"
        "      --geom-image PATH   separate image for Direct3D-V3 geometry conditioning\n"
        "                          (default: same as --image)\n"
        "      --d3d-steps N       Direct3D-V3 flow-matching steps               (default 10)\n"
        "      --d3d-cfg F         Direct3D-V3 CFG scale                         (default 7.0)\n"
        "      --d3d-mv-steps SPEC  experimental Direct3D geometry with 2-4 views (0 first, then\n"
        "                          unique 90/180/270, EL=0). last (default), mid (nearest t=2/3),\n"
        "                          all or zero-based steps per stage, e.g. 8,10,12\n"
        "      --d3d-mv-zbuf MODE  off, soft or hard (default TRELLIS_D3D_MV_ZBUF)\n"
        "      --d3d-mv-power P    positive exponent for normal/camera cosine weights (default 8)\n"
        "      --d3d-mv-shared-uncond  reuse front CFG negative (default per view)\n"
        "      --d3d-max-tokens N  Direct3D-V3 max active 8^3 patches per stage  (default 20000)\n"
        "      --fov DEG           pixal3d: horizontal field of view of the input image, which\n"
        "                          fixes the projection camera (default 49.13, Pixal3D's own).\n"
        "                          Upstream estimates this with MoGe-2; that model is not ported,\n"
        "                          so a wrong FOV shows up as geometry drifting off the silhouette.\n"
        "      --mesh-scale F      pixal3d: object scale inside the unit grid   (default 1.0)\n"
        "      --extend-pixel N    pixal3d: push the camera's virtual image border outward by N\n"
        "                          pixels of a 512 frame (default 0). Rarely useful: background\n"
        "                          removal already reframes around the subject, and extending\n"
        "                          past the cutout projects onto pixels that do not exist.\n"
        "      --no-naf            pixal3d: skip NAF guided upsampling (needs no naf.gguf, but\n"
        "                          the shape/texture stages then lose their high-frequency\n"
        "                          projection branch)\n"
        "      --gpu N             GPU index, <0 = CPU          (default 0)\n"
        "      --backend NAME      force a ggml backend: Vulkan | HTP | CPU | ...\n"
        "                          (HTP is the Qualcomm Hexagon NPU. Default: auto.\n"
        "                          Run trellis-devices to list what this build sees.\n"
        "                          Needed on Snapdragon, where the NPU and the Adreno\n"
        "                          GPU both register as GPU devices.)\n"
        "  -t, --threads N         CPU backend threads (default: all cores. ggml's own\n"
        "                          default is 4 regardless of core count.)\n"
        "      --sched on|off      run graphs through the multi-backend scheduler so ops\n"
        "                          the chosen backend cannot execute fall back to another\n"
        "                          (default: on unless the backend is the CPU). Required\n"
        "                          for --backend HTP, whose op coverage is partial.\n"
        "      --vulkan-fallback  with HTP, try Vulkan before CPU for unsupported ops\n"
        "                          (same as TRELLIS_VULKAN_FALLBACK=1)\n"
        "      --no-vulkan-fallback\n"
        "                          disable Vulkan fallback even if the environment enables it\n"
        "  -v, --verbose           per-stage timings, graph node counts, and a heartbeat\n"
        "                          while a backend compute is running (TRELLIS_VERBOSE=1;\n"
        "                          =2 also dumps the per-op histogram of each graph)\n"
        "  -s, --seed N            RNG seed (0/default: random)\n"
        "      --tex-seed N        independent texture RNG (0..4294967295)\n"
        "      --reference-crop    tight alpha crop + Lanczos (default, --no-reference-crop to disable)\n"
        "      --project-pbr       project texels to the surface (default, --no-project-pbr to disable)\n"
        "      --late-pbr-clamp    clip PBR after interpolation (default, --no-late-pbr-clamp to disable)\n"
        "      --dense-uv          denser xatlas packing at 4K+ (default, --no-dense-uv to disable)\n"
        "      --uv-pad N          xatlas island padding in packing grid pixels (0..8, default 0)\n"
        "      --save-shape PATH   save 512 or 1024 shape and texture noise (CLI)\n"
        "      --load-shape PATH   reuse shape, skip SS/shape flow (CLI, matching --res)\n"
        "      --steps N           flow sampler steps (default 12). Lower is faster and\n"
        "                          rougher; useful for backend bring-up, where a CPU and\n"
        "                          an NPU run at the same N stay directly comparable.\n"
        "      --ss-steps N        override sparse-structure flow steps (else --steps / 12)\n"
        "      --shape-steps N     override shape SLAT flow steps       (else --steps / 12)\n"
        "      --tex-steps N       override texture SLAT flow steps     (else --steps / 12)\n"
        "      --res 512|1024|1536 geometry resolution\n"
        "      --max-tokens N      HR token budget              (default 49152)\n"
        "      --bg-removal MODE   threshold | birefnet   (default: auto -- a pre-matted\n"
        "                          image keeps its alpha; otherwise BiRefNet when its model\n"
        "                          is present. The plain threshold matte cuts out specular\n"
        "                          highlights, which the flow then turns into holes.)\n"
        "      --birefnet          alias for --bg-removal birefnet\n"
        "      --no-texture        geometry only\n"
        "      --xatlas            xatlas UV unwrap (default)\n"
        "      --box-uv            voxel-native box projection (faster)\n"
        "      --band N            DC remesh band width (default 1 up to 1024, else res/512)\n"
        "      --faces N           QEM decimation face target, >= 1000 (default 300K @1024\n"
        "                          and @1536 / 150K @512). Lower = lighter asset, faster\n"
        "                          UV unwrap; e.g. 50000 for a game prop\n"
        "      --decim GRID        legacy cluster-grid decimation instead of QEM\n"
        "                          (0 = keep the full-res mesh); not combinable with --faces\n"
        "      --atlas PX          UV atlas size, 256..8192 (default 2048 @1024 / 1024 @512)\n"
        "      --tex-res N         texture PBR resolution 512/1024 (default: auto — drops\n"
        "                          a dense res-1024 decode to a clean res-512 PBR volume)\n"
        "      --webp on|off       encode GLB textures as WebP (default: on when built with\n"
        "                          WebP support; off = PNG)\n"
        "      --normal-map on|off bake a tangent-space normal map from the dense remeshed\n"
        "                          shell onto the decimated mesh (3rd GLB texture; default off)\n"
        "      --dump-bg           also write the background-removal cutout as <out>_cutout.png\n"
        "      --dump-tex          also write <out>_base.png / _mr.png / optional _normal.png (TRELLIS_DUMP_TEX=1)\n"
        "      --dump-post PATH    write the raw decoded mesh + sparse PBR volume to PATH and\n"
        "                          exit (skips remesh/decimate/UV/bake/GLB) -- for external\n"
        "                          post-processing pipelines\n"
        "      --bg-only           background removal only: write the cutout and skip the rest\n"
        "      --retopo GRID FIRST_FACES FINAL_FACES  native quad export (Linux, retopo build)\n"
        "      --retopo-atlas PX   quad atlas size: 1024, 2048, 4096 (default 4096)\n"
        "      --retopo-no-weld-fill  skip initial weld/fill before tetra remesh\n"
        "      --retopo-dual-pbr  decode 1024 PBR for quad export with 512 primary PBR\n"
        "      --retopo-workdir DIR   large intermediates (default .codex/retopo/runs)\n"
        "      --mv-sheet PATH     2x2 PNG/JPEG for ranked generation or individual stages\n"
        "      --sheet-order LIST  row-major quadrant names (default front,right,back,left)\n"
        "      --model hy2mv --mv-sheet FILE -o 'mesh_{seed}.glb'   save ranked candidates only\n"
        "      --model direct3d --mv-sheet FILE --coarse-mesh PATH   refine chosen mesh (add --no-texture for clay)\n"
        "      --model trellis --mv-sheet FILE --texture-mesh PATH   texture existing mesh with MV Flow\n"
        "      --hy2mv-seeds LIST  distinct Stage 1 uint32 seeds (default 42,43,44,45)\n"
        "      --mv-report PATH    sheet checks, seed ranking and result as JSON\n"
        "      --hy2mv-models DIR  HY2MV Turbo Stage-1 GGUF dir (direct in-memory -> Direct3D Stage 2)\n"
        "      --hy2mv-steps N     HY2MV Turbo consistency steps (default 10)\n"
        "      --hy2mv-cfg F       HY2MV Turbo guidance scale (default 5.0)\n"
        "      --hy2mv-res N       HY2MV ShapeVAE octree resolution 16..512 (default 384)\n"
        "      --hy2mv-seed N      independent seed for HY2MV Turbo (-1 inherits --seed)\n"
        "      --f32               f32 sparse-conv compute\n"
        "      --fa-f16-kv         experimental DiT F16 K/V + F32 accumulation request\n"
        "      --fa-fast           force F16 K/V + fast accumulation (default on HTP)\n"
        "      --fa-f32            use BF16 K/V + F32 accumulation (HTP opt-out)\n"
        "      --no-fa             disable FlashAttention\n"
        "      --require-gpu       refuse CPU fallback\n"
        "      --threads N         CPU backend threads      (default all cores)\n"
        "      --gss F  --gsh F    guidance strengths\n"
        "      --host H  --port P  trellis-server bind address\n"
        "      --voxply            also dump the voxel point cloud as .ply\n"
        "      --dump-slat         dump the structured latent to disk\n"
        "  -h, --help              show this help\n");
}

bool parse_args(int argc, char** argv, TrellisParams& p) {
    int positional = 0;
    const char* mv_steps = nullptr;
    bool mv_power_set = false;
    bool single_seed = false, hy_res = false, d3d_cfg = false;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char* name) -> const char* {
            if (i + 1 >= argc) { fprintf(stderr, "[trellis] %s needs a value\n", name); return nullptr; }
            return argv[++i];
        };
        auto need = [&](const char* name) -> const char* {
            const char* v = next(name);
            return v;
        };
        auto integer = [&](const char* value, int& target) -> bool {
            try {
                size_t used=0;
                const int parsed=std::stoi(value,&used);
                if (used!=std::strlen(value)) throw std::invalid_argument("trailing characters");
                target=parsed;
                return true;
            } catch (...) {
                fprintf(stderr,"[trellis] invalid integer: %s\n",value);
                return false;
            }
        };

        if      (a == "-h" || a == "--help")    { p.help = true; return false; }
        else if (a == "-i" || a == "--image")   { const char* v = need(a.c_str()); if (!v) return false; p.image = v; }
        else if (a == "-o" || a == "--output")  { const char* v = need(a.c_str()); if (!v) return false; p.output = v; }
        else if (a == "--mv-sheet" || a == "--sheet-order" || a == "--mv-report") {
            const char* v = need(a.c_str());
            auto& target = a=="--mv-sheet" ? p.mv_sheet : a=="--sheet-order" ? p.sheet_order : p.mv_report;
            if (!v || !*v || !target.empty()) {
                fprintf(stderr,"[trellis] %s requires one non-empty value\n",a.c_str());
                return false;
            }
            target=v;
        }
        else if (a == "--hy2mv-seeds") {
            const char* v = need(a.c_str());
            if (!v) return false;
            const std::string list(v);
            for (size_t start=0;;) {
                const auto end=list.find(',',start);
                uint32_t seed;
                auto& seeds=p.hy2mv_seeds;
                if (!parse_seed(list.substr(start,end-start),seed) || seeds.size()>=32 ||
                    std::find(seeds.begin(),seeds.end(),seed)!=seeds.end()) {
                    fprintf(stderr,"[trellis] --hy2mv-seeds expects 1..32 distinct comma-separated uint32 seeds\n");
                    return false;
                }
                seeds.push_back(seed);
                if (end==std::string::npos) break;
                start=end+1;
            }
        }
        else if (a == "--view")                 { const char* v = need(a.c_str()); if (!v) return false;
                                                  ViewSpec vs; std::string error;
                                                  if (!parse_view_spec(v, vs, error)) { fprintf(stderr, "[trellis] %s\n", error.c_str()); return false; }
                                                  p.views.push_back(vs); }
        else if (a == "--blend-temp")           { const char* v = need(a.c_str()); if (!v) return false;
                                                  char* end = nullptr; const float f = std::strtof(v, &end);
                                                  if (end == v || *end || !std::isfinite(f) || f <= 0) { fprintf(stderr, "[trellis] --blend-temp must be a positive number\n"); return false; }
                                                  p.blend_temp = f; }
        else if (a == "--front-axis")           { const char* v = need(a.c_str()); if (!v) return false;
                                                  FrontAxis fa;
                                                  if (!parse_front_axis(v, fa)) { fprintf(stderr, "[trellis] --front-axis must be one of -y, +y, +x, -x, ref-z, ref-x\n"); return false; }
                                                  p.front_axis = v; }
        else if (a == "--yaw-offset")           { const char* v = need(a.c_str()); if (!v) return false;
                                                  char* end = nullptr; const float f = std::strtof(v, &end);
                                                  if (end == v || *end || !std::isfinite(f)) { fprintf(stderr, "[trellis] --yaw-offset must be a number of degrees\n"); return false; }
                                                  p.yaw_offset = f; }
        else if (a == "--mv-stages")            { const char* v = need(a.c_str()); if (!v) return false;
                                                  std::string error;
                                                  if (!parse_mv_stages(v, p.mv_stages, error)) { fprintf(stderr, "[trellis] %s\n", error.c_str()); return false; } }
        else if (a == "--refine-mesh")          { const char* v = need(a.c_str()); if (!v) return false; p.refine_mesh = v; }
        else if (a == "--refine-coords")        { const char* v = need(a.c_str()); if (!v) return false;
                                                  if      (std::strcmp(v, "auto") == 0)    p.refine_coords = -1;
                                                  else if (std::strcmp(v, "voxel") == 0)   p.refine_coords = 0;
                                                  else if (std::strcmp(v, "encoder") == 0) p.refine_coords = 1;
                                                  else { fprintf(stderr, "[trellis] --refine-coords must be auto, encoder or voxel\n"); return false; } }
        else if (a == "--refine-restore-transform") { const char* v = need(a.c_str()); if (!v) return false;
                                                  if      (std::strcmp(v,"on")==0  || std::strcmp(v,"1")==0 || std::strcmp(v,"true")==0)  p.refine_restore = true;
                                                  else if (std::strcmp(v,"off")==0 || std::strcmp(v,"0")==0 || std::strcmp(v,"false")==0) p.refine_restore = false;
                                                  else { fprintf(stderr, "[trellis] --refine-restore-transform must be on or off\n"); return false; } }
        else if (a == "--copyright")            { const char* v = need(a.c_str()); if (!v) return false; p.copyright = v; }
        else if (a == "-m" || a == "--models")  { const char* v = need(a.c_str()); if (!v) return false; p.models = v; }
        else if (a == "--model")                { const char* v = need(a.c_str()); if (!v) return false;
                                                  if      (std::strcmp(v, "trellis") == 0)  { p.family = ModelFamily::Trellis;  p.direct3d = false; }
                                                  else if (std::strcmp(v, "pixal3d") == 0)  { p.family = ModelFamily::Pixal3D;  p.direct3d = false; }
                                                  else if (std::strcmp(v, "direct3d") == 0) { p.family = ModelFamily::Direct3D; p.direct3d = true;  }
                                                  else if (std::strcmp(v, "hy2mv") == 0)    { p.family = ModelFamily::HY2MV;    p.direct3d = false; }
                                                  else { fprintf(stderr, "[trellis] unknown model family: %s (trellis|pixal3d|direct3d|hy2mv)\n", v); return false; } }
        else if (a == "--mv-texture") {
            const char* v = need(a.c_str());
            if (!v || std::strcmp(v, "flow")) {
                fprintf(stderr, "[trellis] --mv-texture expects flow\n");
                return false;
            }
            p.require_mv_flow = true;
        }
        else if (a == "--texture-models") {
            const char* v = need(a.c_str());
            if (!v || !*v) return false;
            p.texture_models = v;
        }
        else if (a == "--remesh-res") {
            const char* v = need(a.c_str());
            if (!v || !integer(v, p.remesh_res)) return false;
            if (p.remesh_res != 512 && p.remesh_res != 1024) {
                fprintf(stderr, "[trellis] --remesh-res expects 512 or 1024\n");
                return false;
            }
        }
        else if (a == "--d3d-mv-zbuf") {
            const char* v = need(a.c_str());
            if (!v) return false;
            if (!std::strcmp(v, "off")) p.d3d_mv_zbuf = ZBufMode::Off;
            else if (!std::strcmp(v, "soft")) p.d3d_mv_zbuf = ZBufMode::Soft;
            else if (!std::strcmp(v, "hard")) p.d3d_mv_zbuf = ZBufMode::Hard;
            else { fprintf(stderr, "[trellis] --d3d-mv-zbuf expects off, soft or hard\n"); return false; }
        }
        else if (a == "--texture-mesh")         { const char* v = need(a.c_str()); if (!v) return false; p.texture_mesh = v; }
        else if (a == "--direct3d")             { p.family = ModelFamily::Direct3D; p.direct3d = true; }
        else if (a == "--coarse-candidate") {
            const char* v=need(a.c_str());
            if (!v || !*v) return false;
            p.coarse_candidates.emplace_back(v);
        }
        else if (a == "--rank-only") p.rank_only=true;
        else if (a == "--coarse-mesh")          { const char* v = need(a.c_str()); if (!v) return false; p.coarse_mesh = v; }
        else if (a == "--hy2mv-models")         { const char* v = need(a.c_str()); if (!v || !*v) { fprintf(stderr, "[trellis] --hy2mv-models requires a non-empty directory\n"); return false; } p.hy2mv_models = v; }
        else if (a == "--hy2mv-steps")          { const char* v = need(a.c_str()); if (!v) return false; if (!integer(v, p.hy2mv_steps) || p.hy2mv_steps <= 0) { fprintf(stderr, "[trellis] --hy2mv-steps must be >= 1\n"); return false; } }
        else if (a == "--hy2mv-cfg")            { const char* v = need(a.c_str()); if (!v) return false;
                                                  char* end = nullptr; errno = 0;
                                                  p.hy2mv_cfg = std::strtof(v, &end);
                                                  if (end == v || *end || errno == ERANGE || !std::isfinite(p.hy2mv_cfg) || p.hy2mv_cfg < 0.0f) {
                                                      fprintf(stderr, "[trellis] --hy2mv-cfg must be finite and >= 0\n"); return false;
                                                  } }
        else if (a == "--hy2mv-res")            { hy_res=true; const char* v = need(a.c_str()); if (!v) return false; if (!integer(v, p.hy2mv_res) || p.hy2mv_res < 16 || p.hy2mv_res > 512) { fprintf(stderr, "[trellis] --hy2mv-res must be in 16..512\n"); return false; } }
        else if (a == "--hy2mv-seed")           { single_seed=true; const char* v = need(a.c_str()); if (!v) return false;
                                                  if (std::strcmp(v, "-1") == 0) p.hy2mv_seed = -1;
                                                  else { uint32_t s = 0; if (!parse_seed(v, s)) { fprintf(stderr, "[trellis] --hy2mv-seed must be -1 or uint32\n"); return false; } p.hy2mv_seed = (int64_t)s; } }
        else if (a == "--geom-image")           { const char* v = need(a.c_str()); if (!v) return false; p.geom_image = v; }
        else if (a == "--d3d-steps")            { const char* v = need(a.c_str()); if (!v) return false; if (!integer(v, p.d3d_steps) || p.d3d_steps <= 0) return false; }
        else if (a == "--d3d-cfg")              { d3d_cfg=true; const char* v = need(a.c_str()); if (!v) return false; p.d3d_cfg = (float)atof(v); }
        else if (a == "--d3d-mv-steps")         { mv_steps = need(a.c_str()); if (!mv_steps) return false; }
        else if (a == "--d3d-mv-shared-uncond") { p.d3d_mv_shared_uncond = true; }
        else if (a == "--d3d-mv-power") {
            const char* v = need(a.c_str()); if (!v) return false;
            char* end = nullptr;
            errno = 0;
            p.d3d_mv_power = std::strtof(v, &end);
            if (end == v || *end || errno == ERANGE || !std::isfinite(p.d3d_mv_power) || p.d3d_mv_power <= 0) {
                fprintf(stderr, "[trellis] --d3d-mv-power must be finite and positive\n");
                return false;
            }
            mv_power_set = true;
        }
        else if (a == "--d3d-max-tokens")       { const char* v = need(a.c_str()); if (!v) return false; if (!integer(v, p.d3d_max_tokens) || p.d3d_max_tokens <= 0) return false; }
        else if (a == "--fov" || a == "--mesh-scale" || a == "--extend-pixel") {
            const char* v = need(a.c_str()); if (!v) return false;
            std::string error;
            if (!parse_camera_arg(a.substr(2), v, p, error)) {
                fprintf(stderr, "[trellis] %s\n", error.c_str());
                return false;
            }
        }
        else if (a == "--no-naf")               { p.naf = false; }
        else if (a == "--gpu")                  { const char* v = need(a.c_str()); if (!v) return false; p.gpu = atoi(v); }
        else if (a == "--backend")              { const char* v = need(a.c_str()); if (!v) return false; p.backend = v; }
        else if (a == "-t" || a == "--threads") { const char* v = need(a.c_str()); if (!v) return false; p.threads = atoi(v); }
        else if (a == "-v" || a == "--verbose") { p.verbose = true; }
        else if (a == "--steps")                { const char* v = need(a.c_str()); if (!v) return false; p.steps = atoi(v); }
        else if (a == "--ss-steps")             { const char* v = need(a.c_str()); if (!v) return false; if (!integer(v, p.ss_steps) || p.ss_steps < 0) return false; }
        else if (a == "--shape-steps")          { const char* v = need(a.c_str()); if (!v) return false; if (!integer(v, p.shape_steps) || p.shape_steps < 0) return false; }
        else if (a == "--tex-steps")            { const char* v = need(a.c_str()); if (!v) return false; if (!integer(v, p.tex_steps) || p.tex_steps < 0) return false; }
        else if (a == "--sched")                { const char* v = need(a.c_str()); if (!v) return false;
                                                  if (strcmp(v, "on") == 0 || strcmp(v, "1") == 0) p.sched = 1;
                                                  else if (strcmp(v, "off") == 0 || strcmp(v, "0") == 0) p.sched = 0;
                                                  else { fprintf(stderr, "[trellis] --sched expects on or off\n"); return false; } }
        else if (a == "--vulkan-fallback")      { p.vulkan_fallback = 1; }
        else if (a == "--no-vulkan-fallback")   { p.vulkan_fallback = 0; }
        else if (a == "-s" || a == "--seed" || a == "--tex-seed") {
            const char* v = need(a.c_str());
            uint32_t seed;
            if (!v || !parse_seed(v, seed)) {
                fprintf(stderr, "[trellis] %s expects an integer in 0..4294967295\n", a.c_str());
                return false;
            }
            if (a == "--tex-seed") p.tex_seed = seed;
            else p.seed = seed;
        }
        else if (a == "--save-shape" || a == "--load-shape") {
            const char* v = need(a.c_str());
            if (!v || !*v) return false;
            (a == "--save-shape" ? p.save_shape : p.load_shape) = v;
        }
        else if (a == "--reference-crop")       { p.reference_crop = true; }
        else if (a == "--no-reference-crop")    { p.reference_crop = false; }
        else if (a == "--project-pbr")          { p.project_pbr = true; }
        else if (a == "--no-project-pbr")       { p.project_pbr = false; }
        else if (a == "--late-pbr-clamp")       { p.late_pbr_clamp = true; }
        else if (a == "--no-late-pbr-clamp")    { p.late_pbr_clamp = false; }
        else if (a == "--dense-uv")             { p.dense_uv = true; }
        else if (a == "--no-dense-uv")          { p.dense_uv = false; }
        else if (a == "--uv-pad")               { const char* v = need(a.c_str()); if (!v) return false; int x = atoi(v); if (x < 0 || x > 8) { fprintf(stderr, "--uv-pad must be 0..8\n"); return false; } p.uv_pad = x; }
        else if (a == "--res")                  { const char* v = need(a.c_str()); if (!v) return false; p.set_res(atoi(v)); }
        else if (a == "--max-tokens")           { const char* v = need(a.c_str()); if (!v) return false; p.max_tokens = atoi(v); }
        else if (a == "--bg-removal")           { const char* v = need(a.c_str()); if (!v) return false;
                                                  if (std::strcmp(v, "auto") == 0) p.birefnet = -1;
                                                  else if (std::strcmp(v, "birefnet") == 0) p.birefnet = 1;
                                                  else p.birefnet = 0; }
        else if (a == "--birefnet")             { p.birefnet = 1; }
        else if (a == "--no-texture")           { p.texture = false; }
        else if (a == "--xatlas")               { p.xatlas = true; }
        else if (a == "--box-uv")               { p.xatlas = false; }
        else if (a == "--dump-post")            { const char* v = need(a.c_str()); if (!v) return false; p.dump_post = v; }
        else if (a == "--band")                 { const char* v = need(a.c_str()); if (!v) return false; p.band = atoi(v); }
        else if (a == "--decim")                { const char* v = need(a.c_str()); if (!v) return false; p.decim = atoi(v); }
        else if (a == "--faces")                { const char* v = need(a.c_str()); if (!v) return false;
                                                  std::string error;
                                                  if (!parse_faces_arg(v, p, error)) { fprintf(stderr, "[trellis] %s\n", error.c_str()); return false; } }
        else if (a == "--atlas" || a == "--tex"){ const char* v = need(a.c_str()); if (!v) return false;
                                                  std::string error;
                                                  if (!parse_atlas_arg(v, p, error)) { fprintf(stderr, "[trellis] %s\n", error.c_str()); return false; } }
        else if (a == "--tex-res")              { const char* v = need(a.c_str()); if (!v) return false; p.tex_res = atoi(v); }
        else if (a == "--webp")                 { const char* v = need(a.c_str()); if (!v) return false;
                                                  p.webp = (std::strcmp(v,"off")==0 || std::strcmp(v,"0")==0 || std::strcmp(v,"false")==0) ? 0
                                                         : (std::strcmp(v,"on")==0 || std::strcmp(v,"1")==0 || std::strcmp(v,"true")==0) ? 1 : -1; }
        else if (a == "--normal-map")           { const char* v = need(a.c_str()); if (!v) return false;
                                                  if      (std::strcmp(v,"on")==0  || std::strcmp(v,"1")==0 || std::strcmp(v,"true")==0)  p.normal_map = 1;
                                                  else if (std::strcmp(v,"off")==0 || std::strcmp(v,"0")==0 || std::strcmp(v,"false")==0) p.normal_map = 0;
                                                  else { fprintf(stderr, "[trellis] --normal-map must be on or off\n"); return false; } }
        else if (a == "--dump-bg")              { p.dump_bg = true; }
        else if (a == "--dump-tex")             { p.dump_tex = true; }
        else if (a == "--bg-only")              { p.bg_only = true; p.dump_bg = true; }
        else if (a == "--retopo")               { const char* g=need(a.c_str()); if (!g) return false;
                                                  const char* f=need(a.c_str()); if (!f) return false;
                                                  const char* q=need(a.c_str()); if (!q) return false;
                                                  p.retopo=true;
                                                  if (!integer(g,p.retopo_grid) || !integer(f,p.retopo_first_faces) ||
                                                      !integer(q,p.retopo_final_faces)) return false; }
        else if (a == "--retopo-atlas")         { const char* v=need(a.c_str()); if (!v) return false;
                                                  if (!integer(v,p.retopo_atlas)) return false; }
        else if (a == "--retopo-no-weld-fill")  { p.retopo_no_weld_fill=true; }
        else if (a == "--retopo-dual-pbr")      { p.retopo_dual_pbr=true; }
        else if (a == "--retopo-workdir")       { const char* v=need(a.c_str()); if (!v) return false; p.retopo_workdir=v; }
        else if (a == "--f32")                  { p.f32 = true; }
        else if (a == "--fa-f16-kv")            { p.fa_fast = 2; }
        else if (a == "--fa-fast")              { p.fa_fast = 1; }
        else if (a == "--fa-f32")               { p.fa_fast = 0; }
        else if (a == "--no-fa")                { p.no_fa = true; }
        else if (a == "--require-gpu")          { p.require_gpu = true; }
        else if (a == "--threads")              { const char* v = need(a.c_str()); if (!v) return false; p.threads = atoi(v); }
        else if (a == "--gss")                  { const char* v = need(a.c_str()); if (!v) return false; p.gss = (float)atof(v); }
        else if (a == "--gsh")                  { const char* v = need(a.c_str()); if (!v) return false; p.gsh = (float)atof(v); p.gsh_explicit = true; }
        else if (a == "--host")                 { const char* v = need(a.c_str()); if (!v) return false; p.host = v; }
        else if (a == "--port")                 { const char* v = need(a.c_str()); if (!v) return false; p.port = atoi(v); }
        else if (a == "--voxply")               { p.voxply = true; }
        else if (a == "--dump-slat")            { p.dump_slat = true; }
        else if (!a.empty() && a[0] == '-')     { fprintf(stderr, "[trellis] unknown option: %s\n", a.c_str()); return false; }
        else if (positional == 0)               { p.image  = a; positional = 1; }
        else if (positional == 1)               { p.output = a; positional = 2; }
        else                                    { fprintf(stderr, "[trellis] unexpected argument: %s\n", a.c_str()); return false; }
    }
    if (!p.mv_sheet.empty()) {
        if (single_seed) {
            fprintf(stderr,"[trellis] use --hy2mv-seeds instead of --hy2mv-seed with --mv-sheet\n");
            return false;
        }
        if (p.tex_res!=-1 && p.tex_res!=512 && p.tex_res!=1024) {
            fprintf(stderr,"[trellis] --mv-sheet requires --tex-res 512 or 1024\n");
            return false;
        }
        if (p.sheet_order.empty()) p.sheet_order="front,right,back,left";
        const bool mesh_input = !p.coarse_mesh.empty() || !p.texture_mesh.empty();
        if (mesh_input && !p.hy2mv_seeds.empty()) {
            fprintf(stderr,"[trellis] omit --hy2mv-seeds with an existing mesh\n");
            return false;
        }
        if (!mesh_input && p.hy2mv_seeds.empty()) p.hy2mv_seeds={42,43,44,45};
        if (!hy_res) p.hy2mv_res=192;
        if (p.family == ModelFamily::HY2MV) {
            if (p.hy2mv_seeds.size()>1 && p.output.find("{seed}")==std::string::npos) {
                fprintf(stderr,"[trellis] multiple HY2MV outputs require {seed} in -o PATH\n");
                return false;
            }
        } else if (p.direct3d) {
            if (!p.res_explicit) p.set_res(512);
            if (!mv_steps) mv_steps="all";
            if (!d3d_cfg) p.d3d_cfg=4;
            if (p.d3d_mv_zbuf==ZBufMode::Environment) p.d3d_mv_zbuf=ZBufMode::Soft;
        }
        if (p.family != ModelFamily::HY2MV && p.texture) {
            if (p.tex_res<0) p.tex_res=1024;
            if (!p.remesh_res) p.remesh_res=1024;
            if (!p.tex_steps && !p.steps) p.tex_steps=4;
            p.require_mv_flow=true;
        }
    } else if (!p.sheet_order.empty() || (!p.mv_report.empty() && p.family!=ModelFamily::HY2MV) || !p.hy2mv_seeds.empty()) {
        fprintf(stderr,"[trellis] --sheet-order, --hy2mv-seeds and --mv-report require --mv-sheet\n");
        return false;
    }
    if (mv_steps && !parse_d3d_mv_steps(mv_steps, p.d3d_steps, p.d3d_mv_steps)) {
        fprintf(stderr, "[trellis] --d3d-mv-steps expects last, mid, all or unique indices in [0,%d] separated by commas\n",
                p.d3d_steps - 1);
        return false;
    }
    if ((mv_steps || mv_power_set || p.d3d_mv_shared_uncond || p.d3d_mv_zbuf != ZBufMode::Environment) &&
        (!p.direct3d || (p.mv_sheet.empty() && p.views.size() + (p.image.empty() ? 0 : 1) < 2))) {
        fprintf(stderr, "[trellis] --d3d-mv-* requires --model direct3d and 2-4 views\n");
        return false;
    }
    if (p.retopo && ((p.retopo_grid!=512 && p.retopo_grid!=1024 && p.retopo_grid!=1536) ||
                     p.retopo_first_faces<0 || p.retopo_final_faces<=0 ||
                     (p.retopo_atlas!=1024 && p.retopo_atlas!=2048 && p.retopo_atlas!=4096) ||
                     p.retopo_workdir.empty())) {
        fprintf(stderr,"[trellis] invalid retopo settings\n");
        return false;
    }
    {
        std::string error;
        if (!check_faces_compat(p, error)) { fprintf(stderr, "[trellis] %s\n", error.c_str()); return false; }
    }
    if (!p.retopo && p.retopo_no_weld_fill) {
        fprintf(stderr,"[trellis] --retopo-no-weld-fill requires --retopo\n");
        return false;
    }
    const bool dual_pbr_ok = p.retopo && p.tex_res == 512 &&
        (p.direct3d || !p.texture_mesh.empty() ||
         (p.family == ModelFamily::Trellis && p.cascade && p.hr_res == 1024));
    if (p.retopo_dual_pbr && !dual_pbr_ok) {
        fprintf(stderr,"[trellis] --retopo-dual-pbr requires --retopo and --tex-res 512 (with --model trellis --res 1024, --model direct3d, or --texture-mesh)\n");
        return false;
    }
    return true;
}

}  // namespace trellis
