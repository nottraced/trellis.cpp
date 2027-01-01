// trellis-cli: image -> 3D mesh (.glb), the TRELLIS.2 geometry pipeline in GGML.
//   trellis-cli <image.png> <out.glb> [gpu] [models_dir] [seed]
// Models are loaded/freed per stage to keep VRAM modest.
#include "trellis_model.h"
#include "trellis_debug.h"
#include "trellis_sched.h"
#include "preprocess.h"
#include "texture_flow.h"
#include "birefnet.h"   // BirefnetAllocError: the GPU->CPU->threshold fallback keys on it
#include "dinov3.h"
#include "pixal3d.h"
#include "flow_runner.h"
#include "multiview.h"
#include "mesh_io.h"
#include "mesh_quality.h"
#include "mv_sheet.h"
#include "mesh_voxelize.h"
#include "shape_encoder.h"
#include "direct3d_geom.h"
#include "direct3d_dit.h"
#include "hy2mv_pipeline.h"
#include "gguf.h"   // flow_model_resolution: read a flow's config without loading its weights
#include "ss_decoder.h"
#include "shape_decoder.h"
#include "shape_checkpoint.h"
#include "dual_grid.h"
#include "mesh_glb.h"
#include "uv_bake.h"
#include "post_log.h"
#include "tri_bvh.h"
#include "remesh_dc.h"
#include "mesh_shape.h"
#include "stb_image_write.h"
#include "trellis_run.h"
#include "retopo_process.h"
#include "bg_cache.h"
#include "ggml.h"   // proj_in_channels is read straight off the checkpoint's proj_linear weight
#include "ggml-cpu.h"   // ggml_backend_is_cpu: the BiRefNet retry only makes sense off the CPU

#include <algorithm>
#include <charconv>
#include <cstring>
#include <functional>
#include <future>
#include <memory>
#include <utility>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <random>
#include <vector>
#include <string>
#include <chrono>
#include <set>
#include <array>
#include <iomanip>
#include <locale>
#include <cmath>
#include <stdexcept>
#include <cctype>
#include <filesystem>
#include <system_error>
#ifdef __linux__
#include <sys/wait.h>
#include <spawn.h>
#include <unistd.h>
#endif

using std::vector;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
// A model owns backend storage but has no destructor. Release on failed
// graph builds / forwards as well as on normal early release between stages.
struct ModelGuard {
    trellis::Model& model;
    ~ModelGuard() { model.free(); }
};

static bool env_on(const char* name) {
    const char* value = std::getenv(name);
    return value && *value && *value != '0';
}

static int stride_env(const char* key, int fallback) {
    const char* value = std::getenv(key);
    if (!value) return fallback;
    int stride = 0;
    const auto result = std::from_chars(value, value + std::strlen(value), stride);
    if (result.ec == std::errc{} && !*result.ptr && stride > 0) return stride;
    fprintf(stderr, "[flow] ignoring invalid %s=%s\n", key, value);
    return fallback;
}

static void configure_sampler(trellis::SamplerParams& sp, const char*) {
    sp.legacy_schedule = env_on("TRELLIS_LEGACY_SCHEDULE");
    if (const char* mode = std::getenv("TRELLIS_FLOW_EXTRAP"); mode && !std::strcmp(mode, "hold"))
        sp.extrap_mode = trellis::ExtrapMode::Hold;
    sp.mv_stride = stride_env("TRELLIS_MV_STRIDE", env_on("TRELLIS_MV_ALT") ? 2 : 1);
    if (const char* mode = std::getenv("TRELLIS_MV_SKIP_MODE")) sp.mv_renorm = !std::strcmp(mode, "renorm");
}

static bool backend_is_htp(const std::string& backend) {
    if (backend.size() != 3) return false;
    return std::tolower((unsigned char)backend[0]) == 'h' &&
           std::tolower((unsigned char)backend[1]) == 't' &&
           std::tolower((unsigned char)backend[2]) == 'p';
}
// [dbg] overall stats of a flat tensor — used to compare LR vs HR shape-SLAT in decode space.
// Pixal3D's projection grid is y-up with the camera on +z (pixal3d_project_cell: image up =
// grid y). TRELLIS.2's is z-up with the front on -y, which is what the writers' (x,y,z)->(x,z,-y)
// glTF rotation assumes. Without this, Pixal3D models are written lying on their backs. The
// rotation is applied only to the final vertex arrays, after every stage that samples the voxel
// grid (remesh, PBR bake) has run in grid coordinates. det = +1, so winding is unchanged.
static void pixal3d_to_trellis_frame(vector<float>& v) {
    for (size_t i = 0; i + 2 < v.size(); i += 3) {
        const float y = v[i + 1], z = v[i + 2];
        v[i + 1] = -z;
        v[i + 2] = y;
    }
}

static void slat_stats(const char* tag, const vector<float>& v) {
    if (v.empty()) { printf("      [stats] %s EMPTY\n", tag); return; }
    double s = 0, s2 = 0; float mn = 0, mx = 0; bool first = true; size_t bad = 0;
    for (float x : v) {
        if (std::isnan(x) || std::isinf(x)) { bad++; continue; }
        s += x; s2 += (double)x * x;
        if (first) { mn = mx = x; first = false; } else { if (x < mn) mn = x; if (x > mx) mx = x; }
    }
    size_t n = v.size() - bad; double mean = n ? s / n : 0, var = n ? s2 / n - mean * mean : 0;
    printf("      [stats] %s n=%zu mean=%.4f std=%.4f min=%.3f max=%.3f nan/inf=%zu\n",
           tag, v.size(), mean, var > 0 ? std::sqrt(var) : 0.0, mn, mx, bad);
}

static const float SHAPE_MEAN[32]={0.781296f,0.018091f,-0.495192f,-0.558457f,1.060530f,0.093252f,1.518149f,-0.933218f,-0.732996f,2.604095f,-0.118341f,-2.143904f,0.495076f,-2.179512f,-2.130751f,-0.996944f,0.261421f,-2.217463f,1.260067f,-0.150213f,3.790713f,1.481266f,-1.046058f,-1.523667f,-0.059621f,2.220780f,1.621212f,0.877230f,0.567247f,-3.175944f,-3.186688f,1.578665f};
static const float SHAPE_STD[32]={5.972266f,4.706852f,5.445010f,5.209927f,5.320220f,4.547237f,5.020802f,5.444004f,5.226681f,5.683095f,4.831436f,5.286469f,5.652043f,5.367606f,5.525084f,4.730578f,4.805265f,5.124013f,5.530808f,5.619001f,5.103930f,5.417670f,5.269677f,5.547194f,5.634698f,5.235274f,6.110351f,5.511298f,6.237273f,4.879207f,5.347008f,5.405691f};
static const float TEX_MEAN[32]={3.501659f,2.212398f,2.226094f,0.251093f,-0.026248f,-0.687364f,0.439898f,-0.928075f,0.029398f,-0.339596f,-0.869527f,1.038479f,-0.972385f,0.126042f,-1.129303f,0.455149f,-1.209521f,2.069067f,0.544735f,2.569128f,-0.323407f,2.293000f,-1.925608f,-1.217717f,1.213905f,0.971588f,-0.023631f,0.106750f,2.021786f,0.250524f,-0.662387f,-0.768862f};
static const float TEX_STD[32]={2.665652f,2.743913f,2.765121f,2.595319f,3.037293f,2.291316f,2.144656f,2.911822f,2.969419f,2.501689f,2.154811f,3.163343f,2.621215f,2.381943f,3.186697f,3.021588f,2.295916f,3.234985f,3.233086f,2.260140f,2.874801f,2.810596f,3.292720f,2.674999f,2.680878f,2.372054f,2.451546f,2.353556f,2.995195f,2.379849f,2.786195f,2.775190f};

static std::vector<unsigned char> neural_cutout(const std::string& img, const std::string& models,
        int gpu, bool cpu, int& size, const std::function<const trellis::Model&()>& load, bool reference = false) {
    namespace cache = trellis::bg_cache;
    std::filesystem::path path;
    std::vector<float> logits;
    if (!env_on("TRELLIS_NO_BG_CACHE")) {
        std::string backend = trellis::g_backend;
        if (backend.empty()) {
            if (const char* e = std::getenv("TRELLIS_BACKEND")) backend = e;
        }
        path = cache::entry(img, models + "/birefnet.gguf", cpu ? "CPU" : backend + "/" + std::to_string(gpu));
        logits = cache::read(path);
        printf("      [bg-cache] %s\n", logits.empty() ? "miss" : "hit");
    }
    const bool miss = logits.empty() && !path.empty();
    auto result = trellis::birefnet_cutout(img, load, gpu < 0 ? 0 : gpu, size, logits, reference);
    if (miss && !result.empty()) cache::write(path, logits);
    return result;
}

// Shared background-removal helper (Direct3D-V3 and --texture-mesh),
// mirroring the GPU -> CPU -> threshold fallback of the main multi-view loop.
static std::vector<unsigned char> make_cutout(const std::string& img, const std::string& M,
                                              int gpu, int birefnet_mode, bool bg_on_cpu, int& cut_sz) {
    bool birefnet = birefnet_mode == 1;
    if (birefnet_mode < 0) {
        if (trellis::image_has_alpha(img)) {
            birefnet = false;
        } else {
            FILE* bf = fopen((M + "/birefnet.gguf").c_str(), "rb");
            if (bf) { fclose(bf); birefnet = true; }
            else printf("      (birefnet.gguf not found -- falling back to threshold matte)\n");
        }
    }
    if (!birefnet) return trellis::threshold_cutout(img, cut_sz);

    trellis::Model bm;
    bool bm_cpu = false;
    ModelGuard guard{bm};
    auto load_bm = [&](bool on_cpu) {
        bm.free();
        const std::string saved = trellis::g_backend;
        if (on_cpu) trellis::g_backend = "CPU";
        try { bm = trellis::Model::load(M + "/birefnet.gguf", on_cpu ? -1 : gpu); }
        catch (...) { trellis::g_backend = saved; throw; }
        trellis::g_backend = saved;
        bm_cpu = ggml_backend_is_cpu(bm.backend);
    };
    std::vector<unsigned char> cutout;
    try {
        cutout = neural_cutout(img, M, gpu, bg_on_cpu, cut_sz, [&]() -> const trellis::Model& {
            load_bm(bg_on_cpu);
            return bm;
        });
    } catch (const trellis::BirefnetAllocError& e) {
        printf("      %s\n", e.what());
        if (!bm_cpu) {
            printf("      -> retrying BiRefNet on the CPU backend (same matte, slower)\n"); fflush(stdout);
            try { cutout = neural_cutout(img, M, gpu, true, cut_sz, [&]() -> const trellis::Model& { load_bm(true); return bm; }); }
            catch (const std::exception& e2) { printf("      %s\n", e2.what()); }
        }
        if (cutout.empty()) {
            if (birefnet_mode == 1) throw;
            printf("      -> falling back to the threshold matte; bright highlights may punch holes\n"); fflush(stdout);
            cutout = trellis::threshold_cutout(img, cut_sz);
        }
    }
    return cutout;
}

struct MeshPost {
    trellis::TriBvh bvh;  // borrows the welded mesh through UV bake
    trellis::Mesh rm;
    std::vector<int32_t> kept;
    size_t filled_vertices = 0;
    std::string log;
    double weld = 0, fill = 0, bvh_time = 0, remesh = 0, clean = 0, cpu_bg = 0;
};

static void remap_weld_colors(std::vector<float>& colors, const MeshPost& post, bool same_resolution) {
    if (same_resolution && colors.size() < post.filled_vertices * 3)
        colors.resize(post.filled_vertices * 3, 0.5f);
    if (colors.size() == post.filled_vertices * 3) {
        // weld_vertices keeps first occurrences in ascending order. Compact
        // in place, including the neutral caps, exactly as the serial weld.
        for (size_t i = 0; i < post.kept.size(); ++i)
            for (size_t c = 0; c < 3; ++c)
                colors[3*i + c] = colors[3*(size_t)post.kept[i] + c];
        colors.resize(post.kept.size() * 3);
    } else colors.clear();
}

static void fill_decoded_holes(trellis::Mesh& mesh) {
    // Fill cracks before remeshing so the narrow-band in/out test is unambiguous.
    const int nh = trellis::fill_holes(mesh.verts, mesh.faces, 3e-2f);
    if (nh > 0) trellis::post_log::print("      filled %d small holes -> V=%d F=%d\n", nh, mesh.V(), mesh.F());
}

static void prepare_mesh(trellis::Mesh& mesh, int geom_res, const trellis::TrellisParams& cfg,
                         MeshPost& post, std::vector<float>* colors, std::vector<int32_t>* kept) {
    double pts = now();
    trellis::weld_vertices(mesh.verts, mesh.faces, colors,
                           1.0f / ((float)geom_res * 8.0f), kept);
    post.weld = now() - pts; pts = now();
    trellis::fill_small_holes(mesh.faces);
    post.fill = now() - pts; pts = now();
    post.bvh = trellis::TriBvh::build(mesh.verts.data(), mesh.V(), mesh.faces.data(), mesh.F());
    post.bvh_time = now() - pts; pts = now();
    int remesh_band = trellis::resolve_remesh_band(geom_res, cfg.band);
    auto& rm = post.rm;
    rm = trellis::remesh_narrow_band_dc(mesh.verts.data(), mesh.V(), mesh.faces.data(), mesh.F(),
                                         post.bvh, geom_res, remesh_band);
    post.remesh = now() - pts; pts = now();
    if (rm.F() > 0) {
        trellis::clean_mesh(rm.V(), rm.faces);
        if (!std::getenv("TRELLIS_RETOPO_KEEP_COMPONENTS")) {
            int ndrop = trellis::drop_small_components(rm.verts, rm.faces, 0.02f);
            trellis::post_log::print("  remesh postproc: dropped %d floater comps -> V=%d F=%d\n", ndrop, rm.V(), rm.F());
            trellis::post_log::flush();
        }
    }
    post.clean = now() - pts;
}

// Shared postprocess + export for all textured pipelines (TRELLIS.2, Pixal3D, Direct3D-V3,
// --texture-mesh): --dump-post, --retopo (trellis-retopo-atlas), or watertight narrow-band DC
// remesh -> QEM decimation -> optional normal map -> xatlas/box-UV PBR bake -> GLB (+ PLY).
static int export_textured_mesh(trellis::Mesh& mesh,
                                int geom_res,
                                const std::vector<std::array<int,3>>& pbr_coords,
                                const std::vector<float>& pbr6,
                                int pbr_res,
                                const std::vector<std::array<int,3>>* dual_pbr_coords,
                                const std::vector<float>* dual_pbr6,
                                int dual_pbr_res,
                                const char* dual_pbr_path,
                                std::vector<float>& colors,
                                const trellis::TrellisParams& cfg,
                                bool pix,
                                const trellis::MeshNorm* refine_norm,
                                const std::filesystem::path& retopo_driver,
                                const std::filesystem::path& retopo_run,
                                uint32_t run_seed,
                                double t0,
                                bool allow_untextured_fallback, MeshPost* prepared = nullptr) {
    namespace fs = std::filesystem;
    const std::string& outglb = cfg.output;
    const bool cascade = cfg.cascade;

    if (!cfg.dump_post.empty()) {
        trellis::weld_vertices(mesh.verts, mesh.faces, nullptr,
                               1.0f / ((float)geom_res * 8.0f));
        trellis::fill_small_holes(mesh.faces);
        trellis::TriBvh dbvh = trellis::TriBvh::build(mesh.verts.data(), mesh.V(),
                                                      mesh.faces.data(), mesh.F());
        const int dband = trellis::resolve_remesh_band(geom_res, cfg.band);
        trellis::Mesh rm = trellis::remesh_narrow_band_dc(mesh.verts.data(), mesh.V(),
                                                          mesh.faces.data(), mesh.F(),
                                                          dbvh, geom_res, dband);
        if (rm.F() > 0) {
            trellis::clean_mesh(rm.V(), rm.faces);
            trellis::drop_small_components(rm.verts, rm.faces, 0.02f);
        }
        const std::vector<float>&   dverts = rm.F() > 0 ? rm.verts : mesh.verts;
        const std::vector<int32_t>& dfaces = rm.F() > 0 ? rm.faces : mesh.faces;
        FILE* dfp = fopen(cfg.dump_post.c_str(), "wb");
        if (!dfp) { fprintf(stderr, "cannot write %s\n", cfg.dump_post.c_str()); return 1; }
        const int dV = (int)dverts.size() / 3, dFc = (int)dfaces.size() / 3;
        const int Mv = pbr6.empty() ? 0 : (int)pbr_coords.size(), res = pbr_res;
        fwrite(&dV,4,1,dfp); fwrite(&dFc,4,1,dfp); fwrite(&Mv,4,1,dfp); fwrite(&res,4,1,dfp);
        fwrite(dverts.data(),4,(size_t)dV*3,dfp);
        fwrite(dfaces.data(),4,(size_t)dFc*3,dfp);
        if (Mv) {
            for (auto& c : pbr_coords) { int xyz[3] = {c[0],c[1],c[2]}; fwrite(xyz,4,3,dfp); }
            fwrite(pbr6.data(),4,(size_t)Mv*6,dfp);
        }
        fclose(dfp);
        printf("[7/7] cleaned dump -> %s (V=%d F=%d%s, PBR=%d @res%d)\n",
               cfg.dump_post.c_str(), dV, dFc,
               rm.F() > 0 ? " remeshed" : " raw (remesh empty)", Mv, res);
        printf("done in %.1fs -> %s\n", now() - t0, cfg.dump_post.c_str());
        return 0;
    }

    printf("[7/7] write %s\n", outglb.c_str());
    bool textured = false;
    if (!pbr6.empty()) {
        const bool boxuv = !cfg.xatlas;
        const int T = cfg.tex >= 0 ? cfg.tex : (cascade ? 2048 : 1024);
        auto dump_post = [&](const char* path) {
            FILE* dfp = fopen(path,"wb");
            if (!dfp) return false;
            const int dV=mesh.V(), dFc=mesh.F(), Mv=(int)pbr_coords.size(), res=pbr_res;
            bool ok=fwrite(&dV,4,1,dfp)==1 && fwrite(&dFc,4,1,dfp)==1 &&
                    fwrite(&Mv,4,1,dfp)==1 && fwrite(&res,4,1,dfp)==1 &&
                    fwrite(mesh.verts.data(),4,(size_t)dV*3,dfp)==(size_t)dV*3 &&
                    fwrite(mesh.faces.data(),4,(size_t)dFc*3,dfp)==(size_t)dFc*3;
            for (const auto& c : pbr_coords) {
                int xyz[3]={c[0],c[1],c[2]};
                ok=fwrite(xyz,4,3,dfp)==3 && ok;
            }
            ok=fwrite(pbr6.data(),4,(size_t)Mv*6,dfp)==(size_t)Mv*6 && ok;
            ok=fclose(dfp)==0 && ok;
            return ok;
        };
        if (const char* dp=std::getenv("TRELLIS_DUMP_POST")) {
            if (!dump_post(dp)) {
                fprintf(stderr,"[trellis] failed writing POST dump %s\n",dp);
                return 1;
            }
            printf("      [dump] post-stage inputs -> %s\n",dp);
        }
        fs::path retopo_post;
        if (cfg.retopo) {
#if defined(__linux__) || defined(_WIN32)
            retopo_post=retopo_run/"source.post";
            if (!dump_post(retopo_post.string().c_str())) {
                fprintf(stderr,"[trellis] failed writing retopo POST %s\n",retopo_post.string().c_str());
                return 1;
            }
            printf("      [retopo] POST and intermediates -> %s\n",retopo_run.string().c_str());
#endif
        }
        if (dual_pbr_path && *dual_pbr_path && dual_pbr_coords && dual_pbr6 && !dual_pbr6->empty()) {
            FILE* dfp = fopen(dual_pbr_path, "wb");
            if (!dfp) {
                fprintf(stderr, "[trellis] cannot open dual PBR dump %s\n", dual_pbr_path);
                return 1;
            }
            int dV = mesh.V(), dFc = mesh.F(), Mv = (int)dual_pbr_coords->size(), res = dual_pbr_res;
            bool ok = fwrite(&dV,4,1,dfp)==1 && fwrite(&dFc,4,1,dfp)==1 &&
                      fwrite(&Mv,4,1,dfp)==1 && fwrite(&res,4,1,dfp)==1 &&
                      fwrite(mesh.verts.data(),4,(size_t)dV*3,dfp)==(size_t)dV*3 &&
                      fwrite(mesh.faces.data(),4,(size_t)dFc*3,dfp)==(size_t)dFc*3;
            for (const auto& c : *dual_pbr_coords) {
                int xyz[3] = {c[0],c[1],c[2]};
                ok = fwrite(xyz,4,3,dfp)==3 && ok;
            }
            ok = fwrite(dual_pbr6->data(),4,dual_pbr6->size(),dfp)==dual_pbr6->size() && ok;
            ok = fclose(dfp)==0 && ok;
            if (!ok) {
                fprintf(stderr, "[trellis] failed writing dual PBR dump %s\n", dual_pbr_path);
                return 1;
            }
            printf("      [dump] secondary PBR on the same geometry -> %s\n", dual_pbr_path);
        }
        if (std::getenv("TRELLIS_STOP_AFTER_POST_DUMP")) return 0;
        if (cfg.retopo) {
#if defined(__linux__) || defined(_WIN32)
            const fs::path quad_glb=retopo_run/"model.glb";
            std::vector<std::string> args={retopo_driver.string(),"--from-post",retopo_post.string(),
                quad_glb.string(),std::to_string(cfg.retopo_grid),
                std::to_string(cfg.retopo_first_faces),std::to_string(cfg.retopo_final_faces),
                std::to_string(cfg.retopo_atlas)};
            if (cfg.retopo_no_weld_fill) args.emplace_back("--no-weld-fill");
#ifdef _WIN32
            std::vector<std::pair<std::wstring,std::wstring>> child_env={
                {L"TEMP",retopo_run.wstring()},{L"TMP",retopo_run.wstring()},
                {L"TRELLIS_RETOPO_SEED",std::to_wstring(run_seed)},
                {L"TRELLIS_RETOPO_COPYRIGHT",trellis::retopo_process::wide(cfg.copyright)},
                {L"TRELLIS_RETOPO_PBR_POST",L""}};
            if (cfg.retopo_dual_pbr && dual_pbr_path)
                child_env.emplace_back(L"TRELLIS_RETOPO_PBR_POST",
                    trellis::retopo_process::wide(dual_pbr_path));
            int status=1;
            try {
                status=trellis::retopo_process::run(retopo_driver,
                    {args.begin()+1,args.end()},child_env);
            } catch (const std::exception& error) {
                fprintf(stderr,"[trellis] cannot launch retopo driver: %s\n",error.what());
                return 1;
            }
            const bool stage_ok=status==0;
#else
            std::vector<char*> raw;
            for (auto& arg:args) raw.push_back(arg.data());
            raw.push_back(nullptr);
            extern char **environ;
            std::vector<std::string> child_env;
            for (char** entry=environ;*entry;++entry) {
                const std::string value(*entry);
                if (value.rfind("TMPDIR=",0)!=0 &&
                    value.rfind("TRELLIS_RETOPO_SEED=",0)!=0 &&
                    value.rfind("TRELLIS_RETOPO_COPYRIGHT=",0)!=0 &&
                    value.rfind("TRELLIS_RETOPO_PBR_POST=",0)!=0)
                    child_env.push_back(value);
            }
            child_env.push_back("TMPDIR="+retopo_run.string());
            child_env.push_back("TRELLIS_RETOPO_SEED="+std::to_string(run_seed));
            child_env.push_back("TRELLIS_RETOPO_COPYRIGHT="+cfg.copyright);
            if (cfg.retopo_dual_pbr && dual_pbr_path) child_env.push_back(std::string("TRELLIS_RETOPO_PBR_POST=")+dual_pbr_path);
            std::vector<char*> env_raw;
            for (auto& value:child_env) env_raw.push_back(value.data());
            env_raw.push_back(nullptr);
            pid_t child=0;
            const int launch=posix_spawn(&child,retopo_driver.c_str(),nullptr,nullptr,
                                         raw.data(),env_raw.data());
            if (launch!=0) {
                fprintf(stderr,"[trellis] cannot launch retopo driver: %d\n",launch);
                return 1;
            }
            int status=0;
            const bool stage_ok=waitpid(child,&status,0)>=0 && WIFEXITED(status) &&
                                WEXITSTATUS(status)==0;
#endif
            if (!stage_ok ||
                !fs::is_regular_file(quad_glb) ||
                !fs::is_regular_file(retopo_run/"model.retopo-accepted.json")) {
                fprintf(stderr,"[trellis] retopo failed; diagnostics in %s\n",retopo_run.string().c_str());
                return 1;
            }
            std::error_code ec;
            fs::path destination=fs::absolute(outglb);
            fs::create_directories(destination.parent_path(),ec);
            if (ec) {
                fprintf(stderr,"[trellis] cannot create output directory: %s\n",ec.message().c_str());
                return 1;
            }
#ifdef _WIN32
            const fs::path staged=destination.string()+".retopo-staged-"+
                                  std::to_string(GetCurrentProcessId());
#else
            const fs::path staged=destination.string()+".retopo-staged-"+std::to_string(getpid());
#endif
            fs::copy_file(quad_glb,staged,fs::copy_options::overwrite_existing,ec);
            if (ec) {
                fprintf(stderr,"[trellis] cannot stage retopo GLB: %s\n",ec.message().c_str());
                fs::remove(staged);
                return 1;
            }
#ifdef _WIN32
            if (!MoveFileExW(staged.c_str(),destination.c_str(),
                             MOVEFILE_REPLACE_EXISTING|MOVEFILE_WRITE_THROUGH))
                ec=std::error_code(GetLastError(),std::system_category());
#else
            fs::rename(staged,destination,ec);
#endif
            if (ec) {
                fprintf(stderr,"[trellis] cannot publish retopo GLB: %s\n",ec.message().c_str());
                fs::remove(staged);
                return 1;
            }
            printf("done in %.1fs -> %s (quad audit: %s)\n",now()-t0,
                   outglb.c_str(),(retopo_run/"model.retopo-accepted.json").string().c_str());
            return 0;
#endif
        }
        const double pt0 = now();
        MeshPost local;
        MeshPost& post = prepared ? *prepared : local;
        if (!prepared) prepare_mesh(mesh, geom_res, cfg, post, colors.empty() ? nullptr : &colors, nullptr);
        auto& bvh = post.bvh;
        auto& rm = post.rm;
        double dt_decim = 0, dt_post_decim = 0, dt_nrm_bvh = 0, dt_uv = 0, dt_glb = 0;
        double pts = now();
        const std::vector<float>& sverts = rm.F() > 0 ? rm.verts : mesh.verts;
        const std::vector<int32_t>& sfaces = rm.F() > 0 ? rm.faces : mesh.faces;
        std::vector<float> dv, dp; std::vector<int32_t> df;
        if (cfg.decim > 0) {
            trellis::decimate_cluster(sverts, (int)sverts.size()/3, sfaces, (int)sfaces.size()/3, {}, cfg.decim, dv, df, dp);
            dt_decim = now() - pts; pts = now();
        } else if (cfg.decim == 0) {
            dv = sverts; df = sfaces;
            dt_decim = now() - pts; pts = now();
        } else {
            const int qem_target = trellis::qem_face_target(cfg);
            printf("  QEM simplify: F=%d -> target %d faces%s\n", (int)sfaces.size()/3, qem_target,
                   cfg.faces > 0 ? "" : " (default)");
            fflush(stdout);
            trellis::decimate_qem(sverts, (int)sverts.size()/3, sfaces, (int)sfaces.size()/3,
                                  qem_target, dv, df);
            dt_decim = now() - pts; pts = now();
            if (!std::getenv("TRELLIS_QEM_PRESERVE_TOPOLOGY") &&
                !std::getenv("TRELLIS_QEM_COLLISION_GUARD")) {
                trellis::weld_vertices(dv, df, nullptr, 1.0f / ((float)geom_res * 8.0f));
                trellis::fill_small_holes(df);
            }
            if (!std::getenv("TRELLIS_RETOPO_KEEP_COMPONENTS")) {
                int ndrop2 = trellis::drop_small_components(dv, df, 0.03f);
                if (ndrop2) { printf("  decimated postproc: dropped %d more comps -> F=%d\n", ndrop2, (int)df.size()/3); fflush(stdout); }
            }
            dt_post_decim = now() - pts; pts = now();
        }
        if (std::getenv("TRELLIS_RETOPO_SHAPE_REPAIR")) {
            float minimum_angle = 1.0f;
            if (const char* setting = std::getenv("TRELLIS_RETOPO_SHAPE_MIN_ANGLE")) {
                char* end = nullptr;
                minimum_angle = std::strtof(setting, &end);
                if (end == setting || *end || !std::isfinite(minimum_angle) ||
                    minimum_angle <= 0.0f || minimum_angle > 30.0f) {
                    fprintf(stderr,"[trellis] invalid TRELLIS_RETOPO_SHAPE_MIN_ANGLE\n");
                    return 1;
                }
            }
            float maximum_move = 0.001f;
            if (const char* setting = std::getenv("TRELLIS_RETOPO_SHAPE_MAX_MOVE")) {
                char* end = nullptr;
                maximum_move = std::strtof(setting, &end);
                if (end == setting || *end || !std::isfinite(maximum_move) ||
                    maximum_move <= 0.0f || maximum_move > 0.01f) {
                    fprintf(stderr,"[trellis] invalid TRELLIS_RETOPO_SHAPE_MAX_MOVE\n");
                    return 1;
                }
            }
            auto flipped = trellis::flip_skinny_triangles(dv,df,minimum_angle);
            auto smoothed = trellis::smooth_skinny_triangles(dv,df,minimum_angle,maximum_move);
            printf("  shape repair: flips=%d moved=%d collision_rejections=%d max_displacement=%.9g\n",
                   flipped.flips,smoothed.moved,
                   flipped.collision_rejections+smoothed.collision_rejections,
                   smoothed.maximum_displacement);
        }
        const int dV = (int)dv.size()/3, dF = (int)df.size()/3;
        trellis::TriBvh nbvh;
        trellis::NormalSource nsrc;
        pts = now();
        if (cfg.normal_map && rm.F() > 0) {
            const double tn0 = now();
            nbvh = trellis::TriBvh::build(rm.verts.data(), rm.V(), rm.faces.data(), rm.F());
            nsrc = trellis::NormalSource{&nbvh, rm.verts.data(), rm.faces.data(), 32.0f / (float)geom_res};
            printf("  normal map: BVH over the remeshed shell (F=%d) in %.1fs\n", rm.F(), now() - tn0);
            fflush(stdout);
        } else if (cfg.normal_map) {
            printf("  normal map: skipped (remesh empty, no dense shell to bake from)\n");
        }
        dt_nrm_bvh = now() - pts; pts = now();
        const trellis::NormalSource* nsp = nsrc.ok() ? &nsrc : nullptr;
        trellis::VoxelPbr vox{&pbr_coords, &pbr6, pbr_res, &bvh, mesh.verts.data(), mesh.faces.data(), cfg.project_pbr};
        const std::vector<float> no_vp;
        trellis::BakedMesh bm = boxuv ? trellis::uv_box_project(dv, dV, df, dF, no_vp, T, &vox, nsp)
                                      : trellis::uv_bake(dv, dV, df, dF, no_vp, T, &vox, nsp, cfg.dense_uv, cfg.uv_pad);
        if (!boxuv && !bm.ok()) bm = trellis::uv_chart_project(dv, dV, df, dF, no_vp, T, &vox, nsp);
        dt_uv = now() - pts; pts = now();
        if (bm.ok()) {
            if (pix) pixal3d_to_trellis_frame(bm.verts);
            if (refine_norm) trellis::restore_mesh_transform(bm.verts, *refine_norm);
            if (!trellis::write_glb_textured(outglb.c_str(), bm.verts.data(), (int64_t)bm.verts.size()/3, bm.uv.data(),
                                        bm.faces.data(), (int64_t)bm.faces.size()/3, bm.base.data(), bm.mr.data(), bm.T,
                                        /*double_sided=*/rm.F() == 0, run_seed,
                                        cfg.copyright.empty() ? nullptr : cfg.copyright.c_str(),
                                        /*use_webp=*/cfg.webp != 0,
                                        bm.nrm.empty() ? nullptr : bm.nrm.data(),
                                        bm.tangents.empty() ? nullptr : bm.tangents.data(), cfg.tex_seed))
                throw std::runtime_error("failed to write textured GLB: " + outglb);
            dt_glb = now() - pts;
            printf("  [post-time] weld=%.2fs fill=%.2fs bvh=%.2fs remesh=%.2fs clean=%.2fs decim=%.2fs post_decim=%.2fs nrm_bvh=%.2fs uv=%.2fs glb=%.2fs total=%.2fs\n",
                   post.weld, post.fill, post.bvh_time, post.remesh, post.clean, dt_decim, dt_post_decim, dt_nrm_bvh, dt_uv, dt_glb, now() - pt0 + post.cpu_bg);
            fflush(stdout);
            static const bool dump_tex_env = []() {
                const char* e = std::getenv("TRELLIS_DUMP_TEX");
                return e && e[0] && e[0] != '0';
            }();
            const bool write_png_dump = cfg.dump_tex || dump_tex_env;
            std::string tex_note;
            if (write_png_dump) {
                std::string tex = outglb.substr(0, outglb.find_last_of('.')) + "_base.png";
                stbi_write_png(tex.c_str(), bm.T, bm.T, 4, bm.base.data(), bm.T*4);
                tex_note += ", +" + tex;
                const auto mr = outglb.substr(0, outglb.find_last_of('.')) + "_mr.png";
                if (stbi_write_png(mr.c_str(), bm.T, bm.T, 4, bm.mr.data(), bm.T*4))
                    tex_note += ", +" + mr;
                else fprintf(stderr, "cannot write %s\n", mr.c_str());
                if (!bm.nrm.empty()) {
                    std::string ntex = outglb.substr(0, outglb.find_last_of('.')) + "_normal.png";
                    stbi_write_png(ntex.c_str(), bm.T, bm.T, 4, bm.nrm.data(), bm.T*4);
                    tex_note += ", +normal map";
                }
            } else if (!bm.nrm.empty()) {
                tex_note += ", +normal map";
            }
            textured = true;
            printf("      textured GLB (atlas %d%s)\n", bm.T, tex_note.c_str());
        } else printf("      uv_bake failed; falling back to vertex colors\n");
    }
    if (cfg.retopo && !textured) {
        fprintf(stderr,"[trellis] textured POST unavailable for retopo\n");
        return 1;
    }
    if (!allow_untextured_fallback) {
        if (!textured) {
            fprintf(stderr, "[trellis] UV bake failed for textured export\n");
            return 1;
        }
        printf("done in %.1fs -> %s\n", now() - t0, outglb.c_str());
        return 0;
    }
    if (pix) pixal3d_to_trellis_frame(mesh.verts);
    if (refine_norm) trellis::restore_mesh_transform(mesh.verts, *refine_norm);
    if (!textured)
        trellis::write_glb(outglb.c_str(), mesh.verts.data(), mesh.V(), mesh.faces.data(), mesh.F(),
                           colors.empty() ? nullptr : colors.data(), run_seed,
                           cfg.copyright.empty() ? nullptr : cfg.copyright.c_str());
    std::string ply = outglb.substr(0, outglb.find_last_of('.')) + ".ply";
    trellis::write_ply(ply.c_str(), mesh.verts.data(), mesh.V(), mesh.faces.data(), mesh.F(), colors.empty() ? nullptr : colors.data());
    printf("done in %.1fs -> %s (+ %s)\n", now() - t0, outglb.c_str(), ply.c_str());
    return 0;
}

struct RgbCutout {
    vector<unsigned char> pixels;
    int side = 0;
};

static vector<RgbCutout> mesh_cutouts(const vector<trellis::ViewSpec>& views,
                                       const trellis::TrellisParams& cfg, bool bg_on_cpu) {
    vector<RgbCutout> rgb(views.size());
    for (size_t i = 0; i < views.size(); ++i) {
        if (views[i].canvas) {
            const auto& c = *views[i].canvas;
            vector<float> alpha(c.side*c.side);
            for (size_t j=0; j<alpha.size(); ++j) alpha[j] = c.rgba[4*j+3] / 255.f;
            rgb[i].pixels = trellis::alpha_to_cutout(c.rgba.data(), c.side, c.side, alpha, rgb[i].side);
        } else rgb[i].pixels = make_cutout(views[i].image, cfg.models, cfg.gpu, cfg.birefnet, bg_on_cpu, rgb[i].side);
        if (rgb[i].pixels.empty()) throw std::runtime_error("cannot preprocess RGB view " + views[i].image);
    }
    return rgb;
}

// Texture an arbitrary normalized Z-up mesh in [-0.5, 0.5]^3 using TRELLIS.2's
// shape_enc + tex_flow + tex_dec pipeline, then hand off to export_textured_mesh.
static int texture_arbitrary_mesh(trellis::Mesh mesh, int geom_res, const trellis::TrellisParams& cfg,
                                  const vector<trellis::ViewSpec>& views, const vector<RgbCutout>& rgb,
                                  const std::filesystem::path& retopo_driver,
                                  const std::filesystem::path& retopo_run,
                                  uint32_t run_seed, double t0) {
    const std::string& M = cfg.models;
    const int gpu = cfg.gpu;
    const bool F32 = cfg.f32;
    std::mt19937 rng(cfg.tex_seed < 0 ? run_seed : uint32_t(cfg.tex_seed));
    std::normal_distribution<float> randn(0.f, 1.f);
    auto noise = [&](size_t n) { vector<float> v(n); for (auto& x : v) x = randn(rng); return v; };

    {
        int ndrop = trellis::drop_small_components(mesh.verts, mesh.faces, 0.005f);
        if (ndrop) printf("      dropped %d tiny floater comps -> V=%d F=%d\n", ndrop, mesh.V(), mesh.F());
        int nh = trellis::fill_holes(mesh.verts, mesh.faces, 3e-2f);
        if (nh) printf("      filled %d small holes -> V=%d F=%d\n", nh, mesh.V(), mesh.F());
    }

    int tex_res = cfg.tex_res > 0 ? cfg.tex_res : (cfg.hr_res >= 1024 ? 1024 : 512);
    if (tex_res != 512 && tex_res != 1024) tex_res = 512;

    const bool multi = views.size() > 1;
    auto encode_and_decode_pbr = [&](int tres, trellis::ShapeLatent& out_enc, std::vector<float>& out_pbr) -> bool {
        printf("[tex 1/4] voxelize mesh to flexible dual grid @res%d (V=%d F=%d)\n", tres, mesh.V(), mesh.F());
        trellis::SurfaceVisibility visibility;
        auto voxelize = [&](int res) {
            return trellis::mesh_to_flexible_dual_grid(mesh.verts.data(), mesh.V(), mesh.faces.data(),
                mesh.F(), res, false, 1.f, .2f, .01f, multi ? &visibility : nullptr);
        };
        trellis::DualGrid dg = voxelize(tres);
        if (dg.coords.empty()) {
            fprintf(stderr, "[trellis] mesh_to_flexible_dual_grid produced no voxels\n");
            return false;
        }
        printf("      dual-grid surface voxels @res%d = %zu\n", tres, dg.coords.size());

        printf("[tex 2/4] FlexiDualGrid shape_enc -> shape SLAT\n");
        {
            trellis::Model m = trellis::Model::load(M + "/shape_enc.gguf", gpu);
            try { out_enc = trellis::shape_encode(m, dg); } catch (...) { m.free(); throw; }
            m.free();
        }
        printf("      encoded SLAT tokens @res%d (grid %d) = %zu (fine=%zu)\n",
               tres, tres / 16, out_enc.coords.size(), out_enc.fine_coords.size());

        if (tres == 1024 && cfg.tex_res <= 0 && !cfg.retopo_dual_pbr && (int)out_enc.coords.size() > cfg.max_tokens) {
            printf("      %zu tokens > max_tokens (%d); retrying texturing @res512\n", out_enc.coords.size(), cfg.max_tokens);
            tres = 512;
            tex_res = 512;
            dg = voxelize(tres);
            trellis::Model m = trellis::Model::load(M + "/shape_enc.gguf", gpu);
            try { out_enc = trellis::shape_encode(m, dg); } catch (...) { m.free(); throw; }
            m.free();
            printf("      encoded SLAT tokens @res512 = %zu (fine=%zu)\n", out_enc.coords.size(), out_enc.fine_coords.size());
        }

        vector<float> weights;
        if (multi) weights = trellis::texture_view_weights(dg, visibility, out_enc.coords, views);
        visibility = {};
        dg = {};
        printf("[tex 3/4] DINOv3@%d + texture SLAT flow + PBR decode (views=%zu)\n", tres, views.size());
        vector<vector<float>> conditions;
        {
            trellis::Model dm = trellis::Model::load(M + "/dinov3.gguf", gpu);
            ModelGuard dino_guard{dm};
            for (const auto& cutout : rgb) {
                auto chw = trellis::normalize_cutout(cutout.pixels, cutout.side, tres);
                conditions.push_back(trellis::dinov3_encode(dm, chw, tres));
            }
        }
        const int Lc = (int)(conditions.front().size() / 1024);
        const int tN = (int)out_enc.coords.size();
        vector<float> slat_norm((size_t)32 * tN);
        for (int n = 0; n < tN; ++n)
            for (int c = 0; c < 32; ++c)
                slat_norm[(size_t)c + 32 * n] = (out_enc.feats[(size_t)c + 32 * n] - SHAPE_MEAN[c]) / SHAPE_STD[c];

        vector<float> texlat;
        {
            const std::string tflow = M + (tres == 1024 ? "/tex_flow_1024.gguf" : "/tex_flow_512.gguf");
            trellis::Model m = trellis::Model::load(tflow, gpu);
            ModelGuard flow_guard{m};
            trellis::DiTParams p; p.in_ch = 64; p.out_ch = 32; p.d_cond = 1024; p.cast_f32 = F32;
            // Recompute cross-attention K/V instead of archiving ~765 MiB per 1024 view.
            p.cache_cross_kv = !multi;
            std::unique_ptr<trellis::DitRunner> run(trellis::make_sparse_runner(m, p, out_enc.coords, Lc));
            trellis::FlowFwd fwd = [&](const vector<float>& st, float ts, const trellis::FlowCond& c) {
                vector<float> x64((size_t)64 * tN);
                for (int n = 0; n < tN; ++n) {
                    for (int k = 0; k < 32; ++k) x64[(size_t)k + 64 * n] = st[(size_t)k + 32 * n];
                    for (int k = 0; k < 32; ++k) x64[(size_t)32 + k + 64 * n] = slat_norm[(size_t)k + 32 * n];
                }
                return run->forward(x64, ts, c);
            };
            trellis::SamplerParams sp; sp.steps = trellis::stage_steps(cfg.tex_steps, cfg.steps); sp.guidance_strength = 1.0f; sp.guidance_rescale = 0.0f; sp.gi0 = 0.6f; sp.gi1 = 0.9f; sp.rescale_t = 3.0f;
            configure_sampler(sp, "TEX");
            printf("      [tex] steps=%d gs=%.2f (tokens=%d)\n", sp.steps, sp.guidance_strength, tN); fflush(stdout);
            sp.mv_stride = 1; // every mesh condition participates at every step
            texlat = trellis::sample_mesh_texture(fwd, noise((size_t)32 * tN), conditions, weights, sp);
            run.reset(); m.free();
        }
        for (int n = 0; n < tN; ++n)
            for (int c = 0; c < 32; ++c)
                texlat[(size_t)c + 32 * n] = texlat[(size_t)c + 32 * n] * TEX_STD[c] + TEX_MEAN[c];

        const int Mv = (int)out_enc.fine_coords.size();
        {
            trellis::Model decoder = trellis::Model::load(M + "/tex_dec.gguf", gpu);
            ModelGuard decoder_guard{decoder};
            out_pbr = trellis::tex_decode(decoder, texlat, out_enc.coords, out_enc.subs);
            decoder.free();
            if (out_pbr.size() != (size_t)Mv * 6) throw std::runtime_error("texture voxel count differs from guide");
            trellis::decode_pbr_range(out_pbr, cfg.late_pbr_clamp);
        }
        std::vector<std::vector<uint8_t>>().swap(out_enc.subs);
        printf("      PBR voxels=%d @res%d\n", Mv, tres);
        return true;
    };

    const auto texture_rng = rng;
    trellis::ShapeLatent enc;
    vector<float> pbr6;
    if (!encode_and_decode_pbr(tex_res, enc, pbr6)) return 1;

    const std::string retopo_dual_post = (retopo_run / "dual-high.post").string();
    const char* dual_pbr_path = cfg.retopo_dual_pbr ? retopo_dual_post.c_str() : std::getenv("TRELLIS_DUMP_DUAL_PBR_POST");
    trellis::ShapeLatent enc_dual;
    vector<float> dual_pbr6;
    if (dual_pbr_path && *dual_pbr_path) {
        if (tex_res != 512) {
            fprintf(stderr, "[trellis] dual PBR requires --tex-res 512 for primary PBR (got %d)\n", tex_res);
            return 1;
        }
        rng = texture_rng;
        printf("[tex dual] decoding secondary 1024 PBR volume on the same geometry\n");
        if (!encode_and_decode_pbr(1024, enc_dual, dual_pbr6)) return 1;
    }

    printf("[tex 4/4] postprocess + %s -> %s\n",
           cfg.retopo ? "gated quad retopology + exact-UV atlas" : "watertight remesh + UV PBR bake",
           cfg.output.c_str());
    vector<float> no_colors;
    return export_textured_mesh(mesh, geom_res, enc.fine_coords, pbr6, tex_res,
                                dual_pbr6.empty() ? nullptr : &enc_dual.fine_coords,
                                dual_pbr6.empty() ? nullptr : &dual_pbr6,
                                1024, dual_pbr_path, no_colors, cfg,
                                /*pix=*/false, /*refine_norm=*/nullptr,
                                retopo_driver, retopo_run, run_seed, t0,
                                /*allow_untextured_fallback=*/false);
}

static trellis::HY2MVPipelineParams coarse_params(const trellis::TrellisParams& cfg) {
    trellis::HY2MVPipelineParams hp;
    hp.models_dir = cfg.hy2mv_models.empty() ? cfg.models : cfg.hy2mv_models;
    hp.gpu = cfg.gpu;
    hp.steps = cfg.hy2mv_steps;
    hp.guidance = cfg.hy2mv_cfg;
    hp.octree_resolution = cfg.hy2mv_res;
    return hp;
}

// Run Direct3D-V3 sparse voxel geometry pipeline (+ optional TRELLIS.2 PBR texturing).
static int run_direct3d_pipeline(const trellis::TrellisParams& cfg,
                                 const vector<trellis::ViewSpec>& views,
                                 const std::string& requested_backend,
                                 const std::filesystem::path& retopo_driver,
                                 const std::filesystem::path& retopo_run,
                                 uint32_t run_seed, double t0,
                                 trellis::SheetRun* sheet = nullptr) {
    const std::string& M = cfg.models;
    const int gpu = cfg.gpu;
    const bool F32 = cfg.f32;
    const bool bg_on_cpu = backend_is_htp(requested_backend);
    const int target_res = cfg.cascade ? cfg.hr_res : 512;

    printf("[d3d 1/4] preprocess reference image(s)\n");
    const bool multi = views.size() > 1;
    trellis::D3DMultiView mv;
    if (multi) {
        mv.steps = cfg.d3d_mv_steps;
        if (mv.steps.empty()) mv.steps.push_back(cfg.d3d_steps - 1);
        mv.shared_uncond = cfg.d3d_mv_shared_uncond;
        for (const auto& view : views) mv.yaw.push_back((int)view.az_deg);
        printf("[d3d-mv] views=%zu mv_steps=[", views.size());
        for (size_t i = 0; i < mv.steps.size(); ++i) printf("%s%d", i ? "," : "", mv.steps[i]);
        printf("] power=%g uncond=%s\n", cfg.d3d_mv_power, mv.shared_uncond ? "shared" : "per-view");
    }
    auto rgb = mesh_cutouts(views, cfg, bg_on_cpu);
    RgbCutout geom_front;
    if (!cfg.geom_image.empty()) {
        printf("      using --geom-image %s for Direct3D-V3 geometry\n", cfg.geom_image.c_str());
        geom_front.pixels = make_cutout(cfg.geom_image, M, gpu, cfg.birefnet, bg_on_cpu, geom_front.side);
        if (geom_front.pixels.empty()) return 1;
    }
    if (multi) for (size_t i = 0; i < views.size(); ++i)
        printf("[d3d-mv] view %zu az=%d image=%s\n", i, mv.yaw[i], views[i].image.c_str());

    // Stage 1: Obtain aligned coarse mesh in Direct3D-V3 Y-up space (+X right, +Y up, +Z front).
    trellis::Mesh cur_mesh;
    if (!cfg.coarse_mesh.empty()) {
        printf("[d3d 2/4] load coarse mesh %s\n", cfg.coarse_mesh.c_str());
        std::string err;
        if (!trellis::load_mesh(cfg.coarse_mesh, cur_mesh, err)) {
            fprintf(stderr, "[d3d] %s\n", err.c_str());
            return 1;
        }
        printf("      coarse mesh V=%d F=%d\n", cur_mesh.V(), cur_mesh.F());
    } else if (!cfg.hy2mv_models.empty()) {
        const uint32_t hseed = cfg.hy2mv_seed >= 0 ? (uint32_t)cfg.hy2mv_seed : run_seed;
        printf("[d3d 2/4] generate Stage-1 coarse mesh via native HY2MV Turbo (%s)\n", cfg.hy2mv_models.c_str());
        auto hp = coarse_params(cfg);
        hp.seed = hseed;
        // Direct in-memory Y-up handoff matching GLB coordinates (no intermediate file).
        if (sheet) {
            trellis::hy2mv_candidates(hp, views, cfg.hy2mv_seeds, [&](uint32_t seed, trellis::Mesh candidate) {
                if (!candidate.F() || !candidate.V())
                    throw std::runtime_error("empty HY2MV mesh for seed "+std::to_string(seed));
                const auto m = trellis::measure_mesh(candidate, views);
                printf("[rank] seed=%u mean=%.5f min=%.5f outside=%.5f bottom=%.5f major=%d score=%.9g\n",
                       seed,m.mean_iou,m.min_iou,m.outside,m.low,m.major,m.score());
                if (sheet->consider(m)) cur_mesh = std::move(candidate);
                sheet->write(cfg,run_seed,"ranking");
            });
            printf("[rank] winner=%u score=%.9g\n",cfg.hy2mv_seeds.at(sheet->best),sheet->scores.at(sheet->best).score());
            sheet->write(cfg,run_seed,"geometry");
        } else cur_mesh = trellis::hy2mv_run_stage1(hp, views);
        if (cur_mesh.V() == 0 || cur_mesh.F() == 0) {
            fprintf(stderr, "[d3d] HY2MV Turbo Stage-1 produced an empty mesh\n");
            return 1;
        }
        printf("      HY2MV coarse mesh V=%d F=%d (Y-up direct)\n", cur_mesh.V(), cur_mesh.F());
    } else {
        printf("[d3d 2/4] generate Stage-1 coarse mesh via TRELLIS.2 res-512\n");
        std::mt19937 rng(run_seed);
        std::normal_distribution<float> randn(0.f, 1.f);
        auto noise = [&](size_t n) { vector<float> v(n); for (auto& x : v) x = randn(rng); return v; };

        vector<float> chw = trellis::normalize_cutout(rgb[0].pixels, rgb[0].side, 512);
        vector<float> cond;
        {
            trellis::Model dm = trellis::Model::load(M + "/dinov3.gguf", gpu);
            try { cond = trellis::dinov3_encode(dm, chw, 512); } catch (...) { dm.free(); throw; }
            dm.free();
        }
        const int Lc = (int)(cond.size() / 1024);
        vector<float> neg(cond.size(), 0.0f);

        vector<std::array<int, 3>> coords;
        {
            trellis::Model m = trellis::Model::load(M + "/ss_flow.gguf", gpu);
            ModelGuard flow_guard{m};
            trellis::DiTParams p; p.in_ch = 8; p.out_ch = 8; p.d_cond = 1024; p.cast_f32 = F32;
            p.allow_const_neg = cfg.gss != 1.0f;
            std::unique_ptr<trellis::DitRunner> run(trellis::make_dense_runner(m, p, 16, Lc));
            trellis::FlowFwd fwd = [&](const vector<float>& x, float ts, const trellis::FlowCond& c) { return run->forward(x, ts, c); };
            trellis::SamplerParams sp; sp.steps = trellis::stage_steps(cfg.ss_steps, cfg.steps); sp.guidance_strength = cfg.gss; sp.guidance_rescale = 0.7f; sp.gi0 = 0.6f; sp.gi1 = 1.0f; sp.rescale_t = 5.0f;
            configure_sampler(sp, "SS");
            printf("      [ss] steps=%d gs=%.2f\n", sp.steps, sp.guidance_strength); fflush(stdout);
            vector<float> z = trellis::sample_flow(fwd, noise(8 * 4096),
                                                   trellis::FlowCond(cond.data()), trellis::FlowCond(neg.data()), sp);
            run.reset(); m.free();
            vector<float> zdec(8 * 4096);
            for (int c = 0; c < 8; ++c) for (int sp2 = 0; sp2 < 4096; ++sp2) zdec[(size_t)c * 4096 + sp2] = z[c + 8 * sp2];
            const std::string saved_backend = trellis::g_backend;
            const bool ss_dec_on_cpu = backend_is_htp(requested_backend);
            if (ss_dec_on_cpu) trellis::g_backend = "CPU";
            trellis::Model d = trellis::Model::load(M + "/ss_dec.gguf", ss_dec_on_cpu ? -1 : gpu);
            trellis::g_backend = saved_backend;
            vector<float> logits = trellis::ss_decode(d, zdec); d.free();
            coords = trellis::ss_coords(logits, 64, 32);
        }
        if (coords.empty()) { fprintf(stderr, "[d3d] Stage-1 SS produced no voxels\n"); return 1; }

        vector<float> slat_dn;
        {
            const int n = (int)coords.size();
            trellis::Model m = trellis::Model::load(M + "/shape_flow_512.gguf", gpu);
            ModelGuard flow_guard{m};
            trellis::DiTParams p; p.in_ch = 32; p.out_ch = 32; p.d_cond = 1024; p.cast_f32 = F32;
            p.allow_const_neg = cfg.gsh != 1.0f;
            std::unique_ptr<trellis::DitRunner> run(trellis::make_sparse_runner(m, p, coords, Lc));
            trellis::FlowFwd fwd = [&](const vector<float>& x, float ts, const trellis::FlowCond& c) { return run->forward(x, ts, c); };
            trellis::SamplerParams sp; sp.steps = trellis::stage_steps(cfg.shape_steps, cfg.steps); sp.guidance_strength = cfg.gsh; sp.guidance_rescale = 0.5f; sp.gi0 = 0.6f; sp.gi1 = 1.0f; sp.rescale_t = 3.0f;
            configure_sampler(sp, "SHAPE");
            printf("      [shape] steps=%d gs=%.2f (tokens=%d)\n", sp.steps, sp.guidance_strength, n); fflush(stdout);
            vector<float> sn = trellis::sample_flow(fwd, noise((size_t)32 * n),
                                                    trellis::FlowCond(cond.data()), trellis::FlowCond(neg.data()), sp);
            run.reset(); m.free();
            slat_dn.resize(sn.size());
            for (int i = 0; i < n; ++i)
                for (int c = 0; c < 32; ++c)
                    slat_dn[(size_t)c + 32 * i] = sn[(size_t)c + 32 * i] * SHAPE_STD[c] + SHAPE_MEAN[c];
        }
        {
            trellis::Model m = trellis::Model::load(M + "/shape_dec.gguf", gpu);
            trellis::ShapeOut so = trellis::shape_decode(m, slat_dn, coords, 512);
            m.free();
            cur_mesh = trellis::dual_grid_to_mesh(so);
        }
        // Remesh the raw TRELLIS.2 Stage-1 dual-grid decode into a clean exterior shell so
        // Direct3D-V3 does not waste patches on internal walls or cavities.
        {
            trellis::fill_holes(cur_mesh.verts, cur_mesh.faces, 3e-2f);
            trellis::weld_vertices(cur_mesh.verts, cur_mesh.faces, nullptr, 1.0f / (512.0f * 8.0f));
            trellis::fill_small_holes(cur_mesh.faces);
            trellis::TriBvh sbvh = trellis::TriBvh::build(cur_mesh.verts.data(), cur_mesh.V(),
                                                          cur_mesh.faces.data(), cur_mesh.F());
            trellis::Mesh srm = trellis::remesh_narrow_band_dc(cur_mesh.verts.data(), cur_mesh.V(),
                                                               cur_mesh.faces.data(), cur_mesh.F(),
                                                               sbvh, 512, 1);
            if (srm.F() > 0) {
                trellis::clean_mesh(srm.V(), srm.faces);
                trellis::drop_small_components(srm.verts, srm.faces, 0.02f);
                cur_mesh = std::move(srm);
            }
        }
        // Convert TRELLIS.2 Z-up (x, y, z) -> Direct3D-V3 Y-up (x, z, -y).
        for (int i = 0; i < cur_mesh.V(); ++i) {
            float oy = cur_mesh.verts[3 * i + 1], oz = cur_mesh.verts[3 * i + 2];
            cur_mesh.verts[3 * i + 1] = oz;
            cur_mesh.verts[3 * i + 2] = -oy;
        }
        printf("      Stage-1 coarse mesh V=%d F=%d\n", cur_mesh.V(), cur_mesh.F());
    }

    // Stage 2: Direct3D-V3 cascade (512 [-> 1024 [-> 1536]]).
    const int all_stages[3] = { 512, 1024, 1536 };
    printf("[d3d 3/4] Direct3D-V3 latent-free voxel cascade up to %d^3\n", target_res);
    for (int st : all_stages) {
        if (st > target_res) break;
        const std::string ckpt = M + "/d3dv3_" + std::to_string(st) + ".gguf";
        trellis::Model m = trellis::Model::load(ckpt, gpu);
        ModelGuard dit_guard{m};
        trellis::D3DParams p = trellis::parse_d3d_config(m);
        p.cast_f32 = F32;
        if (cfg.d3d_steps > 0) p.steps = cfg.d3d_steps;
        if (cfg.d3d_cfg >= 0.0f) p.guidance_scale = cfg.d3d_cfg;

        vector<std::array<float, 3>> normals;
        vector<std::array<float, 4>> visibility;
        mv.coords = trellis::d3d_mesh_patches(cur_mesh, p.resolution, p.patch_size, cfg.d3d_max_tokens,
                                               multi ? &normals : nullptr, multi ? &visibility : nullptr, cfg.d3d_mv_zbuf);
        const auto& patch_coords = mv.coords;
        if (multi) {
            mv.weights.resize(normals.size());
            for (size_t j = 0; j < normals.size(); ++j)
                mv.weights[j] = trellis::d3d_view_weights(normals[j], mv.yaw, cfg.d3d_mv_power,
                                                         visibility.empty() ? nullptr : &visibility.at(j));
        }
        printf("      stage %d^3: depth=%d C_dec=%d patches=%zu (max_tokens=%d) image=%d\n",
               p.resolution, p.depth, p.decoder_hidden_size, patch_coords.size(), cfg.d3d_max_tokens, p.image_size);
        fflush(stdout);

        mv.contexts.clear();
        {
            trellis::Model dm = trellis::Model::load(M + "/dinov3_vithplus.gguf", gpu);
            ModelGuard dino_guard{dm};
            for (size_t v = 0; v < views.size(); ++v) {
                const auto& geom = v == 0 && !geom_front.pixels.empty() ? geom_front : rgb[v];
                auto chw = trellis::normalize_cutout_direct3d(geom.pixels, geom.side, p.image_size);
                mv.contexts.push_back(trellis::dinov3_vithplus_encode(dm, chw, p.image_size));
                if (mv.contexts.back().size() != mv.contexts.front().size())
                    throw std::runtime_error("d3d: inconsistent view context lengths");
            }
        }
        const auto& cond = mv.contexts.front();
        const int Lc = (int)(cond.size() / p.context_dim);
        vector<float> uncond(cond.size(), 0.0f);

        trellis::D3DRunner runner(m, p, patch_coords, Lc);
        vector<float> sdf = trellis::d3d_sample_x0(runner, p, cond.data(), uncond.data(), run_seed,
                                                   multi ? &mv : nullptr);
        m.free();

        cur_mesh = trellis::d3d_sparse_mc(sdf, patch_coords, p.resolution, p.patch_size, p.mc_threshold);
        printf("      stage %d^3 mesh: V=%d F=%d\n", p.resolution, cur_mesh.V(), cur_mesh.F());
    }

    // Convert Direct3D-V3 Y-up -> TRELLIS Z-up canonical cube [-0.5, 0.5]^3.
    trellis::MeshNorm d3d_norm;
    if (!trellis::normalize_mesh_trellis(cur_mesh, d3d_norm)) {
        fprintf(stderr, "[d3d] Direct3D-V3 produced a degenerate mesh\n");
        return 1;
    }

    if (cfg.texture) {
        printf("[d3d 4/4] texturing Direct3D-V3 mesh via TRELLIS.2 PBR pipeline\n");
        if (sheet) sheet->write(cfg,run_seed,"texture");
        const auto stage = cfg.texture_stage();
        const int remesh = cfg.remesh_res ? cfg.remesh_res : target_res;
        printf("      texture models=%s remesh=%d\n", stage.models.c_str(), remesh);
        // Release per-view DINO embeddings before loading the texture flow.
        mv = {};
        return texture_arbitrary_mesh(std::move(cur_mesh), remesh, stage, views, rgb,
                                      retopo_driver, retopo_run, run_seed, t0);
    }

    int ndrop = trellis::drop_small_components(cur_mesh.verts, cur_mesh.faces, 0.005f);
    if (ndrop) printf("      dropped %d tiny floater comps -> V=%d F=%d\n", ndrop, cur_mesh.V(), cur_mesh.F());
    printf("[d3d 4/4] write clay mesh %s\n", cfg.output.c_str());
    trellis::write_glb(cfg.output.c_str(), cur_mesh.verts.data(), cur_mesh.V(),
                       cur_mesh.faces.data(), cur_mesh.F(), nullptr, run_seed,
                       cfg.copyright.empty() ? nullptr : cfg.copyright.c_str());
    printf("done in %.1fs -> %s (V=%d F=%d)\n", now() - t0, cfg.output.c_str(), cur_mesh.V(), cur_mesh.F());
    return 0;
}

// The `resolution` a flow GGUF embeds in trellis.config_json, read from the metadata only (no
// weight upload). Only the reference-compatible multi-view presets (ref-z / ref-x) need it:
// the reference normalises sparse coords by the flow model's resolution, not the coords' grid.
static int flow_model_resolution(const std::string& path) {
    gguf_init_params gp{}; gp.no_alloc = true; gp.ctx = nullptr;
    gguf_context* g = gguf_init_from_file(path.c_str(), gp);
    if (!g) return 0;
    int res = 0;
    const int64_t k = gguf_find_key(g, "trellis.config_json");
    if (k >= 0) {
        const std::string js = gguf_get_val_str(g, k);
        const size_t at = js.find("\"resolution\"");
        if (at != std::string::npos) {
            const size_t c = js.find(':', at);
            if (c != std::string::npos) res = std::atoi(js.c_str() + c + 1);
        }
    }
    gguf_free(g);
    return res;
}

// The conditioning of one stage: one positive per view (view 0 = the primary image) and the
// shared all-zero negative.
struct CondSet {
    std::vector<const float*> pos;
    const float* neg = nullptr;
    int lc = 0;
};

// Quantize fine coords @src_res to the HR token grid (hr_res/16) with the reference's adaptive
// token-budget backoff: start at hr_target and step -128 while the unique token count would reach
// max_tok, never below the floor (1024 for targets >= 1024, else 512). The floor resolution is
// always quantized before stopping, so coords and decode resolution stay consistent.
//
// The two families quantize DIFFERENTLY, and it matters far more than it looks.
// TRELLIS.2 floors `u * grid` -- a cell quantizer, and the coords only feed RoPE, where a
// half-cell offset is a smooth reparameterization. Pixal3D rounds `u * (grid - 1)`, because for
// it the token index ALSO selects which projection-grid node the token samples the image at, and
// that grid is the endpoint-inclusive linspace(-1, 1, grid): rounding to the nearest node is what
// keeps the pixel-aligned sample registered. (Pixal3D's own sample_shape_slat_cascade still
// carries the TRELLIS.2 form, but run() never calls it -- that dead helper is what this port
// originally followed.)
//
// Using the wrong one is not a smooth warp but a step function: at grid 64 it moves 25% of
// coordinates a full cell along each axis, in stripes of period 8, so 58% of tokens are
// misregistered on at least one axis. A cell is 16 res-1024 voxels -- one ViT-L/16 patch at
// S=1024. The silhouette survives on the global tokens; the fine detail does not, and the decode
// comes out speckled.
static std::vector<std::array<int,3>> quantize_with_backoff(const std::vector<std::array<int,3>>& fine,
                                                            int src_res, int hr_target, int max_tok,
                                                            bool pix, int& hr_res_out) {
    const int floor_res = hr_target >= 1024 ? 1024 : 512;
    int hr_res = hr_target;
    for (;;) {
        const int gi = hr_res / 16;          // integral grid (ref's hr_resolution//16)
        const float g = pix ? (float)(gi - 1) : (float)gi;
        const float sr = (float)src_res;
        auto qz = [&](float c) { return pix ? (int)lrintf((c + 0.5f) / sr * g)
                                           : (int)((c + 0.5f) / sr * g); };
        std::set<std::array<int,3>> q;
        for (auto& c : fine) q.insert({ qz((float)c[0]), qz((float)c[1]), qz((float)c[2]) });
        if ((int)q.size() < max_tok || hr_res <= floor_res) {
            printf("      fine coords @res%d=%d -> quantized @res%d (grid %d) = %d tokens\n",
                   src_res, (int)fine.size(), hr_res, gi, (int)q.size());
            hr_res_out = hr_res;
            return std::vector<std::array<int,3>>(q.begin(), q.end());
        }
        printf("      res%d (grid %d) -> %d tokens >= %d, backing off -128\n",
               hr_res, gi, (int)q.size(), max_tok);
        hr_res = std::max(floor_res, hr_res - 128);
    }
}

static void check_texture_models(const trellis::TrellisParams& cfg) {
    if (!cfg.texture_models.empty() || !cfg.mv_sheet.empty()) {
        // Fail before the expensive geometry pass if the separate PBR bundle is incomplete.
        const int res = cfg.tex_res > 0 ? cfg.tex_res : (cfg.texture_stage().cascade ? 1024 : 512);
        for (const std::string& file : std::vector<std::string>{
                "shape_enc.gguf", "dinov3.gguf", "tex_dec.gguf", "tex_flow_" + std::to_string(res) + ".gguf"}) {
            const auto path = std::filesystem::path(cfg.texture_models.empty() ? cfg.models : cfg.texture_models) / file;
            if (!std::filesystem::is_regular_file(path))
                throw std::runtime_error("missing texture model: " + path.string());
        }
    }
}

// Keep the generated Y-up mesh intact for ranking. GLB export expects Z-up input.
static void save_hy2mv(const trellis::Mesh& mesh, const std::string& path, uint32_t seed,
                       const std::string& copyright) {
    if (!mesh.V() || !mesh.F()) throw std::runtime_error("empty HY2MV mesh");
    const auto zup = trellis::hy2mv_yup_to_trellis_zup(mesh);
    if (!trellis::write_glb(path.c_str(), zup.verts.data(), zup.V(), zup.faces.data(), zup.F(),
                            nullptr, seed, copyright.empty() ? nullptr : copyright.c_str()))
        throw std::runtime_error("cannot write HY2MV candidate: "+path);
}

int trellis_run(const trellis::TrellisParams& settings) {
    auto cfg = settings;
    trellis::ShapeCheckpoint checkpoint;
    const bool reuse = !cfg.load_shape.empty();
    if (reuse || !cfg.save_shape.empty()) {
        const bool ok_1024 = cfg.cascade && cfg.hr_res == 1024 && cfg.tex_res == 1024;
        const bool ok_512  = !cfg.cascade && (cfg.tex_res <= 0 || cfg.tex_res == 512);
        if (cfg.family != trellis::ModelFamily::Trellis || cfg.direct3d || !cfg.texture ||
            !cfg.refine_mesh.empty() || !cfg.texture_mesh.empty() || cfg.bg_only ||
            (!ok_1024 && !ok_512) || (reuse && !cfg.save_shape.empty()))
            throw std::runtime_error("use one of --save-shape/--load-shape with TRELLIS.2 image input at --res 512 or --res 1024 --tex-res 1024");
        if (reuse) {
            std::ifstream in(cfg.load_shape, std::ios::binary);
            checkpoint.read(in);
            const uint32_t expected_res = ok_1024 ? 1024u : 512u;
            if (checkpoint.res != expected_res)
                throw std::runtime_error("shape checkpoint resolution mismatch with requested --res");
            if (cfg.seed && cfg.seed != checkpoint.seed)
                throw std::runtime_error("shape seed mismatch; change only --tex-seed on replay");
            cfg.seed = checkpoint.seed;
            if (cfg.tex_seed < 0) cfg.tex_seed = checkpoint.tex_seed;
            else checkpoint.noise.clear();
        }
    }
    namespace fs = std::filesystem;
    fs::path retopo_driver, retopo_run;
    if (cfg.retopo) {
#if !defined(__linux__) && !defined(_WIN32)
        fprintf(stderr,"[trellis] native retopo launch is supported on Linux and Windows\n");
        return 1;
#else
        if (!cfg.texture || cfg.bg_only || std::getenv("TRELLIS_STOP_AFTER_POST_DUMP")) {
            fprintf(stderr,"[trellis] retopo needs textured generation through the POST stage\n");
            return 1;
        }
        if ((cfg.retopo_grid!=512 && cfg.retopo_grid!=1024 && cfg.retopo_grid!=1536) ||
            cfg.retopo_first_faces<0 || cfg.retopo_final_faces<=0 ||
            (cfg.retopo_atlas!=1024 && cfg.retopo_atlas!=2048 && cfg.retopo_atlas!=4096)) {
            fprintf(stderr,"[trellis] invalid retopo settings\n");
            return 1;
        }
        std::error_code ec;
#ifdef _WIN32
        retopo_driver=trellis::retopo_process::executable_directory()/"trellis-retopo-atlas.exe";
        const bool driver_available=fs::is_regular_file(retopo_driver,ec);
#else
        retopo_driver=fs::canonical("/proc/self/exe",ec).parent_path()/"trellis-retopo-atlas";
        const bool driver_available=!ec && access(retopo_driver.c_str(),X_OK)==0;
#endif
        if (ec || !driver_available) {
            fprintf(stderr,"[trellis] retopo driver unavailable: %s\n",retopo_driver.string().c_str());
            return 1;
        }
        const fs::path root=fs::absolute(cfg.retopo_workdir);
        fs::create_directories(root,ec);
        if (ec) {
            fprintf(stderr,"[trellis] cannot create retopo workdir: %s\n",ec.message().c_str());
            return 1;
        }
#ifdef _WIN32
        std::random_device random;
        bool created=false;
        for (int attempt=0;attempt<64 && !created;++attempt) {
            const uint64_t nonce=(uint64_t(random())<<32)|random();
            retopo_run=root/("run-"+std::to_string(nonce));
            created=fs::create_directory(retopo_run,ec);
            if (ec && ec!=std::errc::file_exists) break;
            ec.clear();
        }
        if (!created) {
            fprintf(stderr,"[trellis] cannot create retopo run directory: %s\n",ec.message().c_str());
            return 1;
        }
#else
        std::string pattern=(root/"run-XXXXXX").string();
        std::vector<char> mutable_pattern(pattern.begin(),pattern.end());
        mutable_pattern.push_back('\0');
        const char* created=mkdtemp(mutable_pattern.data());
        if (!created) {
            fprintf(stderr,"[trellis] cannot create retopo run directory\n");
            return 1;
        }
        retopo_run=created;
#endif
#endif
    }
    // Unbuffered, not line-buffered: MSVCRT treats _IOLBF as full buffering, which
    // swallows stage progress when piped (e.g. under Lemonade) if the process crashes.
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (cfg.tex_seed >= 0) printf("[trellis] texture seed %lld\n", (long long)cfg.tex_seed);
    uint32_t run_seed = cfg.seed;
    if (run_seed == 0) {
        std::random_device rd;
        run_seed = (uint32_t(rd()) << 16) ^ uint32_t(rd()) ^
                   uint32_t(std::chrono::high_resolution_clock::now().time_since_epoch().count());
        if (run_seed == 0) run_seed = 1;
        fprintf(stderr, "[trellis] generating model with seed %u (auto)\n", run_seed);
    } else {
        fprintf(stderr, "[trellis] generating model with seed %u\n", run_seed);
    }
    // Publish the cross-module flags this run wants (modules read them with an env fallback).
    const bool F32 = cfg.f32; trellis::g_sparse_cast_f32 = F32;  // f16 default (rope bug was the real issue)
    trellis::g_no_fa = cfg.no_fa;
    // CLI flags win over environment switches and the HTP-specific fast default.
    std::string requested_backend = cfg.backend;
    if (requested_backend.empty()) {
        if (const char* e = std::getenv("TRELLIS_BACKEND")) requested_backend = e;
    }
    const bool fa_f32_env = std::getenv("TRELLIS_FA_F32") != nullptr;
    const bool fa_fast_env = std::getenv("TRELLIS_FA_FAST") != nullptr;
    const bool fa_auto_htp = cfg.fa_fast < 0 && !fa_f32_env && !fa_fast_env &&
                             backend_is_htp(requested_backend);
    if (cfg.fa_fast >= 0) {
        trellis::g_fa_fast = cfg.fa_fast;
    } else if (fa_f32_env) {
        trellis::g_fa_fast = 0;
    } else if (fa_fast_env) {
        trellis::g_fa_fast = 1;
    } else {
        // An empty requested backend is genuinely auto-selected later by Model::load;
        // leave the policy unresolved so sdpa can inspect that model's actual backend.
        trellis::g_fa_fast = requested_backend.empty() ? -1 : (fa_auto_htp ? 1 : 0);
    }
    trellis::g_require_gpu = cfg.require_gpu;
    trellis::g_cpu_threads = cfg.threads;
    trellis::g_backend = cfg.backend;
    trellis::set_verbose(cfg.verbose);
    trellis::set_sched_mode(cfg.sched);
    trellis::set_vulkan_fallback_mode(cfg.vulkan_fallback);
    if (!cfg.no_fa) {
        if (trellis::g_fa_fast < 0) {
            fprintf(stderr, "[trellis] FlashAttention precision: auto (F16 fast on HTP; BF16/F32 otherwise)\n");
        } else {
            fprintf(stderr, "[trellis] FlashAttention precision: %s%s\n",
                    trellis::g_fa_fast == 2 ? "F16 K/V + F32 accumulation" :
                    trellis::g_fa_fast == 1 ? "F16 fast" : "BF16 K/V + F32 accumulation",
                    fa_auto_htp ? " (HTP default)" : "");
        }
    }
    const std::string& outglb = cfg.output;
    const std::string& M = cfg.models;
    const int gpu = cfg.gpu;
    const bool pix = cfg.family == trellis::ModelFamily::Pixal3D;
    std::vector<trellis::ViewSpec> views;
    trellis::BlendParams blend;
    {
        std::string err;
        if (!trellis::resolve_views(cfg, views, err) || !trellis::blend_params_of(cfg, blend, err)) {
            fprintf(stderr, "[trellis] %s\n", err.c_str());
            return 1;
        }
    }
    if (!cfg.coarse_candidates.empty()) {
        cfg.coarse_mesh=trellis::rank_meshes(cfg.coarse_candidates,views);
        if (cfg.rank_only) return 0;
        cfg.coarse_candidates.clear();
    }
    auto aliases = [](const fs::path& a, const fs::path& b) {
        return fs::absolute(a).lexically_normal()==fs::absolute(b).lexically_normal() ||
               (fs::exists(a) && fs::exists(b) && fs::equivalent(a,b));
    };
    if (cfg.family == trellis::ModelFamily::HY2MV && cfg.mv_sheet.empty()) {
        auto hp = coarse_params(cfg);
        hp.seed = cfg.hy2mv_seed >= 0 ? uint32_t(cfg.hy2mv_seed) : run_seed;
        const double start=now();
        if (!cfg.mv_report.empty() && (views.size()!=1 || views[0].az_deg!=0 ||
            aliases(cfg.mv_report,views[0].image) || aliases(cfg.mv_report,cfg.output)))
            throw std::invalid_argument("single-view report requires a front image and distinct paths");
        auto mesh=trellis::hy2mv_run_stage1(hp,views);
        save_hy2mv(mesh,cfg.output,hp.seed,cfg.copyright);
        if (!cfg.mv_report.empty()) {
            // A photo without a separable mask is still a valid single-view input.
            // Report no score rather than inventing side views or losing the GLB.
            std::ofstream out(cfg.mv_report,std::ios::binary);
            out.imbue(std::locale::classic());
            out << "{\"seed\":" << hp.seed << ",\"front_iou\":";
            try {
                auto quality=trellis::measure_mesh(mesh,views);
                out << std::setprecision(9) << quality.mean_iou;
            } catch (const std::runtime_error& e) {
                out << "null,\"warning\":" << trellis::json_cli_string(e.what());
            }
            out << "}\n";
            out.close();
            if (!out) throw std::runtime_error("cannot write --mv-report: "+cfg.mv_report);
        }
        printf("done in %.1fs -> %s (V=%d F=%d)\n",now()-start,cfg.output.c_str(),mesh.V(),mesh.F());
        return 0;
    }
    // Standalone arbitrary-mesh texturing mode (--texture-mesh).
    auto texture_existing_mesh = [&](double t0) {
        trellis::Mesh mesh;
        std::string err;
        if (!trellis::load_mesh(cfg.texture_mesh, mesh, err)) {
            fprintf(stderr, "[trellis] %s\n", err.c_str());
            return 1;
        }
        trellis::MeshNorm tnorm;
        if (!trellis::normalize_mesh_trellis(mesh, tnorm)) {
            fprintf(stderr, "[trellis] --texture-mesh: degenerate mesh: %s\n", cfg.texture_mesh.c_str());
            return 1;
        }
        // A textured GLB duplicates vertices at UV seams. Reconnect coincident
        // positions before component filtering so individual charts survive.
        trellis::weld_vertices(mesh.verts, mesh.faces, nullptr, 1e-6f);
        auto rgb = mesh_cutouts(views, cfg, backend_is_htp(requested_backend));
        const auto stage = cfg.texture_stage();
        const int geom_res = cfg.remesh_res ? cfg.remesh_res :
            (cfg.cascade ? cfg.hr_res : (cfg.tex_res > 0 ? cfg.tex_res : 512));
        return texture_arbitrary_mesh(std::move(mesh), geom_res, stage, views, rgb,
                                      retopo_driver, retopo_run, run_seed, t0);
    };

    if (!cfg.mv_sheet.empty()) {
        const auto& input_mesh = cfg.texture_mesh.empty() ? cfg.coarse_mesh : cfg.texture_mesh;
        if (!input_mesh.empty() && (aliases(input_mesh,cfg.output) ||
            (!cfg.mv_report.empty() && aliases(input_mesh,cfg.mv_report))))
            throw std::invalid_argument("use distinct input mesh, GLB and report paths");
        if (cfg.output.empty() || aliases(cfg.mv_sheet,cfg.output) ||
            (!cfg.mv_report.empty() && (aliases(cfg.mv_report,cfg.output) || aliases(cfg.mv_report,cfg.mv_sheet))))
            throw std::invalid_argument("use distinct sheet, GLB and report paths");
        trellis::SheetRun sheet;
        const double start=now();
        try {
            printf("[sheet] prepare %s order=%s\n",cfg.mv_sheet.c_str(),cfg.sheet_order.c_str());
            views=trellis::prepare_sheet(cfg.mv_sheet,cfg.sheet_order,sheet);
        } catch (const std::invalid_argument& e) {
            sheet.write(cfg,run_seed,"error",e.what());
            fprintf(stderr,"[sheet] %s\n",e.what());
            return 2;
        }
        if (cfg.family == trellis::ModelFamily::HY2MV) {
            const auto output_for = [&](uint32_t seed) {
                std::string file=cfg.output;
                const auto token=file.find("{seed}");
                if (token!=std::string::npos) file.replace(token,6,std::to_string(seed));
                return file;
            };
            for (auto seed : cfg.hy2mv_seeds) {
                const auto path=output_for(seed);
                if (fs::exists(path) || (!cfg.mv_report.empty() && aliases(path,cfg.mv_report)))
                    throw std::invalid_argument("candidate path in use: "+path);
            }
            sheet.write(cfg,run_seed,"prepared");
            try {
                trellis::hy2mv_candidates(coarse_params(cfg),views,cfg.hy2mv_seeds,
                    [&](uint32_t seed, trellis::Mesh mesh) {
                        auto quality=trellis::measure_mesh(mesh,views);
                        save_hy2mv(mesh,output_for(seed),seed,cfg.copyright);
                        sheet.consider(quality);
                        sheet.write(cfg,run_seed,"ranking");
                    });
                sheet.write(cfg,run_seed,"complete");
                return 0;
            } catch (const std::exception& e) {
                sheet.write(cfg,run_seed,"error",e.what());
                throw;
            }
        }
        sheet.write(cfg,run_seed,"prepared");
        // A newly created report may resolve to the output through a directory
        // symlink or case folding on Windows.
        if (!cfg.mv_report.empty() && aliases(cfg.mv_report,cfg.output))
            throw std::invalid_argument("report and output refer to the same file");
        try {
            if (std::getenv("TRELLIS_STOP_AFTER_POST_DUMP") || std::getenv("TRELLIS_DUMP_DUAL_PBR_POST"))
                throw std::invalid_argument("unset POST stop and dual PBR overrides for --mv-sheet");
            if (cfg.texture) check_texture_models(cfg);
            if (!cfg.texture_mesh.empty()) {
                sheet.write(cfg,run_seed,"texture");
                const int rc=texture_existing_mesh(start);
                sheet.write(cfg,run_seed,rc ? "error" : "complete",rc ? "texturing failed, see stderr" : "");
                return rc;
            }
            const auto need_model = [](const fs::path& path) {
                if (!fs::is_regular_file(path)) throw std::runtime_error("missing model: "+path.string());
            };
            if (cfg.coarse_mesh.empty()) {
                for (const char* file : {"hy2mv_dinov2_giant_mv.gguf","hy2mv_dit_turbo.gguf","hy2mv_shape_vae.gguf"})
                    need_model(fs::path(cfg.hy2mv_models)/file);
            } else sheet.write(cfg,run_seed,"geometry");
            need_model(fs::path(cfg.models)/"dinov3_vithplus.gguf");
            for (int res : {512,1024,1536}) if (res<=cfg.hr_res)
                need_model(fs::path(cfg.models)/("d3dv3_"+std::to_string(res)+".gguf"));
            const int rc=run_direct3d_pipeline(cfg,views,requested_backend,retopo_driver,retopo_run,run_seed,start,&sheet);
            sheet.write(cfg,run_seed,rc ? "error" : "complete",rc ? "pipeline failed, see stderr" : "");
            return rc;
        } catch (const std::exception& e) {
            sheet.write(cfg,run_seed,"error",e.what());
            throw;
        }
    }
    check_texture_models(cfg);
    const int V = (int)views.size();
    const bool pix_mv = pix && V > 1;
    const std::string ss_path = M + (pix_mv ? "/pixal3d_ss_flow_mv.gguf" :
                                     pix ? "/pixal3d_ss_flow.gguf" : "/ss_flow.gguf");
    // Only TRELLIS.2 blends velocities. Pixal3D fuses SS inputs once before sampling.
    auto mv_on = [&](unsigned bit) { return !pix && V > 1 && (cfg.mv_stages & bit) != 0; };
    if (pix_mv) {
        if (!cfg.bg_only && !std::ifstream(ss_path, std::ios::binary)) {
            fprintf(stderr, "[trellis] Pixal3D multi-view requires a readable %s\n", ss_path.c_str());
            return 1;
        }
        if (!cfg.res_explicit) cfg.set_res(512);
        if (!cfg.cascade) {
            if (!cfg.shape_steps) cfg.shape_steps = 1;
            if (!cfg.gsh_explicit) cfg.gsh = 1.0f;
        }
        printf("[mv] Pixal3D SS averages %d views, shape and texture use view 0\n", V);
    } else if (V > 1 && cfg.texture_mesh.empty() && !cfg.direct3d && cfg.family != trellis::ModelFamily::Direct3D) {
        printf("[mv] %d views, front-axis %s, tau %.2f, yaw offset %.1f, stages%s%s%s\n", V,
               trellis::front_axis_name(blend.front), blend.temperature, blend.yaw_offset,
               (mv_on(1) && cfg.refine_mesh.empty()) ? " ss" : "", mv_on(2) ? " shape" : "", mv_on(4) ? " tex" : "");
        for (int v = 0; v < V; ++v) {
            const auto d = trellis::view_dir_grid(views[v].az_deg, views[v].el_deg, blend);
            printf("      view %d: %s  az %.1f el %.1f -> grid dir (%+.3f, %+.3f, %+.3f)\n", v,
                   views[v].image.c_str(), views[v].az_deg, views[v].el_deg, d[0], d[1], d[2]);
        }
    }

    // --model pixal3d. Everything below the conditioning — sampler schedules, guidance, the SS /
    // shape / texture decoders, the remesh and the bake — is shared with TRELLIS.2; only how the
    // image enters each DiT changes. See pixal3d.h.
    const bool cascade = cfg.cascade;
    const bool reference = cfg.reference_crop && !pix && !cfg.direct3d &&
                           cfg.family == trellis::ModelFamily::Trellis && cfg.texture_mesh.empty();
    // Both families live in ONE model directory. The flows and NAF are family-specific and carry
    // a `pixal3d_` prefix; the decoders, DINOv3 and BiRefNet are byte-identical between the two
    // and keep their plain names, so adding Pixal3D to an existing TRELLIS.2 set is 5 new files
    // rather than a second copy of everything.
    const std::string FP = pix ? "/pixal3d_" : "/";
    trellis::CameraParams cam;
    if (pix) {
        constexpr float PIXAL3D_DEFAULT_FOV = 0.8575560450553894f;   // radians (~49.13 deg)
        const float fov = cfg.fov_deg > 0.0f ? cfg.fov_deg * 3.14159265358979f / 180.0f
                                             : PIXAL3D_DEFAULT_FOV;
        // The distance is derived at 512 on purpose: the projection is resolution-independent
        // once normalized, so one camera serves both the 512 and the 1024 stages.
        cam = trellis::pixal3d_camera(fov, cfg.mesh_scale, 512, cfg.extend_pixel);
        printf("[trellis] model family: pixal3d (fov %.2f deg, distance %.4f, mesh scale %.2f, extend %d px)\n",
               fov * 180.0f / 3.14159265358979f, cam.distance, cam.mesh_scale, cfg.extend_pixel);
        if (cfg.fov_deg <= 0.0f)
            printf("      (using Pixal3D's default FOV — MoGe-2 estimation is not ported; pass"
                   " --fov if the object's perspective is noticeably wider or flatter)\n");
    }

    std::mt19937 rng(run_seed); std::normal_distribution<float> randn(0.f, 1.f);
    auto noise = [&](size_t n){ vector<float> v(n); for (auto& x : v) x = randn(rng); return v; };
    double t0 = now();

    if (!cfg.texture_mesh.empty()) return texture_existing_mesh(t0);

    // Direct3D-V3 geometry refiner mode (--model direct3d / --direct3d).
    if (cfg.family == trellis::ModelFamily::Direct3D || cfg.direct3d) {
        return run_direct3d_pipeline(cfg, views, requested_backend, retopo_driver, retopo_run, run_seed, t0);
    }

    // --refine-mesh: load and normalise the mesh up front so a bad file fails before any model
    // is loaded (docs/spec/31-mesh-refine.md).
    const bool refine = !cfg.refine_mesh.empty();
    trellis::Mesh refine_in;
    trellis::MeshNorm refine_norm;
    bool refine_encoder = false;
    if (refine) {
        std::string err;
        if (!trellis::load_mesh(cfg.refine_mesh, refine_in, err)) { fprintf(stderr, "[trellis] %s\n", err.c_str()); return 1; }
        if (!trellis::normalize_mesh_trellis(refine_in, refine_norm)) {
            fprintf(stderr, "[trellis] --refine-mesh: degenerate mesh (empty or zero extent): %s\n", cfg.refine_mesh.c_str());
            return 1;
        }
        FILE* ef = fopen((M + "/shape_enc.gguf").c_str(), "rb");
        const bool have_enc = ef != nullptr;
        if (ef) fclose(ef);
        if (cfg.refine_coords == 1 && !have_enc) {
            fprintf(stderr, "[trellis] --refine-coords encoder needs %s/shape_enc.gguf"
                            " (convert it with tools/convert.py shape_enc, or use --refine-coords voxel)\n", M.c_str());
            return 1;
        }
        refine_encoder = cfg.refine_coords == 1 || (cfg.refine_coords < 0 && have_enc);
        if (cfg.refine_coords < 0 && !have_enc)
            printf("[refine] shape_enc.gguf not found -- using voxel coords\n");
        if (cfg.retopo && cfg.refine_restore) {
            // The retopo driver writes its own GLB from the POST dump, in the grid frame.
            fprintf(stderr, "[trellis] --refine-mesh with --retopo cannot restore the input transform;"
                            " pass --refine-restore-transform off\n");
            return 1;
        }
        printf("[refine] %s: V=%d F=%d, %s coords, restore transform %s\n", cfg.refine_mesh.c_str(),
               refine_in.V(), refine_in.F(), refine_encoder ? "encoder" : "voxel", cfg.refine_restore ? "on" : "off");
    }

    // ---- [1/6] background removal, per view ----
    double st_t = now();
    double dt_bg = 0, dt_dino = 0, dt_ss = 0, dt_shape = 0, dt_shape_lr = 0, dt_shape_up = 0, dt_shape_hr = 0;
    double dt_decode = 0, dt_tex_guide = 0, dt_tex = 0;
    // BiRefNet is loaded once (lazily, on the first view that wants it) and reused. On a
    // BirefnetAllocError it is reloaded on the CPU backend (same matte, slower) and, in auto
    // mode, the threshold matte is the last resort. Model has no destructor: every exit path
    // below frees it (a leaked load used to cost the next retry its memory).
    struct ViewData { std::vector<unsigned char> cutout; int cut_sz = 0; vector<float> dino, dino1024; };
    std::vector<ViewData> vd(V);
    const bool bg_on_cpu = backend_is_htp(requested_backend);
    trellis::Model bm;
    bool bm_loaded = false, bm_cpu = false;
    ModelGuard bm_guard{bm};
    auto load_bm = [&](bool on_cpu) {
        bm.free(); bm_loaded = false;
        const std::string bg_saved_backend = trellis::g_backend;
        if (on_cpu) trellis::g_backend = "CPU";
        try { bm = trellis::Model::load(M + "/birefnet.gguf", on_cpu ? -1 : gpu); }
        catch (...) { trellis::g_backend = bg_saved_backend; throw; }
        trellis::g_backend = bg_saved_backend;
        bm_loaded = true;
        bm_cpu = ggml_backend_is_cpu(bm.backend);
    };
    for (int v = 0; v < V; ++v) {
        const std::string& img = views[v].image;
        std::vector<unsigned char>& cutout = vd[v].cutout;
        int& cut_sz = vd[v].cut_sz;
        const std::string tag = V > 1 ? ("view " + std::to_string(v + 1) + "/" + std::to_string(V) + " ") : std::string();
        bool birefnet = cfg.birefnet == 1;
        if (cfg.birefnet < 0) {
            // Auto bg-removal. A pre-matted image keeps its own alpha (threshold path uses it
            // as-is). Otherwise prefer the neural matte: the white-threshold rule reads specular
            // highlights (min(RGB)>=232) as background, and conditioning the flow on an object
            // with punched-out highlights makes it generate HOLES right there (issue #1
            // follow-ups: helmet-crest and axe-edge highlights on assets/goblin.png).
            if (trellis::image_has_alpha(img, reference)) {
                birefnet = false;
            } else {
                FILE* bf = fopen((M + "/birefnet.gguf").c_str(), "rb");
                if (bf) { fclose(bf); birefnet = true; }
                else printf("      (birefnet.gguf not found -- falling back to threshold matte;"
                            " bright highlights may punch holes)\n");
            }
        }
        if (birefnet) {
            printf("[1/6] preprocess %s%s (BiRefNet bg removal, %s)\n", tag.c_str(), img.c_str(), cascade ? "1024 cascade" : "512");
            // Full BiRefNet (Swin-L backbone + deformable-conv decoder) runs on the GPU. Cutout computed
            // once, normalized for 512 and 1024.
            // BiRefNet's small convolutions are slower and currently nondeterministic on HTP.
            // Keep other explicitly selected backends on their existing path.
            //
            // The matte needs ~0.45 GB of weights plus a ~0.9 GB compute buffer for the stage-0
            // window-attention graph (TRELLIS_DBG_ALLOC=1 prints every graph). On GPUs that cannot
            // spare that (issue #24: "birefnet alloc") the run used to die right here, even though
            // the flow stages that follow would have fit. So: GPU, then the same model on the CPU
            // backend (same output, slower), and in auto mode the threshold matte as a last resort.
            try {
                cutout = neural_cutout(img, M, gpu, bg_on_cpu || bm_cpu, cut_sz, [&]() -> const trellis::Model& {
                    if (!bm_loaded) load_bm(bg_on_cpu);
                    return bm;
                }, reference);
            } catch (const trellis::BirefnetAllocError& e) {
                printf("      %s\n", e.what());
                if (!bm_cpu) {
                    printf("      -> retrying BiRefNet on the CPU backend (same matte, slower)\n"); fflush(stdout);
                    try { cutout = neural_cutout(img, M, gpu, true, cut_sz, [&]() -> const trellis::Model& { load_bm(true); return bm; }, reference); }
                    catch (const std::exception& e2) { printf("      %s\n", e2.what()); }
                }
                if (cutout.empty()) {
                    if (cfg.birefnet == 1) throw;   // explicit --bg-removal birefnet: report, don't substitute
                    printf("      -> falling back to the threshold matte; bright highlights may punch holes\n"); fflush(stdout);
                    cutout = trellis::threshold_cutout(img, cut_sz, reference);
                }
            }
            if (cutout.empty()) return 1;
        } else {
            printf("[1/6] preprocess %s%s (%s)\n", tag.c_str(), img.c_str(), cascade ? "1024 cascade" : "512");
            cutout = trellis::threshold_cutout(img, cut_sz, reference);
            if (cutout.empty()) return 1;
        }
        printf("      [crop] %s %dx%d\n", reference ? "reference" : "legacy", cut_sz, cut_sz);
    }
    bm.free(); bm_loaded = false;
    dt_bg = now() - st_t; st_t = now();

    // --dump-bg: write the bg-removal cutout next to the output; --bg-only: stop here.
    // View 0 keeps the historical <out>_cutout.png; view i > 0 writes <out>_cutout_v<i>.png.
    if (cfg.dump_bg || cfg.bg_only) {
        for (int v = 0; v < V; ++v) {
            const std::vector<unsigned char>& cutout = vd[v].cutout;
            const int cut_sz = vd[v].cut_sz;
            const std::string cut_png = outglb.substr(0, outglb.find_last_of('.')) +
                (v == 0 ? std::string("_cutout.png") : "_cutout_v" + std::to_string(v) + ".png");
            const int cut_channels = cut_sz > 0 && cutout.size() == (size_t)cut_sz * cut_sz * 4 ? 4 : 3;
            if (cut_sz > 0 && stbi_write_png(cut_png.c_str(), cut_sz, cut_sz, cut_channels,
                                            cutout.data(), cut_sz*cut_channels))
                printf("      bg-removal cutout -> %s\n", cut_png.c_str());
            else
                fprintf(stderr, "      [warn] could not write bg-removal cutout to %s\n", cut_png.c_str());
        }
        if (cfg.bg_only) { printf("[bg-only] done (%.1fs)\n", now() - t0); return 0; }
    }

    // Raw [0,1] guides for NAF. The DINOv3 branch wants the ImageNet-normalized tensor; NAF's
    // image encoder wants the unnormalized one, so both are kept. (Only view 0 uses NAF.)
    vector<float> guide, guide1024;
    if (pix && cfg.naf) {
        guide = trellis::cutout_to_chw01(vd[0].cutout, vd[0].cut_sz, 512);
        if (cascade) guide1024 = trellis::cutout_to_chw01(vd[0].cutout, vd[0].cut_sz, 1024);
    }

    printf("[2/6] DINOv3 conditioning%s\n", V > 1 ? (" (" + std::to_string(V) + " views)").c_str() : "");
    st_t = now();
    // full token stream per view: 5 global + (S/16)^2 patches. The normalized pixel tensors are
    // per view and dropped as soon as that view is encoded.
    { trellis::Model m = trellis::Model::load(M + "/dinov3.gguf", gpu);
      try {
          for (int v = 0; v < V; ++v) {
              { vector<float> chw = trellis::normalize_cutout(vd[v].cutout, vd[v].cut_sz, 512, reference);
                vd[v].dino = trellis::dinov3_encode(m, chw, 512); }
              if (cascade && (!pix || v == 0)) {
                  vector<float> chw1024 = trellis::normalize_cutout(vd[v].cutout, vd[v].cut_sz, 1024, reference);
                  vd[v].dino1024 = trellis::dinov3_encode(m, chw1024, 1024);
              }
              if (v > 0) std::vector<unsigned char>().swap(vd[v].cutout);
          }
      } catch (...) { m.free(); throw; }
      m.free(); }
    const vector<float>& dino = vd[0].dino;
    const vector<float>& dino1024 = vd[0].dino1024;
    // TRELLIS.2 cross-attends over every token. Pixal3D cross-attends over the 5 global tokens
    // (cls + registers) only and routes the patch grid through the projection branch instead, so
    // the cross-attention context is just a prefix of the same tensor.
    constexpr size_t N_GLOBAL_FLOAT = 5 * 1024;
    vector<float> cond    = pix ? vector<float>(dino.begin(), dino.begin() + N_GLOBAL_FLOAT) : dino;
    vector<float> cond1024;
    if (cascade)
        cond1024 = pix ? vector<float>(dino1024.begin(), dino1024.begin() + N_GLOBAL_FLOAT) : dino1024;
    const int Lc = (int)(cond.size() / 1024);
    vector<float> neg(cond.size(), 0.0f);
    const int Lc1024 = cascade ? (int)(cond1024.size() / 1024) : 0;
    vector<float> neg1024(cond1024.size(), 0.0f);
    printf("      cond tokens=%d%s\n", Lc, cascade ? (" / 1024-cond tokens=" + std::to_string(Lc1024)).c_str() : "");
    slat_stats("cond_512 (DINOv3@512)", cond);
    if (cascade) slat_stats("cond_1024 (DINOv3@1024)", cond1024);
    dt_dino = now() - st_t; st_t = now();
    // Per-stage condition sets: view 0 is `cond` above; views 1.. are their full DINOv3 streams
    // for TRELLIS.2. Pixal3D builds a separate fused SS condition below.
    CondSet cs512{ { cond.data() }, neg.data(), Lc }, cs1024{ { cond1024.data() }, neg1024.data(), Lc1024 };
    for (int v = 1; !pix && v < V; ++v) {
        if ((int)(vd[v].dino.size() / 1024) != Lc || (cascade && (int)(vd[v].dino1024.size() / 1024) != Lc1024))
            throw std::runtime_error("multi-view: view " + std::to_string(v) + " has a different DINOv3 token count");
        cs512.pos.push_back(vd[v].dino.data());
        if (cascade) cs1024.pos.push_back(vd[v].dino1024.data());
    }
    // One multi-view flow run's conditioning: the stage's conds + per-token weights. `ref_res` is
    // the stage flow's own resolution, used by the ref-* presets only.
    auto make_mv = [&](const CondSet& cs, const vector<float>& w, int n_tok) {
        trellis::MultiViewCond mvc;
        for (const float* c : cs.pos) mvc.cond.push_back(trellis::FlowCond(c));
        mvc.neg = trellis::FlowCond(cs.neg);
        mvc.weights = w.data();
        mvc.n_tok = n_tok;
        return mvc;
    };
    auto log_weights = [&](const char* stage, const vector<float>& w) {
        const auto mw = trellis::mean_view_weights(w, V);
        printf("      [mv] %s mean weight per view:", stage);
        for (double x : mw) printf(" %.3f", x);
        printf("\n");
    };

    // Per-stage projection conditioning. `proj_ch` is read off the stage's own proj_linear rather
    // than guessed from a config, which also doubles as the check that a --model pixal3d run is
    // pointed at Pixal3D weights (and a --model trellis run is not).
    auto proj_ch_of = [&](const trellis::Model& m) -> int {
        ggml_tensor* w = m.try_get("blocks.0.cross_attn.proj_linear.weight");
        if (pix && !w)
            throw std::runtime_error("--model pixal3d but the checkpoint has no cross_attn.proj_linear "
                                     "(these are TRELLIS.2 weights)");
        if (!pix && w)
            throw std::runtime_error("--model trellis but the checkpoint has cross_attn.proj_linear "
                                     "(these are Pixal3D weights; pass --model pixal3d)");
        return w ? (int)w->ne[0] : 0;
    };
    // grid_res: the stage's projection grid. S / naf_out: the DINOv3 image size the stage was
    // trained on and its NAF target, both taken from the Pixal3D stage configs.
    auto build_proj = [&](int grid_res, int S, int naf_out, int proj_ch,
                          const vector<std::array<int,3>>* cds) {
        const vector<float>& dn = (S == 1024) ? dino1024 : dino;
        const vector<float>& gd = (S == 1024) ? guide1024 : guide;
        const bool want_naf = (proj_ch == 2048) && cfg.naf;
        trellis::ProjCond pc;
        if (want_naf) {
            trellis::Model nm = trellis::Model::load(M + FP + "naf.gguf", gpu);
            pc = trellis::pixal3d_proj_cond(dn, S, grid_res, proj_ch, cam, cds, &nm, &gd, naf_out);
            nm.free();
        } else {
            pc = trellis::pixal3d_proj_cond(dn, S, grid_res, proj_ch, cam, cds, nullptr, nullptr, naf_out);
        }
        printf("      proj cond: grid %d^3, image %d, %d ch%s\n", grid_res, S, proj_ch,
               proj_ch == 2048 ? (want_naf ? ", NAF upsampled" : ", NAF DISABLED") : "");
        return pc;
    };

    vector<std::array<int,3>> coords;
    // Refine: the fine coords @R come from the input mesh; no sparse-structure or LR stage runs.
    vector<std::array<int,3>> refine_fine;
    const int refine_R = cascade ? cfg.hr_res : 512;
    st_t = now();
    if (reuse) {
        printf("[3/6] sparse structure skipped (shape checkpoint)\n");
    } else if (refine) {
        printf("[3/6] voxelize the input mesh @res%d (sparse-structure flow skipped)\n", refine_R);
        const double tv = now();
        trellis::DualGrid dg = trellis::mesh_to_flexible_dual_grid(refine_in.verts.data(), refine_in.V(),
                                                                   refine_in.faces.data(), refine_in.F(),
                                                                   refine_R, /*coords_only=*/!refine_encoder);
        std::vector<float>().swap(refine_in.verts);
        std::vector<int32_t>().swap(refine_in.faces);
        printf("      %d occupied voxels @res%d (%.1fs)\n", (int)dg.coords.size(), refine_R, now() - tv);
        if (refine_encoder) {
            // The reference refiner: encode the dual grid to a shape SLAT, then let the shape
            // decoder's upsampler grow it back to fine coords @R. Only the coordinates are kept;
            // the shape SLAT itself is re-sampled from noise below.
            trellis::ShapeLatent lat;
            { trellis::Model em = trellis::Model::load(M + "/shape_enc.gguf", gpu);
              try { lat = trellis::shape_encode(em, dg); } catch (...) { em.free(); throw; }
              em.free(); }
            trellis::DualGrid().coords.swap(dg.coords);
            std::vector<float>().swap(dg.dual);
            printf("      shape SLAT encode -> %d latent voxels @res%d (%.1fs)\n", (int)lat.coords.size(), lat.grid, now() - tv);
            slat_stats("encoded mesh slat", lat.feats);
            { trellis::Model dm = trellis::Model::load(M + "/shape_dec.gguf", gpu);
              try { refine_fine = trellis::shape_upsample(dm, lat.feats, lat.coords); } catch (...) { dm.free(); throw; }
              dm.free(); }
            printf("      decoder upsample -> %d fine coords @res%d (%.1fs)\n", (int)refine_fine.size(), refine_R, now() - tv);
        } else {
            refine_fine = std::move(dg.coords);
        }
        if (refine_fine.empty()) { fprintf(stderr, "--refine-mesh: the mesh voxelized to nothing\n"); return 1; }
    } else {
    printf("[3/6] sparse-structure flow + decode\n");
    {
        trellis::Model m = trellis::Model::load(ss_path, gpu);
        ModelGuard flow_guard{m};
        trellis::DiTParams p; p.in_ch = 8; p.out_ch = 8; p.d_cond = 1024; p.cast_f32 = F32;
        p.proj_ch = proj_ch_of(m); p.proj_mode = p.proj_ch > 0;
        // The sparse-structure DiT is dense at 16^3, and Pixal3D's SS stage projects a 16^3 grid,
        // so its proj tokens line up one-to-one with the DiT tokens in the same x-major order.
        trellis::ProjCond pc;
        if (pix_mv) {
            if (p.proj_ch != 1024) throw std::runtime_error("Pixal3D MV SS requires 1024 projection channels");
            vector<trellis::Pixal3DView> inputs;
            for (int v = 0; v < V; ++v)
                inputs.push_back({vd[v].dino, trellis::pixal3d_camera_view(cam, views[v].az_deg, views[v].el_deg)});
            pc = trellis::pixal3d_ss_multiview(inputs);
        } else if (pix) pc = build_proj(16, 512, 0, p.proj_ch, nullptr);
        p.allow_const_neg = V == 1 && !pix && cfg.gss != 1.0f;
        std::unique_ptr<trellis::DitRunner> run(trellis::make_dense_runner(m, p, 16, Lc));
        trellis::FlowFwd fwd = [&](const vector<float>& x, float ts, const trellis::FlowCond& c){ return run->forward(x, ts, c); };
        trellis::SamplerParams sp; sp.steps=trellis::stage_steps(cfg.ss_steps, cfg.steps); sp.guidance_strength=cfg.gss; sp.guidance_rescale=0.7f; sp.gi0=0.6f; sp.gi1=1.0f; sp.rescale_t=5.0f;
        configure_sampler(sp, "SS");
        printf("      [ss] steps=%d gs=%.2f\n", sp.steps, sp.guidance_strength); fflush(stdout);
        vector<float> z;
        if (mv_on(1)) {
            const vector<float> w = trellis::view_weights_dense(16, views, blend);
            log_weights("ss", w);
            z = trellis::sample_flow_mv(fwd, noise(8*4096), make_mv(cs512, w, 4096), sp);  // [8,4096]
        } else {
            z = trellis::sample_flow(fwd, noise(8*4096),
                    trellis::FlowCond(pix_mv ? pc.global.data() : cond.data(), pix ? pc.proj.data() : nullptr),
                    trellis::FlowCond(neg.data(),  nullptr), sp);  // [8,4096] ne0=8
        }
        run.reset(); m.free();
        // transpose [8,L] -> torch [8,16,16,16] memory (c*4096 + sp)
        vector<float> zdec(8*4096);
        for (int c = 0; c < 8; ++c) for (int sp2 = 0; sp2 < 4096; ++sp2) zdec[(size_t)c*4096 + sp2] = z[c + 8*sp2];
        // This small decoder currently miscomputes a CONT/view-to-ADD chain on HTP.
        // Its CPU cost is negligible; other backends retain their existing placement.
        const std::string saved_backend = trellis::g_backend;
        const bool ss_dec_on_cpu = backend_is_htp(requested_backend);
        if (ss_dec_on_cpu) trellis::g_backend = "CPU";
        trellis::Model d = trellis::Model::load(M + "/ss_dec.gguf", ss_dec_on_cpu ? -1 : gpu);
        trellis::g_backend = saved_backend;
        vector<float> logits = trellis::ss_decode(d, zdec); d.free();
        coords = trellis::ss_coords(logits, 64, 32);
    }
    if (cfg.voxply) { FILE*f=fopen("out/myvox.ply","wb"); fprintf(f,"ply\nformat binary_little_endian 1.0\nelement vertex %zu\nproperty float x\nproperty float y\nproperty float z\nelement face 0\nproperty list uchar int vertex_indices\nend_header\n",coords.size()); for(auto&c:coords){float p[3]={(c[0]+0.5f)/32-0.5f,(c[1]+0.5f)/32-0.5f,(c[2]+0.5f)/32-0.5f}; fwrite(p,4,3,f);} fclose(f); }
    printf("      active voxels @res32 = %d\n", (int)coords.size());
    if (coords.empty()) { fprintf(stderr, "no voxels produced\n"); return 1; }
    }   // !refine
    dt_ss = now() - st_t; st_t = now();

    bool do_tex = cfg.texture;
    // Pixal3D publishes a single (1024) texture flow, where TRELLIS.2 publishes both. The light
    // --res 512 path has no texture model to run at all, so it degrades to geometry only.
    if (do_tex && pix && !cascade) {
        FILE* tf = fopen((M + FP + "tex_flow_512.gguf").c_str(), "rb");
        if (tf) fclose(tf);
        else { printf("      (pixal3d ships no res-512 texture flow -- writing geometry only)\n"); do_tex = false; }
    }

    // one shape SLAT flow run -> normalized [32,n] (sparse, CFG 7.5, gi[0.6,1], rescale_t 3)
    // `grid_res` is the resolution the sparse coords are expressed in — the same grid Pixal3D
    // projects for this stage — and S / naf_out are the stage's DINOv3 image size and NAF target.
    // They are ignored in TRELLIS.2 mode.
    // Multi-view: the weights live on `grid_res` (the coords' grid); the ref-* presets normalise
    // by the flow's own resolution instead (`ref_res` overrides it, for TRELLIS_MV_REF_LRBUG).
    auto shape_flow = [&](const std::string& path, const vector<std::array<int,3>>& cds,
                          const CondSet& cs, int grid_res, int S, int naf_out, int ref_res = 0) {
        const float* cnd = cs.pos[0];
        const float* ncnd = cs.neg;
        const int lc = cs.lc;
        const int n = (int)cds.size();
        trellis::Model m = trellis::Model::load(path, gpu);
        ModelGuard flow_guard{m};
        trellis::DiTParams p; p.in_ch = 32; p.out_ch = 32; p.d_cond = 1024; p.cast_f32 = F32;
        p.proj_ch = proj_ch_of(m); p.proj_mode = p.proj_ch > 0;
        trellis::ProjCond pc;
        if (pix) pc = build_proj(grid_res, S, naf_out, p.proj_ch, &cds);
        p.allow_const_neg = V == 1 && !pix && cfg.gsh != 1.0f;
        std::unique_ptr<trellis::DitRunner> run(trellis::make_sparse_runner(m, p, cds, lc));
        trellis::FlowFwd fwd = [&](const vector<float>& x, float ts, const trellis::FlowCond& c){ return run->forward(x, ts, c); };
        trellis::SamplerParams sp; sp.steps=trellis::stage_steps(cfg.shape_steps, cfg.steps); sp.guidance_strength=cfg.gsh; sp.guidance_rescale=0.5f; sp.gi0=0.6f; sp.gi1=1.0f; sp.rescale_t=3.0f;
        configure_sampler(sp, "SHAPE");
        printf("      [shape] steps=%d gs=%.2f (tokens=%d)\n", sp.steps, sp.guidance_strength, n); fflush(stdout);
        vector<float> sn;
        if (mv_on(2)) {
            const int rr = blend.ref_norm() ? (ref_res > 0 ? ref_res : flow_model_resolution(path)) : 0;
            const vector<float> w = trellis::view_weights_sparse(cds, grid_res, views, blend, rr);
            log_weights("shape", w);
            sn = trellis::sample_flow_mv(fwd, noise((size_t)32*n), make_mv(cs, w, n), sp);   // [32,n]
        } else {
            sn = trellis::sample_flow(fwd, noise((size_t)32*n),
                     trellis::FlowCond(cnd,  pix ? pc.proj.data()     : nullptr),
                     trellis::FlowCond(ncnd, nullptr), sp);   // [32,n]
        }
        run.reset(); m.free();
        return sn;
    };

    vector<float> slat_norm, slat_dn;        // normalized (for tex concat) and denormalized (for decode)
    vector<std::array<int,3>> shc;           // coords where the shape SLAT lives + is decoded
    int RES = 512;                           // final grid resolution
    const CondSet* cs_dec = &cs512;          // conds used by the HR shape + tex flows
    trellis::ShapeOut so_tex;  // possible res-512 guide, including masks in original voxel order
    vector<float> lr_norm, lr_dn;            // LR (res-512) shape slat @res32 — reused for the res-512 tex path
    if (reuse) {
        RES = int(checkpoint.res);
        cs_dec = RES == 1024 ? &cs1024 : &cs512;
        shc = std::move(checkpoint.coords);
        slat_norm = std::move(checkpoint.latent);
        printf("[4/7] shape loaded from %s (res=%d, %zu tokens)\n", cfg.load_shape.c_str(), RES, shc.size());
    } else if (refine) {
        // The reference refiner: quantize the mesh's fine coords to the latent grid (with the
        // token-budget backoff) and sample the shape SLAT there from pure noise, conditioned on the
        // view(s). One stage, at the flow of the requested resolution.
        const bool r512 = refine_R == 512;
        printf("[4/7] shape SLAT flow on the mesh's coords (refine, %s)\n", r512 ? "shape_flow_512" : "shape_flow_1024");
        int hr_res = refine_R;
        shc = quantize_with_backoff(refine_fine, refine_R, refine_R, cfg.max_tokens, /*pix=*/false, hr_res);
        vector<std::array<int,3>>().swap(refine_fine);
        slat_norm = shape_flow(M + FP + (r512 ? "shape_flow_512.gguf" : "shape_flow_1024.gguf"), shc,
                               r512 ? cs512 : cs1024, /*grid_res=*/hr_res / 16, /*S=*/r512 ? 512 : 1024, /*naf_out=*/512);
        RES = hr_res; cs_dec = r512 ? &cs512 : &cs1024;
    } else if (cascade) {
        // Cascade target resolution: 1024 (default, '1024_cascade') or e.g. 1536 ('1536_cascade').
        // Both reuse the SAME shape_flow_1024 / tex_flow_1024 / cond_1024 — only the HR quantization
        // grid (res//16) and the final decode resolution change. The reference floors the backoff at
        // 1024 and caps the HR token count at max_num_tokens (49152) to stay within VRAM; the backoff
        // steps the grid down by -128 while the unique res//16 token count would exceed it.
        // Verified end-to-end: a clean reconstruction reaches grid 96 (res1536, ~15k tokens) and
        // decodes a coherent ~5.4M-vert mesh — the c26fc76 FA holds at the cascade's token counts.
        // (Caveat: a *bad TRELLIS seed* can yield a degenerate ~4x-bloated SLAT — ~44k tokens, garbage
        //  geometry, and it can NaN the HR FA at grid 80. That's a reconstruction-quality problem, not
        //  an FA limit: re-roll the seed rather than lowering this cap.)
        const int hr_target = cfg.hr_res;
        const int max_tok   = cfg.max_tokens;
        printf("[4/7] shape SLAT flow (LR 512 -> upsample -> HR %d cascade, max_tok=%d)\n", hr_target, max_tok);
        // (1) LR shape flow @res32 with cond_512
        // TRELLIS_MV_REF_LRBUG=1 (ref-* presets only) reproduces the reference cascade, which builds
        // its LR multi-view sampler with the HR flow's resolution.
        const bool lr_bug = std::getenv("TRELLIS_MV_REF_LRBUG") && blend.ref_norm() && mv_on(2);
        const double t_slr = now();
        lr_norm = shape_flow(M + FP + "shape_flow_512.gguf", coords, cs512,
                             /*grid_res=*/32, /*S=*/512, /*naf_out=*/512,
                             lr_bug ? flow_model_resolution(M + FP + "shape_flow_1024.gguf") : 0);
        lr_dn.resize(lr_norm.size());
        for (size_t n = 0; n < coords.size(); ++n) for (int c = 0; c < 32; ++c)
            lr_dn[(size_t)c + 32*n] = lr_norm[(size_t)c + 32*n]*SHAPE_STD[c] + SHAPE_MEAN[c];
        slat_stats("LR slat (res32, decodes OK via upsample)", lr_dn);
        dt_shape_lr = now() - t_slr;
        // (2) decoder.upsample(LR slat, 4) -> res512 coords
        const double t_sup = now();
        const bool keep_guide = do_tex && !pix && !refine && (cfg.tex_res <= 0 || cfg.tex_res == 512)
                             && !env_on("TRELLIS_NO_GUIDE_REUSE");
        {
            trellis::Model m = trellis::Model::load(M + "/shape_dec.gguf", gpu);
            ModelGuard guard{m};
            if (keep_guide) so_tex = trellis::shape_upsample_with_subs(m, lr_dn, coords);
            else so_tex.coords = trellis::shape_upsample(m, lr_dn, coords);
        }
        dt_shape_up = now() - t_sup;
        // (3) quantize res512 -> res(hr_res//16) with the reference's adaptive token-budget backoff:
        //     start at hr_target, step -128 toward the 1024 floor while the unique token count
        //     would exceed max_num_tokens. grid = hr_res//16 is integral since 128/16 = 8
        //     (1536->96, 1408->88, ..., 1024->64). See quantize_with_backoff for why the two
        //     families quantize differently.
        int hr_res = hr_target;
        shc = quantize_with_backoff(so_tex.coords, 512, hr_target, max_tok, pix, hr_res);
        if (!keep_guide) so_tex = {};
        // (4) HR shape flow @res(hr_res//16) with cond_1024. The projection grid follows the same
        //     backoff as the token grid — Pixal3D overrides its cond model's grid_resolution to
        //     hr_res//16 for exactly this reason — while the NAF target stays at the stage's 512.
        // The HR stage is the only one conditioned on DINOv3 at 1024. If its feature map were read
        // with a different spatial layout than the 512 one — which the LR stage uses successfully —
        // nothing else in the pipeline would show it: the features would still be well-scaled,
        // well-correlated across the proj halves, and finite.
        if (pix)
            printf("      [stats] proj: DINOv3@1024 vs @512 agreement on the same points = %.3f\n",
                   trellis::pixal3d_cross_res_agreement(dino1024, 1024, dino, 512,
                                                        hr_res / 16, cam, shc));
        const double t_shr = now();
        slat_norm = shape_flow(M + FP + "shape_flow_1024.gguf", shc, cs1024,
                               /*grid_res=*/hr_res / 16, /*S=*/1024, /*naf_out=*/512);
        dt_shape_hr = now() - t_shr;
        RES = hr_res; cs_dec = &cs1024;
    } else {
        printf("[4/7] shape SLAT flow (512)\n");
        shc = coords;
        slat_norm = shape_flow(M + FP + "shape_flow_512.gguf", coords, cs512,
                               /*grid_res=*/32, /*S=*/512, /*naf_out=*/512);
    }
    const int N = (int)shc.size();
    slat_dn.resize(slat_norm.size());
    for (int n = 0; n < N; ++n) for (int c = 0; c < 32; ++c)
        slat_dn[(size_t)c + 32*n] = slat_norm[(size_t)c + 32*n]*SHAPE_STD[c] + SHAPE_MEAN[c];
    slat_stats(cascade ? "HR slat" : "slat (res32)", slat_dn);
    if (cascade && cfg.dump_slat) {   // dump HR slat for the reference-decoder diff
        FILE* f = fopen("/tmp/hr_slat.bin", "wb");
        if (f) {
            int n = N, res = RES; fwrite(&n, 4, 1, f); fwrite(&res, 4, 1, f);
            for (auto& c : shc) { int xyz[3] = { c[0], c[1], c[2] }; fwrite(xyz, 4, 3, f); }
            fwrite(slat_dn.data(), 4, slat_dn.size(), f); fclose(f);
            printf("      [dump] /tmp/hr_slat.bin: N=%d res=%d feats=%zu\n", n, res, slat_dn.size());
        }
    }

    printf("[5/7] FlexiDualGrid shape decode -> mesh @res%d\n", RES);
    dt_shape = now() - st_t; st_t = now();
    trellis::Mesh mesh;
    trellis::ShapeOut so;
    constexpr int DENSE_TEX = 9000000;
    bool mixed = false;
    trellis::Model shape_dec_reuse;
    ModelGuard sd_guard{shape_dec_reuse};
    {
        shape_dec_reuse = trellis::Model::load(M + "/shape_dec.gguf", gpu);
        so = trellis::shape_decode(shape_dec_reuse, slat_dn, shc, RES);
        // Decide once, after backoff and the actual HR decode. Retain the model only
        // for the original fallback path when we have no usable LR subdivision tree.
        const int tex_res = cfg.tex_res > 0 ? cfg.tex_res
                          : (cascade && (int)so.coords.size() > DENSE_TEX ? 512 : so.res);
        // Only the res-512 texture fallback uses the mixed LR-guide path. An explicit
        // --res 1536 --tex-res 1024 request must stay on the HR tex_flow_1024 path
        // (grid = RES/16), instead of silently downgrading to tex_flow_512.gguf.
        mixed = do_tex && cascade && tex_res == 512 && tex_res != so.res && !pix && !refine;
        if (!mixed || tex_res != 512 || so_tex.subs.size() != 4 || so_tex.coords.empty()) so_tex = {};
        if (!mixed || !so_tex.subs.empty()) shape_dec_reuse.free();
        printf("      decoded voxels @res%d = %d\n", so.res, (int)so.coords.size());
        mesh = trellis::dual_grid_to_mesh(so);
        // feats7 is consumed by dual_grid_to_mesh and is never referenced again.
        // Release it before the enormous host-side topology passes; on the
        // 31M-voxel torture case this returns ~830 MiB immediately.
        const size_t shape_feat_bytes = so.feats7.capacity() * sizeof(float);
        std::vector<float>().swap(so.feats7);
        if (shape_feat_bytes >= (size_t)128 * 1024 * 1024) {
            printf("      [host-mem] released shape feats7 %.2f GiB before mesh postprocess\n",
                   shape_feat_bytes / (1024.0*1024.0*1024.0));
            fflush(stdout);
        }
    }
    printf("      mesh V=%d F=%d\n", mesh.V(), mesh.F());
    const size_t orig_mesh_V = (size_t)mesh.V();
    MeshPost post;
    // std::launch::async joins on future destruction (including early return / unwind).
    // Only the worker accesses mesh and post until get(), which rethrows worker errors.
    std::future<void> worker;
    if (do_tex && !cfg.retopo && !cfg.retopo_dual_pbr && cfg.dump_post.empty()
        && !env_on("TRELLIS_NO_OVERLAP") && !std::getenv("TRELLIS_DUMP_DECMESH")
        && !std::getenv("TRELLIS_DUMP_POST") && !std::getenv("TRELLIS_DUMP_DUAL_PBR_POST")
        && !std::getenv("TRELLIS_STOP_AFTER_POST_DUMP")) {
        try {
            worker = std::async(std::launch::async, [&mesh, &post, &cfg, RES] {
                trellis::post_log::Capture capture(post.log);
                const double start = now();
                fill_decoded_holes(mesh);
                post.filled_vertices = (size_t)mesh.V();
                prepare_mesh(mesh, RES, cfg, post, nullptr, &post.kept);
                post.cpu_bg = now() - start;
            });
        } catch (const std::system_error&) {
            // Thread resources unavailable. Execute the original serial path.
        }
    }
    const bool overlap = worker.valid();
    if (!overlap) fill_decoded_holes(mesh);
    if (const char* dp = std::getenv("TRELLIS_DUMP_DECMESH"); !overlap && dp) {   // pre-remesh decoded mesh (int V,F,verts,faces) for remesh A/B
        FILE* f = fopen(dp, "wb"); if (f) { int v=mesh.V(), fc=mesh.F();
            fwrite(&v,4,1,f); fwrite(&fc,4,1,f); fwrite(mesh.verts.data(),4,mesh.verts.size(),f); fwrite(mesh.faces.data(),4,mesh.faces.size(),f); fclose(f);
            printf("      [dump] pre-remesh mesh -> %s\n", dp); fflush(stdout); }
    }

    vector<float> colors, pbr6, dual_pbr6;   // colors = base RGB (PLY); pbr6 = per-vertex [V*6] for UV bake
    const std::string retopo_dual_post=(retopo_run/"dual-high.post").string();
    const char* dual_pbr_path=cfg.retopo_dual_pbr ? retopo_dual_post.c_str() : std::getenv("TRELLIS_DUMP_DUAL_PBR_POST");
    const vector<std::array<int,3>>* pbr_coords = &so.coords;    // coords/res the bake samples the PBR at
    int pbr_res = so.res;
    if (do_tex) {
        // Texture PBR resolution. A dense res-1024 decode paints its outermost voxel layer with a
        // partial-coverage "skin" (dark/incoherent), and the bake, snapping the decimated mesh through
        // that layer, samples it inconsistently -> salt-and-pepper / colour-patch speckle. (Verified on
        // the reference decoder: it produces the same skin at res-1024.) The res-512 decode never
        // resolves that layer, so its clean, coherent PBR baked onto the res-1024 mesh keeps the
        // geometry detail without the speckle. Auto: drop to 512 above ~9M voxels; --tex-res forces it.
        if (refine && (cfg.tex_res > 0 && cfg.tex_res != RES))
            printf("      (--tex-res %d is not supported with --refine-mesh; texturing at res %d)\n", cfg.tex_res, RES);
        else if (refine && cascade && (int)so.coords.size() > DENSE_TEX)
            printf("      (dense decode, %d voxels: refine textures at res %d -- expect some outer-skin speckle)\n",
                   (int)so.coords.size(), RES);
        if (dual_pbr_path && (!*dual_pbr_path || !mixed || RES != 1024)) {
            fprintf(stderr, "[trellis] dual PBR requires TRELLIS.2 with 1024 geometry and 512 primary PBR\n");
            return 1;
        }
        if (mixed) printf("[6/7] texture SLAT flow + PBR decode  (res-512 texture on res-%d mesh)\n", RES);
        else       printf("[6/7] texture SLAT flow + PBR decode\n");
        dt_decode = now() - st_t; st_t = now();

        if (mixed) {
            if (so_tex.subs.empty()) {
                const double t_tg = now();
                so_tex = trellis::shape_decode(shape_dec_reuse, lr_dn, coords, 512);
                shape_dec_reuse.free();
                dt_tex_guide = now() - t_tg;
            } else {
                printf("      [guide] reused res-512 upsample coordinates and masks\n");
            }
            pbr_coords = &so_tex.coords; pbr_res = so_tex.res;
            // The texture decoder needs only coords+subdivision masks from this
            // guide; its 7-channel shape features are dead weight from here on.
            std::vector<float>().swap(so_tex.feats7);
            // Mixed mode now samples PBR from so_tex.coords, so the giant HR
            // coordinate table can also be returned to the OS before tex flow.
            if (!dual_pbr_path) std::vector<std::array<int,3>>().swap(so.coords);
            printf("      res-512 tex-guide decode: %d voxels\n", (int)so_tex.coords.size());
            printf("      [host-mem] mixed texture: %s + tex-guide feats7\n",
                   dual_pbr_path ? "retained HR shape coords for dual PBR" : "released HR shape coords");
            fflush(stdout);
        }
        auto decode_texture = [&](bool use_mixed) {
            const std::string tflow = M + FP + (use_mixed ? "tex_flow_512.gguf" : (cascade ? "tex_flow_1024.gguf" : "tex_flow_512.gguf"));
            const vector<std::array<int,3>>& tcoords = use_mixed ? coords : shc;
            const vector<float>& tslat = use_mixed ? lr_norm : slat_norm;
            const CondSet& tcs = use_mixed ? cs512 : *cs_dec;
            const float* tcond = tcs.pos[0];
            const float* tneg = tcs.neg;
            const int tlc = tcs.lc;
            const int tN = (int)tcoords.size();
            const auto& tsubs = use_mixed ? so_tex.subs : so.subs;
            const int Mv = (int)(use_mixed ? so_tex.coords.size() : so.coords.size());
            const bool tex_lr = use_mixed || !cascade;
            const int tgrid = tex_lr ? 32 : RES / 16;
            const int tS = tex_lr ? 512 : 1024;
            const int tnaf = tex_lr ? 256 : 1024;
            vector<float> texlat;
            auto initial = checkpoint.noise.empty() ? noise((size_t)32*tN) : std::move(checkpoint.noise);
            if (!cfg.save_shape.empty()) {
                trellis::ShapeCheckpoint saved{run_seed, cfg.tex_seed, shc, slat_norm, initial, uint32_t(RES)};
                std::ofstream out(cfg.save_shape, std::ios::binary);
                saved.write(out);
                out.close();
                if (!out) throw std::runtime_error("cannot finish writing shape checkpoint");
                printf("      [shape] saved %s (res=%d, %d tokens)\n", cfg.save_shape.c_str(), RES, tN);
            }

            trellis::Model m = trellis::Model::load(tflow, gpu);
            ModelGuard flow_guard{m};
            trellis::DiTParams p; p.in_ch = 64; p.out_ch = 32; p.d_cond = 1024; p.cast_f32 = F32;
            p.proj_ch = proj_ch_of(m); p.proj_mode = p.proj_ch > 0;
            trellis::ProjCond pc;
            if (pix) pc = build_proj(tgrid, tS, tnaf, p.proj_ch, &tcoords);
            std::unique_ptr<trellis::DitRunner> run(trellis::make_sparse_runner(m, p, tcoords, tlc));
            trellis::FlowFwd fwd = [&](const vector<float>& st, float ts, const trellis::FlowCond& c) {
                vector<float> x64((size_t)64 * tN);
                for (int n = 0; n < tN; ++n) {
                    for (int k = 0; k < 32; ++k) x64[(size_t)k + 64*n]      = st[(size_t)k + 32*n];
                    for (int k = 0; k < 32; ++k) x64[(size_t)32 + k + 64*n] = tslat[(size_t)k + 32*n];
                }
                return run->forward(x64, ts, c);
            };
            trellis::SamplerParams sp; sp.steps=trellis::stage_steps(cfg.tex_steps, cfg.steps); sp.guidance_strength=1.0f; sp.guidance_rescale=0.0f; sp.gi0=0.6f; sp.gi1=0.9f; sp.rescale_t=3.0f;
            configure_sampler(sp, "TEX");
            printf("      [tex] steps=%d gs=%.2f (tokens=%d)\n", sp.steps, sp.guidance_strength, tN); fflush(stdout);
            if (mv_on(4)) {
                const int rr = blend.ref_norm() ? flow_model_resolution(tflow) : 0;
                const vector<float> w = trellis::view_weights_sparse(tcoords, tgrid, views, blend, rr);
                log_weights("tex", w);
                texlat = trellis::sample_flow_mv(fwd, std::move(initial), make_mv(tcs, w, tN), sp);  // [32,tN]
            } else {
                texlat = trellis::sample_flow(fwd, std::move(initial),
                             trellis::FlowCond(tcond, pix ? pc.proj.data()     : nullptr),
                             trellis::FlowCond(tneg,  nullptr), sp);  // [32,tN]
            }
            run.reset(); m.free();
            for (int n = 0; n < tN; ++n) for (int c = 0; c < 32; ++c) texlat[(size_t)c + 32*n] = texlat[(size_t)c + 32*n]*TEX_STD[c] + TEX_MEAN[c];
            trellis::Model decoder = trellis::Model::load(M + "/tex_dec.gguf", gpu);
            ModelGuard decoder_guard{decoder};
            vector<float> pbr = trellis::tex_decode(decoder, texlat, tcoords, tsubs); decoder.free();
            if (pbr.size() != (size_t)Mv * 6) throw std::runtime_error("texture voxel count differs from guide");
            trellis::decode_pbr_range(pbr, cfg.late_pbr_clamp);
            return pbr;
        };
        if (cfg.tex_seed >= 0) {
            rng.seed(uint32_t(cfg.tex_seed));
            randn.reset();
        }
        const auto texture_rng = rng;
        pbr6 = decode_texture(mixed);
        const int Mv = (int)pbr_coords->size();
        colors.resize((size_t)Mv * 3);
        for (int i = 0; i < Mv; ++i)
            for (int k = 0; k < 3; ++k)
                colors[(size_t)i*3 + k] = std::clamp(pbr6[(size_t)i*6 + k], 0.f, 1.f);
        printf("      PBR voxels=%d @res%d\n", Mv, pbr_res);
        if (dual_pbr_path) {
            rng = texture_rng;
            dual_pbr6 = decode_texture(false);
            printf("      secondary PBR voxels=%zu @res%d\n", dual_pbr6.size()/6, so.res);
        }
        // Neither the mesh worker nor the bake consumes subdivision guides.
        std::vector<std::vector<uint8_t>>().swap(so.subs);
        std::vector<std::vector<uint8_t>>().swap(so_tex.subs);
        // `colors` is per-VOXEL but consumed per-VERTEX (weld, vertex-color GLB, PLY),
        // relying on dual_grid_to_mesh's vertex==voxel correspondence. fill_holes adds
        // cap vertices beyond Mv -- pad them (neutral grey; the caps are sub-voxel and
        // the real texture comes from the voxel-volume bake, not these colors). In
        // mixed-res mode the correspondence never held at all (res-512 voxels vs
        // res-1024 vertices): drop the colors instead of reading out of bounds.
        // (Windows surfaced this as a silent crash at [7/7]; Linux read garbage.)
        const size_t vertices = overlap ? orig_mesh_V : (size_t)mesh.V();
        if (pbr_res == so.res && colors.size() < vertices * 3)
            colors.resize(vertices * 3, 0.5f);
        dt_tex = now() - st_t;
        if (overlap) {
            worker.get();
            printf("%s  [post-time] cpu_bg=%.2fs (includes initial hole fill)\n", post.log.c_str(), post.cpu_bg);
            fflush(stdout);
            remap_weld_colors(colors, post, pbr_res == so.res);
            std::vector<int32_t>().swap(post.kept);
        }
        if (colors.size() != (size_t)mesh.V() * 3) colors.clear();
    } else {
        dt_decode = now() - st_t;
    }
    if (cascade && !refine) {
        if (dt_tex_guide > 0.0)
            printf("  [stage-time] bg=%.2fs dino=%.2fs ss=%.2fs shape=%.2fs (lr=%.2fs up=%.2fs hr=%.2fs) decode=%.2fs tex=%.2fs (guide=%.2fs)\n",
                   dt_bg, dt_dino, dt_ss, dt_shape, dt_shape_lr, dt_shape_up, dt_shape_hr, dt_decode, dt_tex, dt_tex_guide);
        else
            printf("  [stage-time] bg=%.2fs dino=%.2fs ss=%.2fs shape=%.2fs (lr=%.2fs up=%.2fs hr=%.2fs) decode=%.2fs tex=%.2fs\n",
                   dt_bg, dt_dino, dt_ss, dt_shape, dt_shape_lr, dt_shape_up, dt_shape_hr, dt_decode, dt_tex);
    } else {
        printf("  [stage-time] bg=%.2fs dino=%.2fs ss=%.2fs shape=%.2fs decode=%.2fs tex=%.2fs\n",
               dt_bg, dt_dino, dt_ss, dt_shape, dt_decode, dt_tex);
    }
    fflush(stdout);

    return export_textured_mesh(mesh, so.res, *pbr_coords, pbr6, pbr_res,
                                dual_pbr6.empty() ? nullptr : &so.coords,
                                dual_pbr6.empty() ? nullptr : &dual_pbr6,
                                so.res, dual_pbr_path, colors, cfg, pix,
                                (refine && cfg.refine_restore) ? &refine_norm : nullptr,
                                retopo_driver, retopo_run, run_seed, t0,
                                /*allow_untextured_fallback=*/true, overlap ? &post : nullptr);
}
