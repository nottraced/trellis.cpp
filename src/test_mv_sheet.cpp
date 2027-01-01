// Model-free regression for the CLI, sheet preparation and Y-up ranking.
#include "mv_sheet.h"
#include "hy2mv_encoder.h"
#include "stb_image_write.h"
#include "trellis_args.h"
#include <chrono>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <cstdio>

using namespace trellis;
namespace fs = std::filesystem;
#define CHECK(...) do { if (!(__VA_ARGS__)) throw std::runtime_error(#__VA_ARGS__); } while (0)

static bool parse(TrellisParams& p, std::vector<std::string> args) {
    p={};
    std::vector<char*> argv;
    for (auto& a : args) argv.push_back(a.data());
    std::string err;
    std::vector<ViewSpec> views;
    return parse_args(int(argv.size()),argv.data(),p) && resolve_views(p,views,err);
}

int main() {
    TrellisParams cfg;
    CHECK(parse(cfg,{"cli","image.png","old.glb"}) && cfg.mv_sheet.empty() && cfg.cascade);
    CHECK(parse(cfg,{"cli","--model","direct3d","--hy2mv-models","dir","--view","f:0","--view","b:180",
                     "--hy2mv-seed","123"}) && cfg.hy2mv_seed==123 && cfg.hy2mv_seeds.empty() && cfg.hy2mv_res==384);
    CHECK(!parse(cfg,{"cli","image.png","--hy2mv-seeds","42,43"}));
    CHECK(parse(cfg,{"cli","front.png","--model","hy2mv","--mv-report","score.json"}));
    CHECK(parse(cfg,{"cli","--model","hy2mv","--mv-sheet","sheet.png","--hy2mv-seeds","0,42",
                     "--no-texture","-o","candidate_{seed}.glb"}) && cfg.hy2mv_seeds.size()==2);
    CHECK(!parse(cfg,{"cli","--model","hy2mv","--mv-sheet","sheet.png","-o","one.glb"}));
    CHECK(parse(cfg,{"cli","--model","direct3d","--mv-sheet","sheet.png","--coarse-mesh","choice.glb"})
          && cfg.hy2mv_seeds.empty() && cfg.require_mv_flow);
    CHECK(!parse(cfg,{"cli","--model","direct3d","--mv-sheet","sheet.png","--coarse-mesh","one.glb",
                      "--hy2mv-seeds","42,43"}));
    CHECK(parse(cfg,{"cli","--model","direct3d","--mv-sheet","sheet.png","--coarse-mesh","choice.glb",
                     "--no-texture"}) && !cfg.texture && !cfg.require_mv_flow && !cfg.remesh_res &&
          cfg.d3d_mv_steps.size()==10 && cfg.d3d_cfg==4 && cfg.hy2mv_seeds.empty());
    CHECK(parse(cfg,{"cli","--model","trellis","--mv-sheet","sheet.png","--texture-mesh","clay.glb",
                     "--mv-texture","flow"}) && cfg.require_mv_flow && cfg.d3d_mv_steps.empty() &&
          cfg.tex_res==1024 && cfg.remesh_res==1024 && cfg.tex_steps==4 && cfg.hy2mv_seeds.empty());
    for (const auto& extra : std::vector<std::vector<std::string>>{
            {"--no-texture"},{"--hy2mv-seeds","42"},{"--coarse-mesh","other.glb"},
            {"--view","extra.png:90"},{"--d3d-mv-steps","all"}}) {
        std::vector<std::string> args={"cli","--mv-sheet","sheet.png","--texture-mesh","clay.glb"};
        args.insert(args.end(),extra.begin(),extra.end());
        CHECK(!parse(cfg,args));
    }
    std::vector<std::string> base={"cli","--model","direct3d","--hy2mv-models","dir","--mv-sheet","sheet.jpg"};
    CHECK(parse(cfg,base) && cfg.hy2mv_seeds.size()==4 && cfg.hy2mv_res==192 && !cfg.cascade &&
          cfg.d3d_mv_steps.size()==10 && cfg.tex_res==1024 && cfg.tex_steps==4 && cfg.require_mv_flow);
    for (const std::string bad : {"1,1","42,","-1,2","",",2","1,,3","4294967296","abc"}) {
        auto args=base;
        args.insert(args.end(),{"--hy2mv-seeds",bad});
        CHECK(!parse(cfg,args));
    }
    for (const std::string bad : {"--view","--image","--hy2mv-seed","--coarse-mesh","--geom-image"}) {
        auto args=base;
        args.insert(args.end(),{bad,"42"});
        CHECK(!parse(cfg,args));
    }
    base.insert(base.end(),{"--sheet-order","left,back,right,front","--seed","57","--tex-seed","0",
                            "--hy2mv-seeds","0,4294967295,42"});
    CHECK(parse(cfg,base) && cfg.seed==57 && cfg.tex_seed==0 && cfg.hy2mv_seeds[1]==UINT32_MAX);

    const auto dir=fs::temp_directory_path()/("trellis-sheet-"+std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count()));
    CHECK(fs::create_directory(dir));
    const auto path=(dir/"sheet.png").string();
    SheetRun run;
    auto reject=[&](const std::string& order) {
        try { prepare_sheet(path,order,run); }
        catch (const std::invalid_argument&) { return true; }
        return false;
    };
    CHECK(reject(cfg.sheet_order)); // missing
    std::vector<unsigned char> img(128*128*4);
    auto write=[&]() { CHECK(stbi_write_png(path.c_str(),128,128,4,img.data(),128*4)); };
    write();
    CHECK(reject(cfg.sheet_order)); // empty
    auto paint=[&](int q,int x0,int x1,int y0,int y1) {
        for (int y=y0; y<y1; ++y) for (int x=x0; x<x1; ++x) {
            auto* p=&img[4*((y+64*(q/2))*128+x+64*(q%2))];
            p[0]=50+q;
            p[3]=255;
        }
    };
    for (int q=0; q<4; ++q) {
        int r=q%2 ? 16 : 8;
        paint(q,32-r,32+r,8,56);
    }
    write();
    CHECK(reject("right,right,left,back") && reject("front,back,right") &&
          reject("front,back,right,left,") && reject("front,back,right,top"));
    const auto views=prepare_sheet(path,cfg.sheet_order,run);
    CHECK(run.warnings.empty() && run.mirror_iou[0]==1 && run.mirror_iou[1]==1);
    for (int i=0; i<4; ++i) {
        CHECK(views[i].az_deg==90*i && run.cells[i].quadrant==3-i);
        const auto& c=*views[i].canvas;
        CHECK(c.rgba[4*((c.side/2)*c.side+c.side/2)]==53-i);
        CHECK(hy2mv_view_index(views[i])==(4-i)%4);
    }

    // Distinct extents catch double rotations. Compare with the file-based scorer.
    Mesh mesh{{-2,-3,-1, 2,-3,-1, 2,3,-1, -2,3,-1, -2,-3,1, 2,-3,1, 2,3,1, -2,3,1},
              {0,2,1, 0,3,2, 4,5,6, 4,6,7, 0,1,5, 0,5,4, 2,3,7, 2,7,6, 1,2,6, 1,6,5, 3,0,4, 3,4,7}};
    const auto original=mesh.verts;
    const auto good=measure_mesh(mesh,views);
    CHECK(measure_mesh(mesh,{views.front()}).mean_iou==good.view_iou[0]);
    CHECK(good.min_iou>.9f && mesh.verts==original);
    const auto obj=(dir/"mesh.obj").string();
    std::ofstream out(obj);
    for (int i=0;i<mesh.V();++i) out<<"v "<<mesh.verts[3*i]<<' '<<mesh.verts[3*i+1]<<' '<<mesh.verts[3*i+2]<<'\n';
    for (int i=0;i<mesh.F();++i) out<<"f "<<mesh.faces[3*i]+1<<' '<<mesh.faces[3*i+1]+1<<' '<<mesh.faces[3*i+2]+1<<'\n';
    out.close();
    CHECK(measure_mesh(obj,views).score()==good.score());
    for (int i=0; i<mesh.V(); ++i) std::swap(mesh.verts[3*i+1],mesh.verts[3*i+2]);
    const auto bad=measure_mesh(mesh,views);
    CHECK(run.consider(bad) && run.consider(good) && !run.consider(good) && run.best==1);
    cfg.mv_report=(dir/"results.json").string();
    run.write(cfg,cfg.seed,"complete");
    std::ifstream report(cfg.mv_report);
    const std::string json((std::istreambuf_iterator<char>(report)),{});
    CHECK(json.find("\"selected_seed\":4294967295")!=std::string::npos && json.find("\"tex_seed\":0")!=std::string::npos);
    report.close();

    paint(0,8,56,8,56);
    write();
    prepare_sheet(path,cfg.sheet_order,run);
    CHECK(!run.warnings.empty()); // mismatched side silhouettes
    paint(0,0,8,8,56);
    write();
    CHECK(reject(cfg.sheet_order)); // clipped
    CHECK(stbi_write_png(path.c_str(),127,128,4,img.data(),128*4) && reject(cfg.sheet_order));
    fs::remove_all(dir);
    puts("PASS");
}
