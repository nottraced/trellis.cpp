#include "mv_projection.h"
#include "uv_bake.h"
#include "mesh_io.h"
#include "mesh_quality.h"
#include "stb_image_write.h"
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <chrono>
#include <algorithm>
using namespace trellis;
#define CHECK(x) do { if (!(x)) throw std::runtime_error(#x); } while (0)

static void test() {
    MeshQuality good, poor;
    good.mean_iou=poor.mean_iou=.8f;
    good.min_iou=poor.min_iou=.75f;
    poor.outside=.25f;
    CHECK(good.score()>poor.score());
    poor=good; poor.major=2;
    CHECK(good.score()>poor.score());
    poor=good; poor.low=.2f;
    CHECK(good.score()>poor.score());
    CHECK(major_component_count(6,{0,1,2,3,4,5})==2);
    std::string err;
    CHECK(!valid_projection_views({{"f",0},{"bad",0}},err));
    CHECK(!valid_projection_views({{"f",0},{"bad",45}},err));
    float power;
    CHECK(!parse_projection_power("nan",power) && !parse_projection_power("-1",power));
    const auto dir = std::filesystem::temp_directory_path() /
        ("trellis-mv-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    CHECK(std::filesystem::create_directory(dir));
    std::vector<ViewSpec> specs;
    for (int i=0;i<4;++i) {
        auto path=(dir/(std::to_string(i)+".png")).string();
        std::vector<uint8_t> rgb(64*64*3,255);
        for (int y=8;y<56;++y) for (int x=8;x<56;++x)
            for (int c=0;c<3;++c) rgb[3*(64*y+x)+c]=(i==c ? 255 : 0);
        CHECK(stbi_write_png(path.c_str(),64,64,3,rgb.data(),64*3));
        specs.push_back({path,90.f*i});
    }
    Mesh cube{{-.5,-.5,-.5, .5,-.5,-.5, .5,.5,-.5, -.5,.5,-.5,
               -.5,-.5,.5, .5,-.5,.5, .5,.5,.5, -.5,.5,.5},
              {0,2,1, 0,3,2, 4,5,6, 4,6,7, 0,1,5, 0,5,4, 2,3,7, 2,7,6,
               1,2,6, 1,6,5, 3,0,4, 3,4,7}};
    MvTexture proj{project_views(specs,cube.verts,cube.faces)};
    for (auto& s : specs) std::filesystem::remove(s.image);
    std::filesystem::remove(dir);
    float normals[][3]={{0,-1,0},{1,0,0},{0,1,0},{-1,0,0}};
    for (int i=0;i<4;++i) {
        float p[]={normals[i][0]*.5f,normals[i][1]*.5f,0};
        float sample[]={.3f,.3f,.3f,.83f,.68f,1};
        CHECK(proj.views[i].iou>.95f);
        CHECK(proj.blend(p,normals[i],sample));
        for (int c=0;c<3;++c) CHECK(std::abs(sample[c]-(i==c ? 1.f : 0.f))<1e-5f);
        CHECK(sample[3]==.83f && sample[4]==.68f && sample[5]==1);
        CHECK(!proj.blend(p,normals[(i+2)%4],sample)); // hidden surface
    }
    proj.correct_materials=true;
    float back[]={0,.5f,0}, front[]={0,-.5f,0};
    float prior[]={.3f,.3f,.3f,.92f,.57f,1};
    CHECK(proj.blend(front,normals[0],prior) && prior[3]==.92f && prior[4]==.57f);
    CHECK(proj.blend(back,normals[2],prior) && prior[3]==.92f); // already colored
    prior[0]=prior[1]=prior[2]=.3f;
    CHECK(proj.blend(back,normals[2],prior) && prior[3]<.2f && prior[4]>.75f);
    proj.correct_materials=false;
    std::vector<float> pbr(cube.V()*6,.5f);
    auto bake=[&](const MvTexture* mv){
        return uv_bake(cube.verts,cube.V(),cube.faces,cube.F(),pbr,128,nullptr,nullptr,true,0,mv);
    };
    auto base=bake(nullptr), mv=bake(&proj);
    CHECK(mv.ok() && base.ok() && mv.base!=base.base && mv.mr==base.mr);
    CHECK(base.faces==mv.faces && base.uv==mv.uv && base.verts==mv.verts);
}

int main(int argc, char** argv) {
    test();
    if (argc==6) {
        Mesh mesh;
        MeshNorm norm;
        std::string err;
        CHECK(load_mesh(argv[1],mesh,err) && normalize_mesh_trellis(mesh,norm));
        std::vector<ViewSpec> specs;
        for (int i=0;i<4;++i) specs.push_back({argv[2+i],i*90.f});
        const auto views=project_views(specs,mesh.verts,mesh.faces);
        for (auto& v : views) CHECK(v.iou>.65f);
    }
    puts("PASS");
}
