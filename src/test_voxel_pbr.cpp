#include "voxel_pbr_sampler.h"
#include <array>
#include <iostream>
#include <stdexcept>
#include <string>
using namespace trellis;
#define check(condition) do { if (!(condition)) throw std::runtime_error("Voxel sampler regression at line " + std::to_string(__LINE__)); } while (0)
std::array<float,3> world(std::array<float,3> p) {
    for (auto &x:p) x=(x+.5f)/64-.5f;
    return p;
}
int main() {
    for (int axis=0;axis<3;++axis) for (float fraction:{0.f,.25f,.5f,.75f}) {
        std::array<float,3> grid{24.25f,24.25f,24.25f};grid[axis]=24+fraction;
        for (int offset:{-9,-8,-4,-3,3,4,5,8,9,10}) {
            std::array<int,3> cell{24,24,24};cell[axis]+=offset;
            bool expected=std::abs(float(offset)-fraction)<=8.5f;
            for (int reflected=0;reflected<2;++reflected) {
                auto g=grid;auto c=cell;
                if(reflected) {g[axis]=63-g[axis];c[axis]=63-c[axis];}
                std::vector<std::array<int,3>> coords{c};std::vector<float> feats{.1f,.2f,.3f,.4f,.5f,1.f};
                VoxelPbr vox{&coords,&feats,64,nullptr};detail::VoxSampler sampler(vox);
                float out[6];auto p=world(g);check(sampler.sample(p.data(),out)==expected);
                if(expected)for(int k=0;k<6;++k)check(std::abs(out[k]-feats[k])<1e-6);
            }
        }
    }
    std::vector<std::array<int,3>> coords;std::vector<float> feats;
    for(int z=0;z<2;++z)for(int y=0;y<2;++y)for(int x=0;x<2;++x) {
        coords.push_back({24+x,24+y,24+z});for(int k=0;k<6;++k)feats.push_back(float(x));
    }
    VoxelPbr vox{&coords,&feats,64,nullptr};detail::VoxSampler sampler(vox);float out[6];auto p=world({24.25f,24.5f,24.75f});
    check(sampler.sample(p.data(),out));for(float x:out)check(std::abs(x-.25f)<1e-6);
    // A point displaced 1/4 cell still hits the field. O-Voxel samples the
    // closest original triangle at x=24, not the interpolated shell at 24.25.
    const auto a=world({24,24,24}), b=world({24,26,24}), c=world({24,24,26});
    const float vertices[]={a[0],a[1],a[2], b[0],b[1],b[2], c[0],c[1],c[2]};
    const int32_t face[]={0,1,2};
    auto tree=TriBvh::build(vertices,3,face,1);
    vox.snap=&tree;
    detail::VoxSampler direct(vox);
    check(direct.sample(p.data(),out) && std::abs(out[0]-.25f)<1e-6);
    vox.project_first=true;
    detail::VoxSampler projected(vox);
    check(projected.sample(p.data(),out) && std::abs(out[0])<1e-6);
    // Raw decoder [-1.25, 1] maps to [-.125, 1]. At x=.25 the
    // reference interpolates to .15625, early clipping gives .25.
    for(size_t i=0;i<feats.size();++i) feats[i]=coords[i/6][0]==24 ? -1.25f : 1.f;
    auto raw=feats;
    decode_pbr_range(feats,true);
    check(direct.sample(p.data(),out) && std::abs(out[0]-.15625f)<1e-6);
    feats=raw;
    decode_pbr_range(feats,false);
    check(direct.sample(p.data(),out) && std::abs(out[0]-.25f)<1e-6);
    vox.snap=nullptr;
    coords.clear();feats.clear();detail::VoxSampler empty(vox);check(!empty.sample(p.data(),out));
    std::cout<<"PASS 240 neighborhood cases, trilinear, surface projection, PBR clamp, empty volume\n";
}
