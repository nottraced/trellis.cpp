#include "mv_projection.h"
#include "stb_image.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <stdexcept>

namespace trellis {
namespace {
constexpr float empty = -std::numeric_limits<float>::infinity();

void load_image(OrthoView& v, const ViewSpec& spec) {
    int channels;
    int& w = v.width;
    int& h = v.height;
    if (!stbi_info(spec.image.c_str(), &w, &h, &channels) || w < 4 || h < 4 ||
        w > 8192 || h > 8192 || int64_t(w)*h > 16777216)
        throw std::runtime_error("invalid projection image or size: " + spec.image);
    std::unique_ptr<unsigned char, decltype(&stbi_image_free)> src(
        stbi_load(spec.image.c_str(), &w, &h, &channels, 4), stbi_image_free);
    if (!src) throw std::runtime_error("cannot decode " + spec.image);
    v.rgba.assign(src.get(), src.get()+4*w*h);
    v.quarter = int(spec.az_deg)/90;
    // Remove only border-connected white so that metal highlights survive.
    bool use_alpha = false;
    for (int i=0; i<w*h; ++i) use_alpha |= v.rgba[4*i+3] < 128;
    v.mask.assign(w*h, 1);
    std::vector<int> queue;
    auto visit = [&](int i) {
        const auto* c = &v.rgba[4*i];
        if (v.mask[i] && (use_alpha ? c[3] < 128 : std::min({c[0],c[1],c[2]}) >= 242)) {
            v.mask[i] = 0;
            queue.push_back(i);
        }
    };
    for (int y=0; y<h; ++y)
        for (int x=0; x<w; ++x)
            if (use_alpha || !x || !y || x==w-1 || y==h-1) visit(y*w+x);
    for (size_t j=0; j<queue.size() && !use_alpha; ++j) {
        int i = queue[j];
        if (i%w) visit(i-1);
        if (i%w<w-1) visit(i+1);
        if (i>=w) visit(i-w);
        if (i<w*(h-1)) visit(i+w);
    }
    if (queue.empty() || queue.size()==v.mask.size())
        throw std::runtime_error("projection needs foreground on white or transparent background: " + spec.image);
}

void rasterize(OrthoView& v, const std::vector<float>& xyz, const std::vector<int32_t>& triangles) {
    v.depth.assign(v.width*v.height, empty);
    std::vector<std::array<float,3>> pts(xyz.size()/3);
    for (size_t i=0; i<pts.size(); ++i) pts[i]=v.project(&xyz[3*i]);
    for (size_t i=0; i<triangles.size(); i+=3) {
        const auto& a=pts[triangles[i]];
        const auto& b=pts[triangles[i+1]];
        const auto& c=pts[triangles[i+2]];
        const float dx=b[0]-a[0], dy=b[1]-a[1], ex=c[0]-a[0], ey=c[1]-a[1];
        const float det=dx*ey-dy*ex;
        if (std::abs(det)<1e-8f) continue;
        int x0=std::max(0,int(std::ceil(std::min({a[0],b[0],c[0]}))));
        int y0=std::max(0,int(std::ceil(std::min({a[1],b[1],c[1]}))));
        int x1=std::min(v.width-1,int(std::floor(std::max({a[0],b[0],c[0]}))));
        int y1=std::min(v.height-1,int(std::floor(std::max({a[1],b[1],c[1]}))));
        for (int y=y0; y<=y1; ++y) for (int x=x0; x<=x1; ++x) {
            float u=((x-a[0])*ey-(y-a[1])*ex)/det;
            float t=((y-a[1])*dx-(x-a[0])*dy)/det;
            if (u < -1e-5f || t < -1e-5f || u+t>1.00001f) continue;
            float& z=v.depth[y*v.width+x];
            z=std::max(z,a[2]+u*(b[2]-a[2])+t*(c[2]-a[2]));
        }
    }
}

// One shared scale and floor. Only the horizontal registration can differ.
// Shift the depth map together with the projection, never the source pixels.
void register_horizontal(OrthoView& v) {
    int w=v.width, h=v.height, best=0;
    const int stride=std::max(1,w/256);
    int area=0;
    for (int y=0; y<h; y+=stride) for (int x=0; x<w; x+=stride)
        area += v.mask[y*w+x] + (v.depth[y*w+x]!=empty);
    if (!area) return;
    for (int s=-w/20; s<=w/20; ++s) {
        int hit=0;
        for (int y=0; y<h; y+=stride)
            for (int x=0; x<w; x+=stride)
                if (x+s>=0 && x+s<w && v.depth[y*w+x]!=empty) hit+=v.mask[y*w+x+s];
        float score=float(hit)/std::max(1,area-hit);
        if (score>v.iou || (score==v.iou && std::abs(s)<std::abs(best))) {
            v.iou=score;
            best=s;
        }
    }
    v.cx+=best;
    if (best) for (int y=0; y<h; ++y) {
        auto row=v.depth.begin()+y*w;
        if (best>0) {
            std::move_backward(row,row+w-best,row+w);
            std::fill(row,row+best,empty);
        } else {
            std::move(row-best,row+w,row);
            std::fill(row+w+best,row+w,empty);
        }
    }
    int intersection=0, total=0;
    for (int i=0; i<w*h; ++i) {
        bool hit=v.depth[i]!=empty;
        intersection+=hit && v.mask[i];
        total+=hit || v.mask[i];
    }
    v.iou=total ? float(intersection)/total : 0;
}
} // namespace

float OrthoView::facing(const float* p) const {
    const float d[] = {-p[1], p[0], p[1], -p[0]};
    return d[quarter];
}
std::array<float,3> OrthoView::project(const float* p) const {
    const float u[] = {p[0],p[1],-p[0],-p[1]};
    return {cx+scale*u[quarter], cy-scale*p[2], scale*facing(p)};
}
bool OrthoView::contains(const float* p, int margin) const {
    auto q=project(p);
    int x=int(std::round(q[0])), y=int(std::round(q[1]));
    for (int j=std::max(0,y-margin); j<=std::min(height-1,y+margin); ++j)
        for (int i=std::max(0,x-margin); i<=std::min(width-1,x+margin); ++i)
            if (mask[j*width+i]) return true;
    return false;
}

bool parse_projection_power(const char* value, float& power) {
    char* end=nullptr;
    float p=std::strtof(value,&end);
    if (end==value || *end || !std::isfinite(p) || p<=0) return false;
    power=p;
    return true;
}

bool valid_projection_views(const std::vector<ViewSpec>& views, std::string& error) {
    bool seen[4]={};
    if (views.size()<2 || views.size()>4 || views.front().az_deg!=0) {
        error="projection requires 2-4 cardinal views, front first";
        return false;
    }
    for (auto& s : views) {
        const float a=s.az_deg;
        if (s.el_deg!=0 || (a!=0 && a!=90 && a!=180 && a!=270) || seen[int(a)/90]) {
            error="projection requires unique horizontal views at 0/90/180/270";
            return false;
        }
        seen[int(a)/90]=true;
    }
    return true;
}

std::vector<OrthoView> project_views(const std::vector<ViewSpec>& views,
                                    const std::vector<float>& xyz, const std::vector<int32_t>& faces) {
    std::string err;
    if (!valid_projection_views(views,err)) throw std::invalid_argument(err);
    if (xyz.empty() || xyz.size()%3 || faces.empty() || faces.size()%3 ||
        std::any_of(faces.begin(),faces.end(),[&](int i){return size_t(i)>=xyz.size()/3;}) ||
        !std::all_of(xyz.begin(),xyz.end(),[](float f){return std::isfinite(f) && std::abs(f)<=2;}))
        throw std::invalid_argument("projection requires a normalized triangle mesh");
    float lo=xyz[2], hi=lo;
    for (size_t i=2;i<xyz.size();i+=3) {
        lo=std::min(lo,xyz[i]);
        hi=std::max(hi,xyz[i]);
    }
    if (hi-lo<1e-4f) throw std::invalid_argument("zero height in projection");
    std::vector<OrthoView> out(views.size());
    float height=0, bottom=0;
    for (size_t i=0; i<views.size(); ++i) {
        auto& v=out[i];
        load_image(v,views[i]);
        if (v.width!=out[0].width || v.height!=out[0].height)
            throw std::invalid_argument("align projection views on a common canvas first");
        int top=int(std::find(v.mask.begin(),v.mask.end(),1)-v.mask.begin())/v.width;
        int low=v.height-1-int(std::find(v.mask.rbegin(),v.mask.rend(),1)-v.mask.rbegin())/v.width;
        height+=low-top;
        bottom+=low;
    }
    if (height<=0) throw std::invalid_argument("projection mask has no height");
    for (auto& v : out) {
        v.scale=height/out.size()/(hi-lo);
        v.cy=bottom/out.size()+lo*v.scale;
        v.cx=(v.width-1)*0.5f;
        rasterize(v,xyz,faces);
        register_horizontal(v);
        std::printf("[mv] yaw=%d IoU=%.4f shift=%.0f\n",90*v.quarter,v.iou,v.cx-(v.width-1)*0.5f);
    }
    return out;
}

bool MvTexture::blend(const float* p, const float* n, float* pbr) const {
    if (!n) return false;
    float sum=0, front=0, rgb[3]={};
    for (auto& v : views) {
        float cos=v.facing(n);
        if (cos<=0.15f) continue;
        auto q=v.project(p);
        int x=int(std::round(q[0])), y=int(std::round(q[1]));
        if (x<1 || y<1 || x>=v.width-1 || y>=v.height-1) continue;
        int k=y*v.width+x;
        if (!std::isfinite(v.depth[k]) || std::abs(v.depth[k]-q[2])>2.0f) continue;
        if (!v.mask[k] || !v.mask[k-1] || !v.mask[k+1] ||
            !v.mask[k-v.width] || !v.mask[k+v.width]) continue;
        float w=std::pow(std::min(cos,1.f),power);
        sum+=w;
        if (v.quarter==0) front=w;
        for (int c=0;c<3;++c) {
            float s=v.rgba[4*k+c]/255.f;
            rgb[c]+=w*(s<=.04045f ? s/12.92f : std::pow((s+.055f)/1.055f,2.4f));
        }
    }
    if (sum<=1e-6f) return false;
    const float confidence=std::min(1.f,sum*8);
    auto chroma=[](const float* c) {
        return std::max({c[0],c[1],c[2]}) - std::min({c[0],c[1],c[2]});
    };
    float prior_chroma=chroma(pbr);
    for (int c=0;c<3;++c) {
        const float linear=rgb[c]/sum;
        const float srgb=linear<=.0031308f ? 12.92f*linear : 1.055f*std::pow(linear,1/2.4f)-.055f;
        pbr[c]+=confidence*(srgb-pbr[c]);
    }
    // Optional heuristic for a specific failure mode: the front-only neural
    // prior extended neutral metal into a strongly colored, unseen region.
    // Avoid reclassifying the visible front or already colored metal.
    if (correct_materials && pbr[3]>.5f) {
        auto unit=[](float x){ return std::clamp(x,0.f,1.f); };
        const float strength=confidence*(1-front/sum)*unit((pbr[3]-.5f)/.35f)
            *unit((.14f-prior_chroma)/.1f)*unit((chroma(pbr)-.08f)/.17f);
        pbr[3]+=strength*(.1f-pbr[3]);
        pbr[4]+=strength*std::max(0.f,.8f-pbr[4]);
    }
    return true;
}
} // namespace trellis
