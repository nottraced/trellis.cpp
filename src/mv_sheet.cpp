#include "mv_sheet.h"
#include "mesh_glb.h"
#include "mv_projection.h"
#include "trellis_args.h"
#include "stb_image.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <locale>
#include <sstream>
#include <stdexcept>

namespace trellis {
namespace {
constexpr const char* names[] = {"front", "right", "back", "left"};

// Suppress isolated JPEG speckles without losing detached accessories.
int clean_mask(std::vector<uint8_t>& mask, int w, int h) {
    std::vector<int> component;
    int largest = 0;
    for (int i=0; i<w*h; ++i) {
        if (mask[i]!=1) continue;
        component.clear();
        auto visit = [&](int k) {
            if (mask[k]==1) {
                mask[k]=2;
                component.push_back(k);
            }
        };
        visit(i);
        for (size_t j=0; j<component.size(); ++j) {
            const int k=component[j];
            if (k%w) visit(k-1);
            if (k%w<w-1) visit(k+1);
            if (k>=w) visit(k-w);
            if (k<w*(h-1)) visit(k+w);
        }
        largest=std::max(largest,int(component.size()));
        if (int(component.size())<std::max(8,w*h/5000))
            for (int k : component) mask[k]=0;
    }
    return largest;
}

void warn(SheetRun& run, const std::string& msg) {
    run.warnings.push_back(msg);
    std::fprintf(stderr,"[sheet] warning: %s\n",msg.c_str());
}
} // namespace

std::vector<ViewSpec> prepare_sheet(const std::string& path, const std::string& order, SheetRun& run) {
    run=SheetRun{};
    std::istringstream labels(order);
    std::string label;
    for (int q=0; q<4; ++q) {
        label.clear();
        std::getline(labels,label,',');
        const auto it=std::find(std::begin(names),std::end(names),label);
        if (it==std::end(names) || run.cells[it-names].quadrant!=-1 || (q==3 && !labels.eof()))
            throw std::invalid_argument("--sheet-order needs front,right,back,left exactly once in row-major order");
        run.cells[it-names].quadrant=q;
    }

    unsigned char sig[8]={};
    std::ifstream input(path,std::ios::binary);
    if (!input.read(reinterpret_cast<char*>(sig),8) ||
        !((sig[0]==255 && sig[1]==216 && sig[2]==255) ||
          (sig[0]==137 && sig[1]=='P' && sig[2]=='N' && sig[3]=='G')))
        throw std::invalid_argument("cannot read PNG/JPEG sheet: "+path);
    int channels;
    int& W=run.width;
    int& H=run.height;
    if (!stbi_info(path.c_str(),&W,&H,&channels) || W%2 || H%2 ||
        W<128 || H<128 || W>8192 || H>8192 || int64_t(W)*H>16777216)
        throw std::invalid_argument("expected an even 2x2 sheet, 128..8192 px per axis, up to 16 MiPixels");
    std::unique_ptr<unsigned char, decltype(&stbi_image_free)> src(
        stbi_load(path.c_str(),&W,&H,&channels,4), stbi_image_free);
    if (!src) throw std::invalid_argument("cannot decode sheet: "+path);
    const int w=W/2, h=H/2;
    std::array<std::vector<uint8_t>,4> masks;
    int max_dim=0, min_height=h, max_height=0, min_base=h, max_base=0;
    auto pixel = [&](int q,int x,int y) {
        return src.get()+4*((y+(q/2)*h)*W+x+(q%2)*w);
    };
    for (int i=0; i<4; ++i) {
        auto& b=run.cells[i];
        const std::string prefix=std::string(names[i])+" (quadrant "+std::to_string(b.quadrant+1)+"): ";
        std::vector<unsigned char> rgba(4*w*h);
        for (int y=0; y<h; ++y) std::copy_n(pixel(b.quadrant,0,y),4*w,&rgba[4*y*w]);
        auto& mask=masks[i];
        mask=foreground_mask(rgba.data(),w,h);
        const int largest=clean_mask(mask,w,h);
        b.x0=w; b.y0=h;
        for (int y=0; y<h; ++y) for (int x=0; x<w; ++x) if (mask[y*w+x]) {
            ++b.area;
            b.x0=std::min(b.x0,x); b.y0=std::min(b.y0,y);
            b.x1=std::max(b.x1,x+1); b.y1=std::max(b.y1,y+1);
        }
        if (!b.area) b.x0=b.y0=0;
        if (b.area<w*h*.005f || b.width()<8 || b.height()<8)
            throw std::invalid_argument(prefix+"empty or tiny foreground, use white or transparent background");
        const int margin=std::min({b.x0,b.y0,w-b.x1,h-b.y1});
        if (!margin) throw std::invalid_argument(prefix+"mask touches cell edge, check clipping, dividers or background");
        if (margin<.02f*std::min(w,h)) warn(run,prefix+"little clearance to cell edge");
        if (std::abs(b.x0+b.x1-w)>.24f*w || std::abs(b.y0+b.y1-h)>.24f*h)
            warn(run,prefix+"subject off center");
        if (largest<.9f*b.area) warn(run,prefix+"fragmented mask");
        if (b.area<.05f*w*h) warn(run,prefix+"small foreground");
        min_height=std::min(min_height,b.height()); max_height=std::max(max_height,b.height());
        min_base=std::min(min_base,b.y1); max_base=std::max(max_base,b.y1);
        max_dim=std::max({max_dim,b.height(),b.width()});
        std::printf("[sheet] %s%d x %d at (%d,%d), baseline=%d area=%d az=%d\n",
                    prefix.c_str(),b.width(),b.height(),b.x0,b.y0,b.y1,b.area,i*90);
    }
    run.height_spread=float(max_height-min_height)/max_height;
    run.baseline_spread=float(max_base-min_base)/h;
    if (run.height_spread>.4f) throw std::invalid_argument("sheet heights differ by over 40%, check framing");
    if (run.height_spread>.08f) warn(run,"inconsistent subject heights");
    if (run.baseline_spread>.06f) warn(run,"inconsistent baselines");

    // Preserve relative scale and proportions. Center each bbox horizontally
    // and put all four subjects on one baseline with ~7% padding.
    run.side=2*int(std::round(.57*max_dim));
    const int side=run.side;
    std::vector<ViewSpec> views;
    for (int i=0; i<4; ++i) {
        const auto& b=run.cells[i];
        auto canvas=std::make_shared<ViewCanvas>();
        canvas->side=side;
        canvas->rgba.resize(4*side*side);
        const int dx=(side-b.width())/2-b.x0, dy=(side+max_height)/2-b.y1;
        for (int y=b.y0; y<b.y1; ++y) for (int x=b.x0; x<b.x1; ++x) if (masks[i][y*w+x])
            std::copy_n(pixel(b.quadrant,x,y),4,&canvas->rgba[4*((y+dy)*side+x+dx)]);
        views.push_back({names[i],float(90*i),0,canvas});
    }
    for (int i=0; i<2; ++i) {
        const auto& a=run.cells[i];
        const auto& b=run.cells[i+2];
        const std::string pair=std::string(names[i])+"/"+names[i+2];
        const float ratio=(float(a.width())/a.height())/(float(b.width())/b.height());
        if (std::max(ratio,1.f/ratio)>1.2f) warn(run,pair+" aspect ratios differ by over 20%");
        int hit=0;
        for (int y=0; y<side; ++y) for (int x=0; x<side; ++x)
            hit+=views[i].canvas->rgba[4*(y*side+x)+3]>=128 &&
                 views[i+2].canvas->rgba[4*(y*side+side-1-x)+3]>=128;
        run.mirror_iou[i]=float(hit)/(a.area+b.area-hit);
        if (run.mirror_iou[i]<.7f) warn(run,pair+" low mirrored mask overlap, check order or pose");
        std::printf("[sheet] %s mirrored IoU=%.4f\n",pair.c_str(),run.mirror_iou[i]);
    }
    return views;
}

bool SheetRun::consider(const MeshQuality& candidate) {
    if (!std::isfinite(candidate.score())) throw std::runtime_error("non-finite mesh score");
    scores.push_back(candidate);
    if (best>=0 && candidate.score()<=scores[best].score()) return false;
    best=int(scores.size())-1;
    return true;
}

void SheetRun::write(const TrellisParams& cfg, uint32_t seed, const std::string& status,
                     const std::string& error) const {
    if (cfg.mv_report.empty()) return;
    std::ofstream out(cfg.mv_report,std::ios::binary);
    out.imbue(std::locale::classic());
    out << std::setprecision(9) << "{\n  \"status\":" << json_cli_string(status)
        << ",\n  \"error\":" << json_cli_string(error)
        << ",\n  \"sheet\":" << json_cli_string(cfg.mv_sheet)
        << ",\n  \"sheet_size\":[" << width << ',' << height << "],\n  \"sheet_order\":" << json_cli_string(cfg.sheet_order)
        << ",\n  \"canvas_side\":" << side << ",\n  \"views\":[";
    for (int i=0; i<4; ++i) {
        const auto& b=cells[i];
        out << (i?",":"") << "\n    {\"view\":\"" << names[i] << "\",\"azimuth\":" << 90*i
            << ",\"quadrant\":" << b.quadrant+1 << ",\"bbox\":[" << b.x0 << ',' << b.y0 << ',' << b.x1 << ',' << b.y1
            << "],\"area\":" << b.area << '}';
    }
    out << "],\n  \"height_spread\":" << height_spread << ",\"baseline_spread\":" << baseline_spread
        << ",\n  \"mirror_iou\":{\"front_back\":" << mirror_iou[0] << ",\"right_left\":" << mirror_iou[1]
        << "},\n  \"warnings\":[";
    for (size_t i=0; i<warnings.size(); ++i) out << (i?",":"") << json_cli_string(warnings[i]);
    out << "],\n  \"seed\":" << seed << ",\"tex_seed\":" << (cfg.tex_seed<0 ? seed : uint32_t(cfg.tex_seed))
        << ",\n  \"hy2mv_seeds\":[";
    for (size_t i=0; i<cfg.hy2mv_seeds.size(); ++i) out << (i?",":"") << cfg.hy2mv_seeds[i];
    out << "],\n  \"candidates\":[";
    for (size_t i=0; i<scores.size(); ++i) {
        const auto& m=scores[i];
        out << (i?",":"") << "\n    {\"seed\":" << cfg.hy2mv_seeds.at(i) << ",\"mean_iou\":" << m.mean_iou
            << ",\"min_iou\":" << m.min_iou << ",\"outside\":" << m.outside << ",\"low\":" << m.low
            << ",\"view_iou\":[" << m.view_iou[0] << ',' << m.view_iou[1] << ',' << m.view_iou[2] << ',' << m.view_iou[3] << ']'
            << ",\"major\":" << m.major << ",\"score\":" << m.score() << '}';
    }
    out << "],\n  \"selected_seed\":" << (best<0 ? "null" : std::to_string(cfg.hy2mv_seeds.at(best)))
        << ",\n  \"output\":" << json_cli_string(cfg.output) << "\n}\n";
    out.close();
    if (!out) throw std::runtime_error("cannot write --mv-report: "+cfg.mv_report);
}
} // namespace trellis
