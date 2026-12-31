#include "mesh_quality.h"
#include "mesh_io.h"
#include "mv_projection.h"
#include "uv_bake.h"
#include <algorithm>
#include <cstdio>
#include <stdexcept>

namespace trellis {
float MeshQuality::score() const {
    // Relative ranking only. The visual hull and floor are soft penalties.
    return .4f*mean_iou + .6f*min_iou - .25f*outside -
           std::max(0.f,low-.12f) - .05f*std::max(0,major-1);
}

MeshQuality measure_mesh(const std::string& path, const std::vector<ViewSpec>& views) {
    Mesh mesh;
    std::string err;
    if (!load_mesh(path,mesh,err)) throw std::runtime_error(path+": "+err);
    return measure_mesh(std::move(mesh), views);
}

MeshQuality measure_mesh(Mesh mesh, const std::vector<ViewSpec>& views) {
    MeshNorm transform;
    if (mesh.verts.size()%3 || !normalize_mesh_trellis(mesh,transform))
        throw std::runtime_error("cannot rank degenerate mesh");
    auto cameras=project_views(views,mesh.verts,mesh.faces);
    MeshQuality result;
    for (const auto& camera : cameras) {
        result.view_iou.at(camera.quarter)=camera.iou;
        result.mean_iou+=camera.iou/cameras.size();
        result.min_iou=std::min(result.min_iou,camera.iou);
    }
    float bottom=mesh.verts[2], top=bottom;
    for (size_t j=2;j<mesh.verts.size();j+=3) {
        bottom=std::min(bottom,mesh.verts[j]);
        top=std::max(top,mesh.verts[j]);
    }
    // Testing a surface point against every silhouette is equivalent to
    // membership in their extruded intersection. No dense voxel grid needed.
    int outside=0, low=0;
    for (int j=0;j<mesh.V();++j) {
        const float* p=&mesh.verts[3*j];
        low+=p[2]<=bottom+.02f*(top-bottom);
        for (const auto& camera : cameras) {
            if (!camera.contains(p)) { ++outside; break; }
        }
    }
    result.outside=float(outside)/mesh.V();
    result.low=float(low)/mesh.V();
    result.major=major_component_count(mesh.V(),mesh.faces);
    return result;
}

std::string rank_meshes(const std::vector<std::string>& paths, const std::vector<ViewSpec>& views) {
    if (paths.empty()) throw std::invalid_argument("no mesh candidates");
    float best=0;
    std::string winner;
    for (const auto& path : paths) {
        const auto m=measure_mesh(path,views);
        std::printf("[rank] mean=%.5f min=%.5f outside=%.5f bottom=%.5f major=%d score=%.5f %s\n",
                    m.mean_iou,m.min_iou,m.outside,m.low,m.major,m.score(),path.c_str());
        if (winner.empty() || m.score()>best) {
            best=m.score();
            winner=path;
        }
    }
    std::printf("[rank] winner=%s\n",winner.c_str());
    return winner;
}
}
