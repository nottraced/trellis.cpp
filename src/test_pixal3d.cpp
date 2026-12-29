// Golden-value check for the Pixal3D view-aligned projection camera.
//
// The expected numbers come from the reference implementation transcribed literally out of
// Pixal3D (ProjGrid.forward + project_points_to_image_batch in
// pixal3d/trainers/flow_matching/mixins/image_conditioned_proj.py, distance_from_fov in
// inference.py) and evaluated in double precision. Everything downstream — which DINOv3 patch a
// DiT token reads, and therefore whether the generated geometry lands on the silhouette — hangs
// off these two functions, and neither has a runtime signal when it is subtly wrong.
//
//   trellis-test-pixal3d
#include "pixal3d.h"
#include "flow_runner.h"
#include "ss_decoder.h"
#include "trellis_args.h"
#include "uv_bake.h"
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Golden { int R, res, tok; double x, y; };

// camera_angle_x = Pixal3D's default, mesh_scale 1, distance derived at 512 with extend_pixel 0.
constexpr double CAX      = 0.8575560450553894;
constexpr double DISTANCE = 1.093750014;

const Golden kGolden[] = {
    { 16,  512,      0,   80.313726,  431.686274 },
    { 16,  512,      1,   72.643930,  439.356070 },
    { 16,  512,     16,   80.313726,  408.261438 },
    { 16,  512,    256,  103.738562,  431.686274 },
    { 16,  512,   4095,  727.578934, -215.578934 },
    { 16,  512,   2055,  272.561922,  504.428833 },
    { 32,  512,      0,   80.313726,  431.686274 },
    { 32,  512,      1,   76.684313,  435.315687 },
    { 32,  512,     32,   80.313726,  420.351676 },
    { 32,  512,   1024,   91.648324,  431.686274 },
    { 32,  512,  32767,  727.578934, -215.578934 },
    { 32,  512,  16391,  262.602800,  460.686808 },
    { 64, 1024,      0,  160.627452,  863.372548 },
    { 64, 1024,      1,  157.092739,  866.907261 },
    { 64, 1024,     64,  160.627452,  852.217864 },
    { 64, 1024,   4096,  171.782136,  863.372548 },
    { 64, 1024, 262143, 1455.157869, -431.157869 },
    { 64, 1024, 131079,  517.995316,  889.704917 },
};

} // namespace

int main() {
    int bad = 0;

    trellis::CameraParams cam = trellis::pixal3d_camera((float)CAX, 1.0f, 512, 0);
    const double dd = std::fabs(cam.distance - DISTANCE);
    printf("distance %.9f (expected %.9f, delta %.2e)\n", cam.distance, DISTANCE, dd);
    if (dd > 1e-5) { printf("  FAIL: camera distance\n"); ++bad; }

    for (const Golden& g : kGolden) {
        const int cx = g.tok / (g.R * g.R), cy = (g.tok / g.R) % g.R, cz = g.tok % g.R;
        float px = 0, py = 0;
        trellis::pixal3d_project_cell(g.R, cx, cy, cz, cam, g.res, px, py);
        const double ex = std::fabs(px - g.x), ey = std::fabs(py - g.y);
        // f32 across a perspective divide at ~1e3 pixel magnitudes: 1e-3 px is the noise floor.
        const bool ok = ex < 2e-3 && ey < 2e-3;
        printf("R=%3d res=%4d tok=%7d  x=%12.6f/%12.6f  y=%12.6f/%12.6f  %s\n",
               g.R, g.res, g.tok, (double)px, g.x, (double)py, g.y, ok ? "ok" : "FAIL");
        if (!ok) ++bad;
    }

    // The projection is defined in normalized image space, which is why one camera solved at 512
    // serves the 1024 stages too: doubling the resolution must exactly double the pixel offset
    // from the image centre.
    for (int tok = 0; tok < 4096; tok += 373) {
        const int cx = tok / 256, cy = (tok / 16) % 16, cz = tok % 16;
        float a[2], b[2];
        trellis::pixal3d_project_cell(16, cx, cy, cz, cam,  512, a[0], a[1]);
        trellis::pixal3d_project_cell(16, cx, cy, cz, cam, 1024, b[0], b[1]);
        for (int k = 0; k < 2; ++k) {
            const double lhs = (b[k] - 512.0), rhs = 2.0 * (a[k] - 256.0);
            if (std::fabs(lhs - rhs) > 2e-3) {
                printf("  FAIL: scale invariance at tok=%d axis=%d (%.6f vs %.6f)\n", tok, k, lhs, rhs);
                ++bad;
            }
        }
    }

    for (float scale : {0.0f, -1.0f, std::numeric_limits<float>::infinity(),
                        std::numeric_limits<float>::quiet_NaN()}) {
        try { (void)trellis::pixal3d_camera((float)CAX, scale); ++bad; }
        catch (const std::invalid_argument&) {}
    }
    trellis::TrellisParams params;
    std::string error;
    for (const char* value : {"", "0", "-1", "nan", "inf", "1e100", "2junk"}) {
        if (trellis::parse_camera_arg("mesh-scale", value, params, error)) ++bad;
        if (trellis::parse_camera_arg("fov", value, params, error)) ++bad;
    }
    if (trellis::parse_camera_arg("fov", "180", params, error)) ++bad;
    for (const char* value : {"-1", "1.5", "nan", "2147483648", "bad"})
        if (trellis::parse_camera_arg("extend-pixel", value, params, error)) ++bad;
    if (!trellis::parse_camera_arg("mesh-scale", "1.5", params, error) || params.mesh_scale != 1.5f) ++bad;
    if (!trellis::parse_camera_arg("fov", "49.13", params, error)) ++bad;
    if (!trellis::parse_camera_arg("extend-pixel", "0", params, error)) ++bad;

    // ---------------------------------------------------------------- multi-view orbit cameras
    constexpr double kPi = 3.14159265358979323846;
    const double f512 = (16.0 / std::tan(CAX * 0.5)) * 512.0 / 32.0;

    // V=1 / (0,0,0) exact identity with base frontal camera.
    {
        const trellis::CameraParams v0 = trellis::pixal3d_camera_view(cam, 0.0f, 0.0f, 0.0f);
        if (v0.rotated || v0.camera_angle_x != cam.camera_angle_x ||
            v0.distance != cam.distance || v0.mesh_scale != cam.mesh_scale) {
            printf("  FAIL: pixal3d_camera_view(0,0,0) must match base camera\n");
            ++bad;
        }
        for (int tok = 0; tok < 4096; tok += 257) {
            const int cx = tok / 256, cy = (tok / 16) % 16, cz = tok % 16;
            float ax, ay, bx, by;
            trellis::pixal3d_project_cell(16, cx, cy, cz, cam, 512, ax, ay);
            trellis::pixal3d_project_cell(16, cx, cy, cz, v0,  512, bx, by);
            if (std::memcmp(&ax, &bx, 4) != 0 || std::memcmp(&ay, &by, 4) != 0) {
                printf("  FAIL: (0,0,0) projection not bit-identical at tok=%d\n", tok);
                ++bad;
            }
        }
    }

    // Orthonormality + right-handedness + Blender Z-up transforms.json cross-check.
    auto check_basis = [&](const char* label, float az, float el, float yaw) {
        const trellis::CameraParams vc = trellis::pixal3d_camera_view(cam, az, el, yaw);
        auto dot = [](const std::array<float,3>& a, const std::array<float,3>& b) {
            return (double)a[0]*b[0] + (double)a[1]*b[1] + (double)a[2]*b[2];
        };
        auto det = [&]() {
            const auto& r = vc.right; const auto& u = vc.up; const auto& b = vc.back;
            return (double)r[0]*((double)u[1]*b[2] - (double)u[2]*b[1])
                 - (double)r[1]*((double)u[0]*b[2] - (double)u[2]*b[0])
                 + (double)r[2]*((double)u[0]*b[1] - (double)u[1]*b[0]);
        };
        const bool ok = std::fabs(dot(vc.right, vc.right) - 1.0) < 1e-6 &&
                        std::fabs(dot(vc.up, vc.up) - 1.0) < 1e-6 &&
                        std::fabs(dot(vc.back, vc.back) - 1.0) < 1e-6 &&
                        std::fabs(dot(vc.right, vc.up)) < 1e-6 &&
                        std::fabs(dot(vc.right, vc.back)) < 1e-6 &&
                        std::fabs(dot(vc.up, vc.back)) < 1e-6 &&
                        std::fabs(det() - 1.0) < 1e-6;
        if (!ok) { printf("  FAIL: basis %s not orthonormal right-handed (det=%.6f)\n", label, det()); ++bad; }

        // Independent double-precision Blender Z-up c2w reference (TencentARC/Pixal3D transforms.json):
        // viewer (x,y,z) -> blender (x,-z,y); frontal c2w_0 = [[1,0,0,0],[0,0,-1,-d],[0,1,0,0],[0,0,0,1]];
        // orbit c2w = R_z(th) * R_x(ph) * c2w_0 (rotating frontal camera around +Z by th and lifting by +ph).
        const double th = ((double)az + (double)yaw) * kPi / 180.0;
        const double ph = (double)el * kPi / 180.0;
        const double ct = std::cos(th), st = std::sin(th), cp = std::cos(ph), sp = std::sin(ph);
        // Apply R_x(ph) to c2w_0 columns: col0=(1,0,0), col1=(0,0,1), col2=(0,-1,0), t=(0,-d,0).
        // Under R_x(ph): (x,y,z) -> (x, y cos - z sin, y sin + z cos)
        // Wait: lifting camera from (0,-d,0) toward +Z_blender requires R_x(-ph)!
        // (0,-d,0) -> (0, -d cos, +d sin). Check!
        auto rot_bl = [&](double x, double y, double z) -> std::array<double,3> {
            const double x1 = x;
            const double y1 = y * cp + z * sp;
            const double z1 = -y * sp + z * cp;
            return { x1 * ct - y1 * st, x1 * st + y1 * ct, z1 };
        };
        const auto r_bl = rot_bl(1, 0, 0);
        const auto u_bl = rot_bl(0, 0, 1);
        const auto b_bl = rot_bl(0, -1, 0);
        const auto c_bl = rot_bl(0, -cam.distance, 0);
        const std::array<double,3> pts[] = {
            { 0, 0, 1 }, { 1, 0, 0 }, { 0, 0, -1 }, { -1, 0, 0 },
            { 0, 1, 0 }, { 0, -1, 0 }, { 0.6, -0.4, 0.8 }, { -0.7, 0.5, -0.3 }
        };
        for (const auto& g : pts) {
            float px, py, dep;
            trellis::pixal3d_project_point((float)g[0], (float)g[1], (float)g[2], vc, 512, px, py, dep);
            const double s = 1.0 / (2.0 * cam.mesh_scale);
            const double wx = g[0] * s - c_bl[0], wy = -g[2] * s - c_bl[1], wz = g[1] * s - c_bl[2];
            const double xc = r_bl[0]*wx + r_bl[1]*wy + r_bl[2]*wz;
            const double yc = u_bl[0]*wx + u_bl[1]*wy + u_bl[2]*wz;
            const double zc = b_bl[0]*wx + b_bl[1]*wy + b_bl[2]*wz;
            const double exp_d = -zc;
            const double exp_x = f512 * xc / (exp_d + 1e-8) + 256.0;
            const double exp_y = -f512 * yc / (exp_d + 1e-8) + 256.0;
            if (std::fabs(px - exp_x) > 2e-3 || std::fabs(py - exp_y) > 2e-3 || std::fabs(dep - exp_d) > 1e-5) {
                printf("  FAIL: %s pt(%g,%g,%g) got (%.4f,%.4f,d=%.5f) want (%.4f,%.4f,d=%.5f)\n",
                       label, g[0], g[1], g[2], px, py, dep, exp_x, exp_y, exp_d);
                ++bad;
            }
        }
    };
    check_basis("(0,0)",     0,   0,  0);
    check_basis("(90,0)",   90,   0,  0);
    check_basis("(180,0)", 180,   0,  0);
    check_basis("(270,0)", 270,   0,  0);
    check_basis("(0,90)",    0,  90,  0);
    check_basis("(0,-90)",   0, -90,  0);
    check_basis("(45,30)",  45,  30,  0);
    check_basis("(30,15)+60", 30, 15, 60);

    // Exact landmark sanity checks on cardinal views: expected center / near / far / left / right / top / bottom.
    struct LandmarkCase { const char* name; float az, el; float gx, gy, gz; int sx, sy; float d_sign; };
    // sx: -1 left (<256), 0 center (==256), +1 right (>256)
    // sy: -1 top  (<256), 0 center (==256), +1 bottom (>256)
    // d_sign: -1 closer than center (d - s), 0 same (d), +1 farther (d + s)
    const LandmarkCase kLandmarks[] = {
        { "front->cam0",   0,   0,  0,  0,  1,  0,  0, -1 },
        { "back->cam0",    0,   0,  0,  0, -1,  0,  0, +1 },
        { "right->cam0",   0,   0,  1,  0,  0, +1,  0,  0 },
        { "top->cam0",     0,   0,  0,  1,  0,  0, -1,  0 },
        { "right->cam90", 90,   0,  1,  0,  0,  0,  0, -1 },
        { "front->cam90", 90,   0,  0,  0,  1, -1,  0,  0 },
        { "back->cam90",  90,   0,  0,  0, -1, +1,  0,  0 },
        { "top->cam90",   90,   0,  0,  1,  0,  0, -1,  0 },
        { "back->cam180", 180,  0,  0,  0, -1,  0,  0, -1 },
        { "right->cam180",180,  0,  1,  0,  0, -1,  0,  0 },
        { "left->cam180", 180,  0, -1,  0,  0, +1,  0,  0 },
        { "left->cam270", 270,  0, -1,  0,  0,  0,  0, -1 },
        { "front->cam270",270,  0,  0,  0,  1, +1,  0,  0 },
        { "back->cam270", 270,  0,  0,  0, -1, -1,  0,  0 },
        { "top->top",       0, 90,  0,  1,  0,  0,  0, -1 },
        { "bot->top",       0, 90,  0, -1,  0,  0,  0, +1 },
        { "front->top",     0, 90,  0,  0,  1,  0, +1,  0 },
        { "back->top",      0, 90,  0,  0, -1,  0, -1,  0 },
        { "right->top",     0, 90,  1,  0,  0, +1,  0,  0 },
        { "bot->bot",       0,-90,  0, -1,  0,  0,  0, -1 },
        { "front->bot",     0,-90,  0,  0,  1,  0, -1,  0 },
        { "back->bot",      0,-90,  0,  0, -1,  0, +1,  0 },
    };
    const float half_s = 0.5f / cam.mesh_scale;
    for (const LandmarkCase& lc : kLandmarks) {
        const trellis::CameraParams vc = trellis::pixal3d_camera_view(cam, lc.az, lc.el, 0.0f);
        float px, py, dep;
        trellis::pixal3d_project_point(lc.gx, lc.gy, lc.gz, vc, 512, px, py, dep);
        const float dx = px - 256.0f, dy = py - 256.0f;
        const float exp_d = cam.distance + lc.d_sign * half_s;
        const bool ok_x = lc.sx == 0 ? std::fabs(dx) < 1e-3f : (lc.sx > 0 ? dx > 50.0f : dx < -50.0f);
        const bool ok_y = lc.sy == 0 ? std::fabs(dy) < 1e-3f : (lc.sy > 0 ? dy > 50.0f : dy < -50.0f);
        const bool ok_d = std::fabs(dep - exp_d) < 1e-5f;
        if (!ok_x || !ok_y || !ok_d) {
            printf("  FAIL: landmark %s got (%.3f,%.3f,d=%.5f) want sx=%d sy=%d d=%.5f\n",
                   lc.name, px, py, dep, lc.sx, lc.sy, exp_d);
            ++bad;
        }
    }

    // Oblique (45, 30): a landmark along the camera ray lands at exact center (256, 256), depth = distance - s.
    {
        const trellis::CameraParams vc = trellis::pixal3d_camera_view(cam, 45.0f, 30.0f, 0.0f);
        float px, py, dep;
        trellis::pixal3d_project_point(vc.back[0], vc.back[1], vc.back[2], vc, 512, px, py, dep);
        if (std::fabs(px - 256.0f) > 1e-3f || std::fabs(py - 256.0f) > 1e-3f ||
            std::fabs(dep - (cam.distance - half_s)) > 1e-5f) {
            printf("  FAIL: oblique ray center (%.4f,%.4f,d=%.5f)\n", px, py, dep);
            ++bad;
        }
        // Scale invariance on rotated camera (512 vs 1024).
        float px2, py2, dep2;
        trellis::pixal3d_project_point(0.4f, -0.3f, 0.7f, vc, 1024, px2, py2, dep2);
        trellis::pixal3d_project_point(0.4f, -0.3f, 0.7f, vc,  512, px,  py,  dep);
        if (std::fabs((px2 - 512.0f) - 2.0f * (px - 256.0f)) > 2e-3f ||
            std::fabs((py2 - 512.0f) - 2.0f * (py - 256.0f)) > 2e-3f) {
            printf("  FAIL: rotated scale invariance\n");
            ++bad;
        }
    }

    // yaw_offset equivalence.
    {
        const trellis::CameraParams a = trellis::pixal3d_camera_view(cam, 30.0f, 15.0f, 60.0f);
        const trellis::CameraParams b = trellis::pixal3d_camera_view(cam, 90.0f, 15.0f,  0.0f);
        for (int k = 0; k < 3; ++k) {
            if (std::fabs(a.right[k] - b.right[k]) > 1e-6f ||
                std::fabs(a.up[k]    - b.up[k])    > 1e-6f ||
                std::fabs(a.back[k]  - b.back[k])  > 1e-6f) {
                printf("  FAIL: yaw_offset equivalence axis %d\n", k);
                ++bad;
            }
        }
    }

    // Relative orbit poses: the first camera defines the front even when it is elevated.
    {
        const auto first = trellis::pixal3d_camera_view(cam, 90, 30);
        const auto next = trellis::pixal3d_camera_view(cam, 90, 60);
        const auto rel = trellis::pixal3d_relative_camera(first, next);
        if (std::fabs(rel.back[1] - 0.5f) > 1e-6f || std::fabs(rel.back[2] - 0.8660254f) > 1e-6f)
            ++bad;
    }

    // Distinct per-token prefixes and spatial ramps expose wrong view weights or camera reuse.
    {
        std::vector<float> a(1029 * 1024), b(a.size());
        for (size_t i = 0; i < a.size(); ++i) {
            a[i] = (float)(i / 1024);
            b[i] = 2.0f * a[i] + 3.0f;
        }
        const auto right = trellis::pixal3d_camera_view(cam, 90, 0);
        const auto front_pc = trellis::pixal3d_proj_cond(a, 512, 16, 1024, cam, nullptr, nullptr, nullptr, 0);
        const auto right_pc = trellis::pixal3d_proj_cond(b, 512, 16, 1024, right, nullptr, nullptr, nullptr, 0);
        const auto single = trellis::pixal3d_ss_multiview({{a, right}});
        if (single.global != front_pc.global || single.proj != front_pc.proj) ++bad;
        const auto mean = trellis::pixal3d_ss_multiview({{a, cam}, {b, right}});
        for (size_t i = 0; i < mean.global.size(); ++i)
            if (mean.global[i] != (a[i] + b[i]) / 2) { ++bad; break; }
        for (size_t i = 0; i < mean.proj.size(); ++i)
            if (mean.proj[i] != (front_pc.proj[i] + right_pc.proj[i]) / 2) { ++bad; break; }
        // Cell 4095 projects beyond the top-right and top-left edges respectively.
        // Neither contribution is masked or downweighted.
        if (mean.proj[4095 * 1024] != (a[36 * 1024] + b[5 * 1024]) / 2) {
            printf("  FAIL: out-of-frame border mean\n");
            ++bad;
        }

        trellis::SamplerParams sp;
        sp.guidance_rescale = 0.7f;
        sp.rescale_t = 5.0f;
        int pos = 0, neg = 0;
        const std::vector<float> zeros(mean.global.size());
        auto fwd = [&](const std::vector<float>& x, float, const trellis::FlowCond& c) {
            if (c.proj == mean.proj.data() && c.cond == mean.global.data()) ++pos;
            else if (!c.proj && c.cond == zeros.data()) ++neg;
            else ++bad;
            return x;
        };
        trellis::sample_flow(fwd, {1, 2, 3, 4}, {mean.global.data(), mean.proj.data()},
                             {zeros.data(), nullptr}, sp);
        if (pos != 12 || neg != 10) { printf("  FAIL: SS forwards %d + %d\n", pos, neg); ++bad; }
    }

    // Invalid view angle rejection.
    for (float el : {-95.0f, 95.0f, std::numeric_limits<float>::quiet_NaN()}) {
        try { (void)trellis::pixal3d_camera_view(cam, 0.0f, el, 0.0f); ++bad; }
        catch (const std::invalid_argument&) {}
    }

    // ---------------------------------------------------------------- Shape MV 512 accumulator + schedule
    {
        std::vector<std::vector<float>> feats(4, std::vector<float>(1029 * 1024));
        for (int v = 0; v < 4; ++v)
            for (size_t i = 0; i < feats[v].size(); ++i)
                feats[v][i] = (float)(v + 1) * 0.25f + (float)((i / 1024) % 97) * 0.01f + (float)(i % 1024) * 1e-4f;
        const std::vector<std::array<int,3>> coords = {
            { 16, 16, 16 }, // center
            {  0,  0,  0 }, // corner
            { 31, 31, 31 }, // out-of-frame on rotated views (border clamped)
            {  8, 24,  4 },
        };
        std::vector<trellis::Pixal3DView> views;
        std::vector<trellis::ProjCond> per_view;
        const float azs[4] = { 0.0f, 90.0f, 180.0f, 270.0f };
        for (int v = 0; v < 4; ++v) {
            const auto vc = trellis::pixal3d_camera_view(cam, azs[v], 0.0f);
            views.push_back({ feats[v], vc, nullptr });
            per_view.push_back(trellis::pixal3d_proj_cond(feats[v], 512, 32, 2048, vc, &coords, nullptr, nullptr, 512));
        }

        // Single-view identity at proj_ch=2048.
        const auto single = trellis::pixal3d_proj_multiview({ views[0] }, 512, 32, 2048, &coords, nullptr, 512);
        if (single.proj_ch != 2048 || single.n_global != 5 ||
            single.global != per_view[0].global || single.proj != per_view[0].proj) {
            printf("  FAIL: Shape MV single-view identity\n");
            ++bad;
        }

        // 4-view arithmetic mean (LR half, HR half, global CLS+4reg, border clamp included).
        const auto mv = trellis::pixal3d_proj_multiview(views, 512, 32, 2048, &coords, nullptr, 512);
        if (mv.proj_ch != 2048 || mv.global.size() != 5 * 1024 || mv.proj.size() != coords.size() * 2048) {
            printf("  FAIL: Shape MV output dimensions\n");
            ++bad;
        } else {
            for (size_t i = 0; i < mv.global.size(); ++i) {
                float s = 0.0f;
                for (int v = 0; v < 4; ++v) s += per_view[v].global[i];
                if (std::fabs(mv.global[i] - s / 4.0f) > 1e-6f) {
                    printf("  FAIL: Shape MV global mean mismatch at %zu\n", i);
                    ++bad; break;
                }
            }
            for (size_t i = 0; i < mv.proj.size(); ++i) {
                float s = 0.0f;
                for (int v = 0; v < 4; ++v) s += per_view[v].proj[i];
                if (std::fabs(mv.proj[i] - s / 4.0f) > 1e-6f) {
                    printf("  FAIL: Shape MV proj mean mismatch at %zu\n", i);
                    ++bad; break;
                }
            }
        }
        try { (void)trellis::pixal3d_proj_multiview({}, 512, 32, 2048, &coords, nullptr, 512); ++bad; }
        catch (const std::invalid_argument&) {}

        // Official Shape MV sampler schedule: 12 steps, CFG=7.5, rescale=0.5, gi=[0.6,1.0], rescale_t=3 -> 21 forwards.
        trellis::SamplerParams sp;
        sp.steps = 12;
        sp.guidance_strength = 7.5f;
        sp.guidance_rescale = 0.5f;
        sp.gi0 = 0.6f;
        sp.gi1 = 1.0f;
        sp.rescale_t = 3.0f;
        sp.sigma_min = 1e-5f;
        int pos = 0, neg = 0;
        const std::vector<float> zeros(mv.global.size(), 0.0f);
        auto fwd = [&](const std::vector<float>& x, float, const trellis::FlowCond& c) {
            if (c.proj == mv.proj.data() && c.cond == mv.global.data()) ++pos;
            else if (!c.proj && c.cond == zeros.data()) ++neg;
            else ++bad;
            return x;
        };
        trellis::sample_flow(fwd, {1, 2, 3, 4}, {mv.global.data(), mv.proj.data()},
                             {zeros.data(), nullptr}, sp);
        if (pos != 12 || neg != 9) {
            printf("  FAIL: Shape MV forwards %d + %d (expected 12 + 9 = 21)\n", pos, neg);
            ++bad;
        }
    }

    // ---------------------------------------------------------------- Shape MV HR cascade (512->1024/1536)
    {
        constexpr size_t HR_TOKS = 5 + 64 * 64;   // 5 global + 64x64 patch grid for S=1024
        std::vector<std::vector<float>> feats_hr(4, std::vector<float>(HR_TOKS * 1024));
        for (int v = 0; v < 4; ++v)
            for (size_t i = 0; i < feats_hr[v].size(); ++i)
                feats_hr[v][i] = (float)(v + 1) * 0.125f + (float)((i / 1024) % 131) * 0.005f + (float)(i % 1024) * 5e-5f;

        for (int grid_res : {64, 96}) {
            const int hi = grid_res - 1;
            const std::vector<std::array<int,3>> coords = {
                { grid_res / 2, grid_res / 2, grid_res / 2 }, // center
                {  0,  0,  0 },                               // corner
                { hi, hi, hi },                               // out-of-frame on rotated views (border clamped)
                { grid_res / 4, (3 * grid_res) / 4, grid_res / 8 },
            };
            std::vector<trellis::Pixal3DView> views;
            std::vector<trellis::ProjCond> per_view;
            const float azs[4] = { 0.0f, 90.0f, 180.0f, 270.0f };
            for (int v = 0; v < 4; ++v) {
                const auto vc = trellis::pixal3d_camera_view(cam, azs[v], 0.0f);
                views.push_back({ feats_hr[v], vc, nullptr });
                per_view.push_back(trellis::pixal3d_proj_cond(feats_hr[v], 1024, grid_res, 2048, vc, &coords, nullptr, nullptr, 512));
            }

            // Single-view identity at S=1024, proj_ch=2048, naf_out=512.
            const auto single = trellis::pixal3d_proj_multiview({ views[0] }, 1024, grid_res, 2048, &coords, nullptr, 512);
            if (single.proj_ch != 2048 || single.n_global != 5 ||
                single.global != per_view[0].global || single.proj != per_view[0].proj) {
                printf("  FAIL: Shape MV HR grid=%d single-view identity\n", grid_res);
                ++bad;
            }

            // 4-view arithmetic mean (LR half, HR half, global CLS+4reg, border clamp included).
            const auto mv = trellis::pixal3d_proj_multiview(views, 1024, grid_res, 2048, &coords, nullptr, 512);
            if (mv.proj_ch != 2048 || mv.global.size() != 5 * 1024 || mv.proj.size() != coords.size() * 2048) {
                printf("  FAIL: Shape MV HR grid=%d output dimensions\n", grid_res);
                ++bad;
            } else {
                for (size_t i = 0; i < mv.global.size(); ++i) {
                    float s = 0.0f;
                    for (int v = 0; v < 4; ++v) s += per_view[v].global[i];
                    if (std::fabs(mv.global[i] - s / 4.0f) > 1e-6f) {
                        printf("  FAIL: Shape MV HR grid=%d global mean mismatch at %zu\n", grid_res, i);
                        ++bad; break;
                    }
                }
                for (size_t i = 0; i < mv.proj.size(); ++i) {
                    float s = 0.0f;
                    for (int v = 0; v < 4; ++v) s += per_view[v].proj[i];
                    if (std::fabs(mv.proj[i] - s / 4.0f) > 1e-6f) {
                        printf("  FAIL: Shape MV HR grid=%d proj mean mismatch at %zu\n", grid_res, i);
                        ++bad; break;
                    }
                }
            }

            // Scale invariance between S=512 and S=1024 on rotated camera for grid_res 64/96.
            const auto vc90 = trellis::pixal3d_camera_view(cam, 90.0f, 15.0f);
            for (const auto& c : coords) {
                float x5 = 0.0f, y5 = 0.0f, x10 = 0.0f, y10 = 0.0f;
                trellis::pixal3d_project_cell(grid_res, c[0], c[1], c[2], vc90,  512, x5,  y5);
                trellis::pixal3d_project_cell(grid_res, c[0], c[1], c[2], vc90, 1024, x10, y10);
                if (std::fabs((x10 - 512.0f) - 2.0f * (x5 - 256.0f)) > 2e-3f ||
                    std::fabs((y10 - 512.0f) - 2.0f * (y5 - 256.0f)) > 2e-3f) {
                    printf("  FAIL: Shape MV HR grid=%d rotated scale invariance\n", grid_res);
                    ++bad; break;
                }
            }
        }

        // Token-count mismatch rejection: S=512 DINO stream passed with S=1024.
        bool rejected = false;
        try {
            std::vector<float> short_dino((5 + 32 * 32) * 1024, 0.0f);
            const std::vector<std::array<int,3>> c1 = { { 32, 32, 32 } };
            (void)trellis::pixal3d_proj_multiview({ { short_dino, cam, nullptr } }, 1024, 64, 2048, &c1, nullptr, 512);
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        if (!rejected) {
            printf("  FAIL: Shape MV HR must reject S=512 DINO token count when S=1024\n");
            ++bad;
        }
    }

    // ---------------------------------------------------------------- CLI parsing for Shape MV, floor slabs, ss64 dump
    {
        auto parse = [](std::initializer_list<const char*> args, trellis::TrellisParams& out) {
            std::vector<char*> argv;
            argv.reserve(args.size());
            for (const char* s : args) argv.push_back(const_cast<char*>(s));
            return trellis::parse_args((int)argv.size(), argv.data(), out);
        };
        trellis::TrellisParams p;
        if (!parse({"trellis-cli", "f.png", "o.glb", "--model", "pixal3d",
                    "--view", "r.png:90", "--mv-stages", "ss,shape",
                    "--drop-floor-slabs", "--dump-ss64", "/tmp/test_ss64.bin"}, p)) {
            printf("  FAIL: parse_args rejected valid Shape MV flags\n");
            ++bad;
        } else {
            std::vector<trellis::ViewSpec> vs;
            std::string err;
            if (p.mv_stages != 3 || !p.drop_floor_slabs || p.dump_ss64 != "/tmp/test_ss64.bin" ||
                !trellis::resolve_views(p, vs, err) || vs.size() != 2) {
                printf("  FAIL: parsed Shape MV flags mismatch (mv=%u slab=%d dump=%s err=%s)\n",
                       p.mv_stages, (int)p.drop_floor_slabs, p.dump_ss64.c_str(), err.c_str());
                ++bad;
            }
        }
        for (const char* ok_stage : {"ss", "shape", "ss,shape", "all"}) {
            trellis::TrellisParams q;
            std::vector<trellis::ViewSpec> vs;
            std::string err;
            if (!parse({"trellis-cli", "f.png", "o.glb", "--model", "pixal3d",
                        "--view", "r.png:90", "--mv-stages", ok_stage}, q) ||
                !trellis::resolve_views(q, vs, err)) {
                printf("  FAIL: Pixal3D should accept --mv-stages %s (%s)\n", ok_stage, err.c_str());
                ++bad;
            }
        }
        for (const char* bad_stage : {"tex", "ss,tex", "shape,tex", "none"}) {
            trellis::TrellisParams q;
            std::vector<trellis::ViewSpec> vs;
            std::string err;
            if (!parse({"trellis-cli", "f.png", "o.glb", "--model", "pixal3d",
                        "--view", "r.png:90", "--mv-stages", bad_stage}, q) ||
                trellis::resolve_views(q, vs, err)) {
                printf("  FAIL: Pixal3D should reject --mv-stages %s\n", bad_stage);
                ++bad;
            }
        }
        // HR cascade CLI parsing (1024 and 1536, ss,shape and shape).
        for (int res : {1024, 1536}) {
            const std::string rs = std::to_string(res);
            for (const char* st : {"ss,shape", "shape"}) {
                trellis::TrellisParams q;
                std::vector<trellis::ViewSpec> vs;
                std::string err;
                if (!parse({"trellis-cli", "f.png", "o.glb", "--model", "pixal3d",
                            "--view", "r.png:90", "--mv-stages", st,
                            "--res", rs.c_str(), "--no-texture"}, q) ||
                    !trellis::resolve_views(q, vs, err) ||
                    !q.res_explicit || !q.cascade || q.hr_res != res || q.texture ||
                    q.mv_stages != (std::string(st) == "shape" ? 2u : 3u)) {
                    printf("  FAIL: HR cascade CLI parse failed for --mv-stages %s --res %d (%s)\n",
                           st, res, err.c_str());
                    ++bad;
                }
            }
        }
        trellis::TrellisParams def;
        if (def.drop_floor_slabs || !def.dump_ss64.empty()) {
            printf("  FAIL: --drop-floor-slabs and --dump-ss64 must default off/empty\n");
            ++bad;
        }
    }

    // ---------------------------------------------------------------- drop_floor_slabs unit tests
    {
        auto add_box = [](std::vector<float>& v, std::vector<int32_t>& f,
                          float x0, float y0, float z0, float x1, float y1, float z1,
                          bool extra_faces = false) {
            const int b = (int)(v.size() / 3);
            const float pts[8][3] = {
                {x0,y0,z0}, {x1,y0,z0}, {x1,y1,z0}, {x0,y1,z0},
                {x0,y0,z1}, {x1,y0,z1}, {x1,y1,z1}, {x0,y1,z1},
            };
            for (auto& pt : pts) { v.push_back(pt[0]); v.push_back(pt[1]); v.push_back(pt[2]); }
            const int32_t tris[12][3] = {
                {0,2,1},{0,3,2}, {4,5,6},{4,6,7},
                {0,1,5},{0,5,4}, {2,3,7},{2,7,6},
                {0,4,7},{0,7,3}, {1,2,6},{1,6,5},
            };
            for (auto& t : tris) { f.push_back(b+t[0]); f.push_back(b+t[1]); f.push_back(b+t[2]); }
            if (extra_faces) {
                // Attach a small cap pyramid sharing vertex b+2 so this is unambiguously the main component.
                const int tip = (int)(v.size() / 3);
                v.push_back((x0+x1)*0.5f); v.push_back(y1); v.push_back((z0+z1)*0.5f);
                f.push_back(b+2); f.push_back(b+3); f.push_back(tip);
                f.push_back(b+3); f.push_back(b+7); f.push_back(tip);
                f.push_back(b+7); f.push_back(b+6); f.push_back(tip);
                f.push_back(b+6); f.push_back(b+2); f.push_back(tip);
            }
        };
        auto add_slab = [](std::vector<float>& v, std::vector<int32_t>& f,
                           float x0, float z0, float x1, float z1, float y0, float y1) {
            const int b = (int)(v.size() / 3);
            v.insert(v.end(), {x0,y0,z0, x1,y0,z0, x1,y0,z1, x0,y0,z1,
                               x0,y1,z0, x1,y1,z0, x1,y1,z1, x0,y1,z1});
            // Top+bottom horizontal quads joined by one thin side quad -> 1 connected thin slab.
            f.insert(f.end(), {b+0,b+1,b+2, b+0,b+2,b+3, b+4,b+6,b+5, b+4,b+7,b+6,
                               b+0,b+4,b+5, b+0,b+5,b+1});
        };

        std::vector<float> v; std::vector<int32_t> f;
        add_box(v, f, -0.2f, 0.0f, -0.2f, 0.2f, 1.0f, 0.2f, true);   // main body (16 faces, H=1.0)
        add_slab(v, f, -0.3f, -0.3f, 0.3f, 0.3f, 0.002f, 0.006f);     // thin bottom slab (6 faces -> DROP)
        add_box(v, f, -0.4f, 0.0f, -0.4f, 0.4f, 0.05f, 0.4f, false);  // thick pedestal (12 faces -> KEEP)
        // Small vertical wall inside bottom 10% (mean |ny| = 0 -> KEEP)
        const int wb = (int)(v.size() / 3);
        v.insert(v.end(), {0.42f,0.0f,0.0f, 0.48f,0.0f,0.0f, 0.48f,0.008f,0.0f, 0.42f,0.008f,0.0f});
        f.insert(f.end(), {wb+0,wb+1,wb+2, wb+0,wb+2,wb+3});
        // Two unreferenced stray vertices (must be compacted)
        v.insert(v.end(), {9.0f, -5.0f, 9.0f, -9.0f, 5.0f, -9.0f});

        auto v2 = v; auto f2 = f;
        const auto st = trellis::drop_floor_slabs(v2, f2);
        if (st.components_total != 4 || st.components_dropped != 1 || st.faces_dropped != 6 ||
            st.unreferenced_verts_dropped != 10 || f2.size() / 3 != 30) {
            printf("  FAIL: drop_floor_slabs geom (tot=%d drop=%d fdrop=%d udrop=%d F=%zu)\n",
                   st.components_total, st.components_dropped, st.faces_dropped,
                   st.unreferenced_verts_dropped, f2.size() / 3);
            ++bad;
        }

        // Mask-gated: keep slab when 50% (<=60%) of its vertices are unsupported.
        auto v3 = v; auto f3 = f;
        const auto st_keep = trellis::drop_floor_slabs(v3, f3, [](const float* p) {
            return p[0] >= 0.0f; // half of symmetric slab supported
        });
        if (st_keep.components_dropped != 0 || st_keep.unreferenced_verts_dropped != 2 || f3.size() / 3 != 36) {
            printf("  FAIL: drop_floor_slabs mask keep (drop=%d udrop=%d F=%zu)\n",
                   st_keep.components_dropped, st_keep.unreferenced_verts_dropped, f3.size() / 3);
            ++bad;
        }

        // Mask-gated: drop slab when 100% (>60%) of its vertices are unsupported.
        auto v4 = v; auto f4 = f;
        const auto st_drop = trellis::drop_floor_slabs(v4, f4, [](const float* p) {
            return p[1] > 0.02f; // bottom slab unsupported
        });
        if (st_drop.components_dropped != 1 || st_drop.faces_dropped != 6 || f4.size() / 3 != 30) {
            printf("  FAIL: drop_floor_slabs mask drop (drop=%d fdrop=%d F=%zu)\n",
                   st_drop.components_dropped, st_drop.faces_dropped, f4.size() / 3);
            ++bad;
        }
    }

    // ---------------------------------------------------------------- dump_ss64_logits unit test
    {
        std::vector<float> logits(64 * 64 * 64, -1.0f);
        logits[((10 * 64) + 6) * 64 + 12] = 2.5f;  // y64=6 -> y32=3
        logits[((10 * 64) + 7) * 64 + 12] = 1.5f;  // y64=7 -> same y32=3
        logits[((20 * 64) + 8) * 64 + 14] = 3.0f;  // y64=8 -> y32=4
        const auto c32 = trellis::ss_coords(logits, 64, 32);
        const std::string pbin = "/tmp/trellis_test_ss64.bin";
        const std::string pmeta = pbin + ".json";
        std::string derr;
        if (c32.size() != 2 || !trellis::dump_ss64_logits(pbin, logits, c32, &derr)) {
            printf("  FAIL: dump_ss64_logits (%s)\n", derr.c_str());
            ++bad;
        } else {
            std::ifstream in(pbin, std::ios::binary | std::ios::ate);
            const auto sz = in.tellg();
            std::ifstream mj(pmeta);
            const std::string meta((std::istreambuf_iterator<char>(mj)), std::istreambuf_iterator<char>());
            if (sz != (std::streamoff)(64 * 64 * 64 * sizeof(float)) ||
                meta.find("\"n64\": 3") == std::string::npos ||
                meta.find("\"n32\": 2") == std::string::npos) {
                printf("  FAIL: dump_ss64_logits output check (sz=%lld)\n", (long long)sz);
                ++bad;
            }
        }
        std::remove(pbin.c_str());
        std::remove(pmeta.c_str());
    }

    printf(bad ? "\n%d check(s) FAILED\n" : "\nall checks passed\n", bad);
    return bad ? 1 : 0;
}
