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
#include "trellis_args.h"
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>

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

    printf(bad ? "\n%d check(s) FAILED\n" : "\nall checks passed\n", bad);
    return bad ? 1 : 0;
}
