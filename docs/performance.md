# Performance controls and presets

CLI and server share these settings. Start a new process after changing environment variables. Keep the input image, models, seed, resolution, and step counts fixed for A/B comparisons.

## Always-on optimizations (zero quality loss)

All of these run by default and match unoptimized outputs numerically. Opt-out switches exist only for debugging or tight memory limits.

| Variable | Default | Effect when set |
| --- | --- | --- |
| `TRELLIS_NO_GUIDE_REUSE` | unset | `1` reruns the res-512 shape decoder for mixed-resolution texture guidance (~9.5 s slower at 1024³ + `tex 512`). |
| `TRELLIS_NO_OVERLAP` | unset | `1` runs CPU mesh cleanup after texture inference instead of overlapping it (~9–10 s slower at 512³, ~48 s at 1024³). |
| `TRELLIS_NO_BG_CACHE` | unset | `1` disables both reads and writes of cached BiRefNet logits. |
| `TRELLIS_BG_CACHE` | platform cache dir | Overrides the directory storing 4 MiB float32 BiRefNet matte entries. |
| `TRELLIS_NO_KV_CACHE` | unset | `1` disables persistent cross-attention KV caching (225 MiB @512, 765 MiB @1024 per cond set) and persistent RoPE buffers. |

Default matte cache directory: `%LOCALAPPDATA%\trellis-cpp\bg_cache` on Windows, `$XDG_CACHE_HOME/trellis-cpp/bg_cache` (or `~/.cache/trellis-cpp/bg_cache`) on Linux. Entries are keyed by input SHA-256, format version, model size/mtime, backend, and device. Delete old entries manually to reclaim space.

The CPU overlap worker runs `fill_holes` → `weld` → `fill_holes` → `TriBvh::build` → `remesh_dc` → `clean_mesh` → `drop_small_components` concurrently with GPU `tex_flow + tex_dec` (skipped for retopology and raw mesh/POST dump modes). `cpu_bg` reports worker time overlapped with texture inference, so do not add it to `tex` when reading total wall time.

The persistent KV cache keeps FlashAttention cross-attention K/V at fixed backend addresses (archived on demand within free VRAM; falls back to uncached automatically if allocation fails). Exact SDPA (`--no-fa`), contexts `< 256` keys, and scheduled backends bypass the KV cache.

## Optional fast sampling controls

All approximations start **disabled** so default runs stay exact.

| Variable | Default | Values and behavior |
| --- | --- | --- |
| `TRELLIS_TEX_SKIP` | empty | Zero-based step indices to skip in `tex_flow` (e.g. `3,5,7,9`) or `every2` (skips odd middle steps starting at 3; 12 → 8 steps). Steps `0`, `1`, and the final step always run; 4-step runs are untouched. |
| `TRELLIS_FLOW_EXTRAP` | `linear` | Velocity prediction on skipped steps: `linear` (extrapolate from the last two computed velocities, ratio clamped to `[0, 1.5]`) or `hold` (repeat the last computed velocity). |
| `TRELLIS_MV_ALT` | unset | `1` sets `TRELLIS_MV_STRIDE=2` for multi-view texture blending. |
| `TRELLIS_MV_STRIDE` | `1` | Runs all views on the first 2 and last 2 steps; middle steps evaluate views with `view_idx % stride == step % stride` (`48 → 24` forwards for 4-view 12-step texture at `stride=2`). |
| `TRELLIS_MV_SKIP_MODE` | `reuse` | `reuse` repeats inactive views' last computed velocity; `renorm` blends only active views and renormalizes weights per token. |

## Hardware notes (AMD RX 6700 XT, `gfx1031`)

- **ROCm `gfx1031`:**
  - Strict exact baseline: default flags (`BF16 K/V + F32 acc`).
  - `512³` best speed/quality balance (~89.5 s): `--fa-fast` + `TRELLIS_TEX_SKIP=every2`.
  - `1024³` 4-view (`tex 512`, ~334 s warm / ~368 s cold): **do NOT pass `--fa-fast`** (FP16 FA accumulation causes surface ripple at ~26–28K tokens); keep default `BF16+F32` with `TRELLIS_TEX_SKIP=every2` and `TRELLIS_MV_ALT=1`.
- **Vulkan `gfx1031`:** always pass `--no-fa` (RDNA2 Windows driver falls back to slow `FA_SCALAR`).
- **Windows builds:** both Vulkan and ROCm jobs pass `-DGGML_NATIVE=OFF` so `ggml-cpu.dll` stays portable across CPUs without AVX-512.
- **Public releases:** GitHub Releases automatically build both `trellis-vulkan-windows-x64.zip` (no ROCm required) and self-contained `trellis-rocm-gfx1031-windows-x64.zip` (with bundled ROCm runtime DLLs and `gfx1031` kernels, pinned to verified TheRock `7.15.0a20260728`).

## Example (PowerShell, ROCm `gfx1031`)

```powershell
# 512 single-view balanced (~89.5 s)
$env:TRELLIS_TEX_SKIP = 'every2'
.\trellis-cli.exe .\input.png .\out_512.glb --models .\models --require-gpu `
  --res 512 --tex-res 512 --ss-steps 12 --shape-steps 4 --gsh 1.0 --tex-steps 12 `
  --fa-fast --xatlas --atlas 2048

# 1024 4-view clean (~5m 34s warm, NO --fa-fast!)
$env:TRELLIS_TEX_SKIP = 'every2'
$env:TRELLIS_MV_ALT = '1'
.\trellis-cli.exe --view .\front.jpg:328:15 --view .\right.jpg:90:5 --view .\back.jpg:180:5 --view .\left.jpg:270:5 `
  --mv-stages tex -o .\out_1024_4v.glb --models .\models --require-gpu `
  --res 1024 --tex-res 512 --ss-steps 12 --shape-steps 4 --gsh 1.0 --tex-steps 12 `
  --xatlas --atlas 2048
```
