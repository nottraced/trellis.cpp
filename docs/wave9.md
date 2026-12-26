# Wave 9 performance controls

The CLI and server use the same settings. Start a new process after changing environment variables. Keep the image, model files, seed, resolution, and step counts fixed for comparisons.

## Default optimizations

| Variable | Default | Effect when set |
| --- | --- | --- |
| `TRELLIS_NO_GUIDE_REUSE` | unset | `1` reruns the 512 shape decoder for mixed-resolution texture guidance. |
| `TRELLIS_NO_OVERLAP` | unset | `1` runs mesh cleanup after texture inference. Useful when host memory is tight. |
| `TRELLIS_NO_BG_CACHE` | unset | `1` bypasses both reads and writes of BiRefNet logits. |
| `TRELLIS_BG_CACHE` | platform cache directory | Overrides the directory for 4 MiB float32 entries. |
| `TRELLIS_NO_KV_CACHE` | unset | `1` disables the cross-attention cache and persistent RoPE tables. |

The default matte directory is `%LOCALAPPDATA%\trellis-cpp\bg_cache` on Windows and `$XDG_CACHE_HOME/trellis-cpp/bg_cache` on Linux, falling back to `~/.cache/trellis-cpp/bg_cache`. Entries are keyed by file contents, format version, model size and modification time, build backend and requested device. Delete old entries manually to reclaim space. Clear the cache if replacing weights while preserving both size and timestamp. Cache hits still use the original image, sigmoid, resize and crop.

The mesh worker runs through remesh cleanup. It skips retopology and raw mesh or POST dump runs. `cpu_bg` measures worker time including initial hole filling. It can overlap the texture stage, so adding both timings overstates elapsed time. Compare the final wall time instead.

The direct backend keeps the prepared FlashAttention cross-attention keys and values at fixed addresses. Extra conditions are archived on demand, subject to available memory. For 30 blocks at width 1536, one set takes 225 MiB with 1029 keys or 765 MiB with 4101 keys, including padding. A single unguided view uses one set. Switching between two conditions can use three sets including the live buffer. Allocation failure at setup retries the uncached graph. The scheduler uses the original input uploads. Exact SDPA and contexts shorter than 256 keys skip the KV cache.

## Optional sampling changes

All approximations start disabled. They can change geometry or appearance. Test one at a time.

| Variable | Default | Values and precedence |
| --- | --- | --- |
| `TRELLIS_FLOW_SKIP` | empty | Zero-based list such as `3,5,7,9` or `every2`. |
| `TRELLIS_SS_SKIP`, `TRELLIS_SHAPE_SKIP`, `TRELLIS_TEX_SKIP` | inherit global schedule | Override the schedule for a stage. Shape applies to both cascade flows. |
| `TRELLIS_FLOW_EXTRAP` | `linear` | Use the last two computed velocities with a slope multiplier capped at 1.5, or set `hold` to repeat the last one. |
| `TRELLIS_CFG_NEG_STRIDE` | `1` | Refresh the negative branch every k computed guided steps, always including first and last. |
| `TRELLIS_SS_NEG_CACHE` | unset | `1` sets the sparse-structure negative stride to 2. |
| `TRELLIS_SS_NEG_STRIDE` | inherit | Overrides the alias and global stride for SS. Set to `1` to disable. |
| `TRELLIS_SS_GI0`, `TRELLIS_SS_GI1` | `0.6`, `1.0` | Inclusive guidance interval in rescaled time. Each bound must be in [0, 1]. |
| `TRELLIS_MV_ALT`, `TRELLIS_MV_STRIDE` | unset, `1` | `ALT=1` selects stride 2. Explicit stride takes priority. |
| `TRELLIS_MV_SKIP_MODE` | `reuse` | Repeat inactive views' latest velocities, or use `renorm` to normalize only active views per token. |

Steps 0, 1 and the final step always run. `every2` skips odd middle steps starting at 3 and leaves four-step runs intact. Whole-step skips bypass all branches and views. On remaining steps, view alternation runs every view for the first two and last two steps. The middle steps select views with the same remainder as the step index modulo the stride. In `renorm` mode, empty selections use all views, and zero active weight uses a uniform blend.

## Single-view example in PowerShell

Run the baseline twice to separate a cold matte cache from a warm one. The example uses an existing local model directory.

```powershell
$common = @('--models', '.\models', '--res', '512', '--steps', '12', '--seed', '42')
.\trellis-cli.exe .\input.png .\baseline.glb @common
.\trellis-cli.exe .\input.png .\warm.glb @common

$env:TRELLIS_TEX_SKIP = 'every2'
.\trellis-cli.exe .\input.png .\tex8.glb @common
Remove-Item Env:TRELLIS_TEX_SKIP

$env:TRELLIS_SS_NEG_CACHE = '1'
.\trellis-cli.exe .\input.png .\ss-neg.glb @common
Remove-Item Env:TRELLIS_SS_NEG_CACHE
```

The texture test should report eight computed steps, four skipped and eight forwards. To exercise guide reuse, switch to `--res 1024 --tex-res 512`. Use a second view to test view alternation.
