# Native HY2MV Turbo Multi-View Stage 1

Native C++ / GGML implementation of **Hunyuan3D-2mv Turbo** (`tencent/Hunyuan3D-2mv`) Stage 1 shape generation in `trellis.cpp`, with zero Python runtime dependencies.

## Architecture

Three GGUF models are loaded and freed sequentially (one model resident at a time):

1. **`hy2mv_dinov2_giant_mv.gguf`** (`include/hy2mv_encoder.h`, `src/hy2mv_encoder.cpp`)
   - `MVImageProcessorV2` preprocessing (`border_ratio=0.15`, white background composite, `INTER_AREA` crop resize, bicubic `512×512`, bilinear `518×518`, ImageNet normalize).
   - `DinoImageEncoderMV` (DINOv2-giant, `1536`, 24 heads, 40 layers, `patch_size=14`, SwiGLU, learned `position_embeddings` for `1370` tokens, no RoPE).
   - Maps TRELLIS view azimuths (`0=front`, `90=right`, `180=back`, `270=left`, `el=0`) to HY2MV order (`0=front`, `1=left`, `2=back`, `3=right`), sorts views, and adds 1D sinusoidal view embeddings (`[sin, cos]`).
2. **`hy2mv_dit_turbo.gguf`** (`include/hy2mv_dit.h`, `src/hy2mv_dit.cpp`)
   - Guidance-distilled `Hunyuan3DDiT` (16 double-stream + 32 single-stream blocks, QK RMSNorm, AdaLN-Zero modulation, `ggml_gelu` tanh, no RoPE).
   - `ConsistencyFlowMatchEulerDiscreteScheduler` (`num_train_timesteps=1000`, `pcm_timesteps=100`, reversed flow `0 -> 1`).
   - Outputs `3072 × 64` raw latents **before** dividing by `vae.scale_factor`.
   - Note: sinusoidal `timestep_embedding` passes `self.time_factor` (`1000`) into `max_period` with `time_scale=1000`, matching upstream `hunyuan3ddit.py` (`[cos, sin]` order).
3. **`hy2mv_shape_vae.gguf`** (`include/hy2mv_vae.h`, `src/hy2mv_vae.cpp`)
   - Divides raw latents by `scale_factor` (`0.9990943042622529`) **once**.
   - Interleaved per-head `c_qkv` (`[N, H, 3, HD]`) and `c_kv` (`[N, H, 2, HD]`) splits with affine LayerNorm QK norm and exact erf GELU.
   - `FourierEmbedder` (`num_freqs=8`, `include_pi=false`, output dim `51`).
   - Persistent backend-resident K/V cache across query chunks, hierarchical near-surface sampling + classic Marching Cubes (`MC_CASES_CLASSIC`) with outward-oriented winding.

## Coordinate Conventions

- `HY2MV ShapeVAE` outputs meshes in **Y-up** space (`[-bounds, bounds]^3`, matching glTF and Direct3D-V3 Stage 2 `cur_mesh`).
- **Direct handoff** (`--direct3d --hy2mv-models DIR`) passes the Y-up mesh straight to Direct3D-V3 Stage 2 → Stage 3 in memory without an intermediate GLB file.
- **Standalone GLB export** (`--model hy2mv`) applies the inverse rotation `(x, y, z) -> (x, -z, y)` before calling `trellis::write_glb`, so the saved GLB has the exact same Y-up vertex coordinates as the in-memory direct path.

## CLI Options

- `--model hy2mv`: Run standalone native HY2MV Turbo Stage 1 and write a coarse Y-up GLB.
- `--hy2mv-models DIR`: Directory containing `hy2mv_dinov2_giant_mv.gguf`, `hy2mv_dit_turbo.gguf`, and `hy2mv_shape_vae.gguf`. When combined with `--model direct3d` / `--direct3d`, feeds the coarse mesh directly into Direct3D Stage 2 → Stage 3.
- `--hy2mv-steps N`: Turbo sampling steps (default: `10`, must be `>= 1`).
- `--hy2mv-cfg F`: Guidance scale embedded by `guidance_in` (default: `5.0`, must be finite and `>= 0`).
- `--hy2mv-res N`: ShapeVAE octree resolution (default: `384`, valid range `16..512`).
- `--hy2mv-seed N`: Optional independent seed for HY2MV Turbo (`-1` inherits `--seed`).

Validation rejects combining `--hy2mv-models` with `--coarse-mesh`, `--coarse-candidate`, `--texture-mesh`, `--refine-mesh`, or `--bg-only`. Views must have `el=0`, unique orthogonal azimuths (`0`, `90`, `180`, `270`), and count `1..4`.

## Automatic sheet pipeline

`--mv-sheet` selects the native CLI pipeline with `--model direct3d` and
`--hy2mv-models`. Use a separate PBR bundle with `--texture-models` if needed.
Here is the complete recipe for a four-view SMD bundle and a GPU build.

```bash
TRELLIS_NO_KV_CACHE=1 trellis-cli --model direct3d --mv-sheet sheet.jpg \
  --sheet-order front,right,back,left --bg-removal threshold \
  --hy2mv-models models_hy2mv --hy2mv-seeds 42,43,44,45 \
  --hy2mv-res 192 --hy2mv-steps 10 --hy2mv-cfg 5 \
  --models models_direct3d --res 512 --d3d-steps 10 --d3d-cfg 4 \
  --d3d-mv-steps all --d3d-mv-zbuf soft --d3d-mv-power 8 \
  --texture-models models_smd_trellis2 --tex-res 1024 --remesh-res 1024 \
  --tex-steps 4 --mv-texture flow --atlas 4096 --faces 900000 \
  --normal-map on --webp on --seed 42 --tex-seed 42 --gpu 0 --require-gpu --fa-f32 \
  --mv-report run.json -o result.glb
```

| Quadrant in default order | View | Camera azimuth |
| --- | --- | --- |
| 1 top left | front | 0° |
| 2 top right | right | 90° (+X) |
| 3 bottom left | back | 180° |
| 4 bottom right | left | 270° (−X) |

List the actual quadrant labels from left to right, then top to bottom. For example,
`--sheet-order back,front,left,right` places the front camera in quadrant 2.
Use each name once. Camera names describe the viewer's location. With the camera
on +X (right), a subject facing +Z points toward the left edge of the side image.

Use even dimensions between 128 and 8192 pixels per axis, up to 16 MiPixels total.
Show the same full subject at the same scale, upright at elevation zero. Avoid
perspective changes, shadows, dividers, text and borders. Use alpha (threshold 128)
or opaque white (border-connected pixels with all channels ≥242).
The CLI removes small isolated speckles and rejects missing, tiny or edge-touching
subjects and relative height spreads above 40%. It centers the boxes horizontally
on a shared square, aligns the baselines and preserves relative scale. Each model
then applies its own crop. Warnings cover small margins, off-center or fragmented
masks, small area, height spread above 8%, baseline spread above 6% of cell height,
opposite-view aspect ratios differing by over 20% and mirrored mask IoU below 0.70.
These checks cannot establish identity, camera labels or semantic consistency.
For complex backgrounds, prepare cutouts separately and use manual `--view` inputs.

Sheet defaults are HY2MV r192, 10 steps, CFG 5, seeds `42,43,44,45`, Direct3D
512 with all 10 steps multi-view, CFG 4, soft visibility and power 8, then
1024 texture flow (4 steps, 16 forwards) and a 1024 remesh. Override the
individual settings as in the example. Use 1–32 distinct unsigned 32-bit
Stage 1 seeds, typically 4–8. The list is independent of `--seed` (Stage 2,
zero requests a random seed) and `--tex-seed` (defaults to the effective Stage 2
seed, explicit zero is valid). Set both for repeat runs on the same backend.
Different platforms may produce different results.

The four HY2MV embeddings are computed once. The sampler and VAE load and
unload sequentially for each seed. Geometry Ranking evaluates a normalized
copy against all four masks using the same scorer as `--coarse-candidate`.
The highest score wins, with ties going to the first seed in list order.
Only that original Y-up mesh proceeds to Direct3D. Its refined geometry goes
straight into mesh texture flow in memory, followed by one remesh, QEM, UV
unwrap and PBR bake. No intermediate images, GLB round trips or external
runtime scripts are needed. Do not mix sheet input with positional images,
`--view`, `--hy2mv-seed`, other mesh sources, BiRefNet or geometry-only modes.

Progress goes to stdout and diagnostics to stderr. Optional `--mv-report PATH`
writes UTF-8 JSON after preparation, ranking updates and subsequent stages.
Use separate writable paths for report and output. Read the final report after
process exit. `status` is `prepared`, `ranking`, `geometry`, `texture`, `complete`
or `error`. The report includes `sheet_order`, canonical `views` with 1-based
quadrants and half-open cell-local pixel boxes, spreads as fractions, mirrored
IoUs, `warnings`, effective `hy2mv_seeds`, `seed`, `tex_seed`, `candidates` with
component metrics and `view_iou` in 0/90/180/270 order, `selected_seed` (best
so far or null), `output` and `error`. Only a successful exit with `complete`
indicates a finished model. Exit 2 indicates sheet validation failure. Exit 1
covers option, model, inference and I/O errors. Early option or path errors
may prevent report creation.

Run the model-free tests with `cmake --build build --target trellis-test-mv-sheet`
and `./build/trellis-test-mv-sheet`.

## Example Commands

Standalone native HY2MV coarse GLB:
```bash
./build/trellis-cli --model hy2mv --hy2mv-models models_hy2mv \
  --view front.png:front --view right.png:right --view back.png:back --view left.png:left \
  --hy2mv-steps 10 --hy2mv-cfg 5.0 --hy2mv-res 384 --seed 42 \
  -o out_coarse.glb
```

Native HY2MV Stage 1 → Direct3D-V3 Stage 2 → TRELLIS.2 Stage 3 (no intermediate coarse GLB required):
```bash
./build/trellis-cli --model direct3d --hy2mv-models models_hy2mv \
  --models models_direct3d --texture-models models_smd_trellis2 \
  --view front.png:front --view right.png:right --view back.png:back --view left.png:left \
  --hy2mv-steps 10 --hy2mv-cfg 5.0 --hy2mv-res 384 --seed 42 \
  --res 512 --d3d-mv-steps all --d3d-mv-zbuf soft --mv-texture flow \
  --tex-res 1024 --remesh-res 1024 --tex-steps 4 --tex-seed 42 -o out_final.glb
```

## Build & Lightweight CPU Tests

```bash
cmake --build build -j 3 --target \
  trellis-test-hy2mv-dit trellis-test-hy2mv-encoder \
  trellis-test-hy2mv-vae trellis-test-hy2mv-pipeline \
  trellis-cli trellis-server

./build/trellis-test-hy2mv-dit models_hy2mv/hy2mv_dit_turbo.gguf -1 4 6 16 32 --check-fa
./build/trellis-test-hy2mv-encoder models_hy2mv/hy2mv_dinov2_giant_mv.gguf views -1 4 40 --check-fa
./build/trellis-test-hy2mv-vae models_hy2mv/hy2mv_shape_vae.gguf -1 16 16 8
./build/trellis-test-hy2mv-pipeline models_hy2mv views -1
```

## Limitations

- Full-resolution CPU runs (`3072` latents, `518×518` × 4 views, `384³` octree) are intended for GPU; CPU tests use reduced token counts/resolutions to stay within 5.8 GB RAM.
- Image preprocessing reimplements `INTER_AREA`, `INTER_CUBIC` (`A=-0.75`), and bilinear antialias resizing without OpenCV/libtorch (possible ±1/255 rounding differences).
- Only orthogonal horizontal views (`el=0`, azimuths `0/90/180/270`) are supported by `DinoImageEncoderMV`.
- License notice: `tencent/Hunyuan3D-2mv` weights are under the Tencent Hunyuan 3D 2.0 Community License Agreement (see `models_hy2mv/licenses/`).

## Stage 3 mesh texture flow

Textured Direct3D and standalone `--texture-mesh` use all RGB inputs automatically.
One input runs single-view sampling. With 2–4 views, specify front first and each
remaining cardinal azimuth at most once, at elevation zero. `--mv-texture flow`
asserts that multiple views are present. `--no-texture` still skips PBR in Direct3D.
The regular TRELLIS generation pipeline has its own `--mv-stages` controls.
The mesh path requires the texture stage and canonical axes.

Each RGB cutout uses TRELLIS normalization and a separate DINOv3 encoding. The mesh
voxelizer records the nearest triangle on each orthographic ray in the X and Y sweeps.
Each hit contributes to the four adjacent fine voxels and their parent shape tokens
at resolution R/16. Projected area times the absolute normal cosine cubed approximates
surface area times cosine to the fourth power. This tolerates reversed winding.
Per-token weights sum to one. Below four equivalent frontal rays the remaining weight
goes to the front prediction, including fully hidden regions. `[tex-mv]` reports
hidden tokens and mean weights. No registration to individual RGB pixels is required.

All views use the same normalized shape SLAT and the same noisy texture latent at
each step. One sparse runner evaluates them sequentially and recomputes cross-attention
K/V to limit GPU memory. The sampler blends 32-channel velocities per token before
each Euler update. SMD with `--tex-steps 4` uses times 1, 0.9, 0.75, 0.5 ending at
zero, guidance 1 and 16 forwards for four views. A single decoder generates the PBR
volume. UV export receives no source images. `--project-pbr` controls surface sampling
of the generated volume independently.

The checkpoint receives no camera pose. Visibility routes predictions outside the
model. Global self-attention can propagate changes between regions in later steps,
and thin surfaces can share a token. Conflicting designs or non-cardinal perspective
can still produce incorrect materials or seams.

### Fixed-mesh comparison

Use the same binary, mesh, seed, model bundle, matte settings and output options.
Input GLB textures are ignored. Coincident UV seam vertices are welded before
component filtering. A final GLB has already been remeshed and simplified, so this
pair measures retexturing on the supplied mesh. Keep the original geometry stages
out of the comparison. In Bash, with the four PNGs and a locally recolored copy
`back-edited.png` in the current directory, run

```bash
common=(--texture-mesh mesh.glb --models models_smd_trellis2 --bg-removal threshold
        --tex-res 1024 --remesh-res 1024 --tex-steps 4 --atlas 4096 --faces 900000
        --normal-map on --seed 42 --tex-seed 42 --view front.png:0)
trellis-cli "${common[@]}" -o single.glb
for rear in back back-edited; do
  trellis-cli "${common[@]}" --mv-texture flow --view right.png:90 \
    --view "${rear}.png:180" --view left.png:270 -o "flow-${rear}.glb"
done
```

Check identical token counts and camera weights for the two flow runs. Compare
unlit color, metallic and roughness on the rear edit and the unchanged face with
fixed cameras. Inspect thin straps, edges, eyes and transitions between views.
To compare decoded voxels before remeshing, set `TRELLIS_DUMP_POST` to a distinct
file per run. Replay only processes an already generated material volume.

### CPU regression tests

```bash
cmake -S . -B build-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-cpu -j3 --target trellis-cli trellis-server post-replay \
  trellis-test-texture-flow trellis-test-d3dv3-mv trellis-test-multiview trellis-test-mv-projection
./build-cpu/trellis-test-texture-flow
./build-cpu/trellis-test-d3dv3-mv
./build-cpu/trellis-test-multiview
./build-cpu/trellis-test-mv-projection
# Optional geometry check at 1024 and small real-weight CPU smoke
./build-cpu/trellis-test-texture-flow mesh.glb
./build-cpu/trellis-test-texture-flow models_smd_trellis2 path/to/four-png-directory
```

The smoke uses 32×32 DINO inputs, four synthetic shape tokens and real texture
flow weights. It substitutes front for the rear condition and checks the latent
response. It does not evaluate decoded PBR quality or GPU memory.

### Manual selection between Stage 1 and refinement

Use the same sheet and order for both calls. Stage 1 encodes once, exports
each coarse GLB, and records the recommendation in the ranking report. A
multi-seed output needs a literal `{seed}` placeholder. Use fresh filenames.
The second call loads the chosen GLB and bypasses HY2MV entirely.

```sh
trellis-cli --model hy2mv --models models_hy2mv --mv-sheet sheet.png \
  --hy2mv-seeds 42,43,44 --mv-report ranking.json -o 'candidate_{seed}.glb'
trellis-cli --model direct3d --models models_direct3d --mv-sheet sheet.png \
  --coarse-mesh candidate_43.glb --texture-models models_smd_trellis2 \
  --mv-report finish.json -o result.glb
```

For a single front image use `--model hy2mv --hy2mv-seed 42 --mv-report score.json`
with the usual positional input and output. The report contains the seed and
`front_iou` (null if no silhouette can be isolated on white or transparency).
Compare scores only for the same reference. A single view cannot assess the back.

### Independent geometry and texture stages

With a selected HY2MV GLB, pass the original sheet to each stage. The CLI
runs the same mask cleanup, centering and baseline alignment as the automatic
pipeline. Geometry-only mode does not load texture models. Texture-only mode
does not generate candidates or run Direct3D.

```bash
trellis-cli --model direct3d --models models_direct3d --mv-sheet sheet.png \
  --coarse-mesh mesh_43.glb --no-texture --res 512 --d3d-steps 10 --d3d-cfg 4 \
  --d3d-max-tokens 20000 --d3d-mv-steps all --d3d-mv-zbuf soft --d3d-mv-power 8 \
  --bg-removal threshold --seed 42 --gpu 0 --require-gpu --fa-f32 -o clay.glb
trellis-cli --model trellis --models models_smd_trellis2 --mv-sheet sheet.png \
  --texture-mesh clay.glb --res 1024 --tex-res 1024 --remesh-res 1024 \
  --tex-steps 4 --mv-texture flow --atlas 4096 --faces 900000 --normal-map on \
  --webp on --bg-removal threshold --seed 42 --tex-seed 42 --gpu 0 --require-gpu --fa-f32 -o final.glb
```

A clay or normal sheet can guide the geometry stage. Always supply the RGB
sheet for texturing. Standalone texturing reads, normalizes and welds the
intermediate GLB, so bitwise equivalence to in-memory handoff is not guaranteed.
