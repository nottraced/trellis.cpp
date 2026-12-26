# Comparing TRELLIS.2 Turbo at 1024

Use a models directory with the two distilled shape flows, original texture
flows and decoders, and DINOv3. The commands below assume an RGBA PNG, 4-step
Turbo shape and a GPU build. Use a fresh output stem for every variant.

```bat
set TRELLIS_TEX_SKIP=
set "BASE=--models models --require-gpu --res 1024 --tex-res 1024 --atlas 4096 --faces 900000 --ss-steps 12 --shape-steps 4 --gsh 1 --tex-steps 12 --fa-f32"
trellis-cli input.png a.glb %BASE% --seed 2411423787 --band 1 --reference-crop --dense-uv --save-shape a.shape
trellis-cli input.png b.glb %BASE% --band 1 --reference-crop --dense-uv --load-shape a.shape --tex-seed 42
```

* Use `--no-reference-crop` to retain the original margin and stb resizer.
  By default, transparent images use a 1024 px long-side cap, alpha > 0.8
  crop, black composition and Lanczos-3, following the [Microsoft pipeline](https://github.com/microsoft/TRELLIS.2/blob/main/trellis2/pipelines/trellis2_image_to_3d.py).
  Opaque images keep the existing background model and matte cache.
* `--band 1` (the 1024 default) uses a one-cell offset with no project-back. Compare against
  `--band 2`. Thin parts can become noisy. The band
  affects geometry, not material opacity.
* `--dense-uv` (on by default) increases the internal xatlas estimate from 1024 to 2048
  for 4K and larger textures. The final texture size stays unchanged.
  Check the unique texel coverage before inpainting, uncharted faces,
  fine seams and the time printed by the bake. `miss=0` alone says
  nothing about coverage.
* Packing uses `--uv-pad 0` and BFS inpainting by default. Set
  `TRELLIS_INPAINT_MODE=telea` to use Telea. Surface projection and late
  PBR clipping can be disabled with `--no-project-pbr` and `--no-late-pbr-clamp`.
* ConvNeXt streaming starts at 0.3 GiB (`TRELLIS_CONVNEXT_STREAM_GB`).
  Set `TRELLIS_MASK_CACHE=1` to reuse FA masks at a higher VRAM cost.
* `--normal-map on` adds a dense-shell BVH query and a tangent-space PNG.
  Inspect grazing light and thin feathers. The feature costs time and memory
  and can emphasize noise. It is off by default.
* `--tex-seed` accepts 0 through 4294967295. Without an override the RNG
  continues after shape sampling. An independent seed is recorded in GLB
  asset extras. Multipart server fields are `tex_seed`, `reference_crop`,
  `dense_uv`, `band` and `normal_map`. Boolean fields accept on/off.
* Shape files are local CLI checkpoints for the 1024 cascade with explicit
  1024 textures. They contain shape coordinates, normalized latent, seeds
  and the initial texture noise. Reuse the same image, crop setting, weights
  and build for a controlled comparison. Loading skips sparse structure
  and shape flows. It still runs DINO, shape decode, texture and export.
  Omitting the texture seed restores the saved noise. Use the same shape
  seed or omit it on load. The checkpoint does not store the image.

For export-only experiments, set `TRELLIS_DUMP_POST=a.post` on the first
run, then clear it. This saves the raw postprocess input and disables CPU/GPU
overlap for that run. The separate `--dump-post` switch exports an already
remeshed mesh and exits, so it is unsuitable for a band comparison.

```bat
post-replay a.post c.glb --band 2 --faces 900000 --atlas 4096 --dense-uv --normal-map on --no-audit
```

The optional `--no-audit` skips the CPU edge histograms on large meshes.
Compare materials under the same environment, exposure and camera. Check
base color independently from the lighting. Avoid global material changes
in the exported asset when only a small region needs different lighting.
