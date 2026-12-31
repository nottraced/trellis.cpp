# Native multiview pipeline

Use a coarse Y-up mesh and four orthographic RGB images in the same frame.
Direct3D owns geometry, the front cutout and background removal. The optional
second directory supplies the shape encoder, texture DINO, flow and decoder.
Use an SMD-merged flow for the four-step recipe.

```sh
trellis-cli --model direct3d --coarse-mesh coarse.glb \
  --view front.png:0 --view right.png:90 --view back.png:180 --view left.png:270 \
  --models models_direct3d --texture-models models_smd_trellis2 \
  --res 512 --d3d-steps 10 --d3d-cfg 4 --d3d-mv-steps all --d3d-mv-zbuf soft \
  --remesh-res 1024 --tex-res 1024 --tex-steps 4 --normal-map on \
  --atlas 4096 --faces 900000 --seed 742604386 --tex-seed 742604386 \
  --fa-f32 --require-gpu -o model.glb
```

The geometry grid remains 512. The explicit remesh setting selects the postprocess
grid and its default face and atlas budgets. Set texture resolution explicitly for
a single-resolution bundle. With no overrides the legacy settings apply.
The z-buffer flag overrides TRELLIS_D3D_MV_ZBUF for this run only. Existing
resolution and tolerance environment variables still apply. Use --no-texture
without the two PBR overrides for a reusable clay mesh. Run --texture-mesh
separately when iterating on PBR. Do not combine --texture-mesh with --model direct3d.

## Projected texture

Append `--mv-texture project` to the combined command, or pass the same four
`--view` arguments with `--texture-mesh clay.glb` and the SMD bundle.
Use aligned white-background RGB or RGBA views on the same canvas. All views
must be RGB references even if the front geometry uses a separate --geom-image.
The neural flow still sees the front view. The optional projected bake uses a
common height and baseline, horizontal silhouette registration and per-pixel
depth tests on the final triangles. It combines source RGB in linear light.
`--mv-texture-power 8` adjusts the cosine weight. Occluded and grazing surfaces
retain the neural sample. Base color only by default. Check diagonal views for
misregistration and baked lighting. Only the standard UV path supports this.

Set TRELLIS_DUMP_POST to a local filename during the original textured run to
save the raw input to postprocessing. Iterate without neural inference using
`post-replay input.post out.glb --mv-texture project --view front.png:0 --view back.png:180`.
Supply the same remesh, atlas, normal map and face settings to compare results.

## Optional material heuristic

Add `--mv-materials chroma` with projected textures in the CLI or post-replay.
The correction fades from a neutral metallic prediction toward a rough dielectric
when a strongly colored non-front reference disagrees. RGB cannot uniquely identify
a material. This can suppress real colored metals or make glass too rough.
Leave it disabled for the control run and compare under changing illumination.
The normal map and opacity are untouched in both modes.

## Score existing Stage 1 candidates

Replace --coarse-mesh with repeated `--coarse-candidate candidate.glb` arguments.
Supply all four cardinal views. Use --rank-only for a CPU-only check without
weights. Omit it to refine the winner. Equal scores retain the first candidate.
The current heuristic combines mean and minimum silhouette IoU (40/60) and
subtracts 0.25 times the fraction of vertices outside the visual hull, the
excess vertex fraction in the bottom 2% over 12%, and 0.05 per additional
major component (at least 1% of faces, capped at 5000 faces). It does not
clip geometry. Vertex density affects both penalties. Inspect the winner
for thin parts and occluded errors before adopting the weights for a new subject.

## CPU multiview overhead benchmark

`trellis-test-d3dv3-mv --bench` runs bitwise equivalence checks and a reproducible
CPU-only benchmark (synthetic `N=20000`, `grid=64`, 10 steps, 4 views) comparing
the previous per-step Direct3D multiview prep against the cached implementation:
precomputed rotated patch coordinates and `8^3` voxel permutations with a reused
`rotated` buffer, bounded 4-frame window partition caching (zero cached copies on
single-view runs), and a 1D RoPE trig lookup table. It excludes neural forward
passes and device transfers.
