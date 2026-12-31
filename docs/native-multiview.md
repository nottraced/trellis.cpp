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

## Example Commands

Standalone native HY2MV coarse GLB:
```bash
./build/trellis-cli --model hy2mv --hy2mv-models /mnt/e/LLM/trellis-cpp/models_hy2mv \
  --view front.png:front --view right.png:right --view back.png:back --view left.png:left \
  --hy2mv-steps 10 --hy2mv-cfg 5.0 --hy2mv-res 384 --seed 42 \
  -o out_coarse.glb
```

Native HY2MV Stage 1 → Direct3D-V3 Stage 2 → TRELLIS.2 Stage 3 (no intermediate coarse GLB required):
```bash
./build/trellis-cli --model direct3d --hy2mv-models /mnt/e/LLM/trellis-cpp/models_hy2mv \
  --models /path/to/direct3d_models --texture-models /path/to/trellis_models \
  --view front.png:front --view right.png:right --view back.png:back --view left.png:left \
  --hy2mv-steps 10 --hy2mv-cfg 5.0 --hy2mv-res 384 --seed 42 \
  -o out_final.glb
```

## Build & Lightweight CPU Tests

```bash
cmake --build build -j 3 --target \
  trellis-test-hy2mv-dit trellis-test-hy2mv-encoder \
  trellis-test-hy2mv-vae trellis-test-hy2mv-pipeline \
  trellis-cli trellis-server

./build/trellis-test-hy2mv-dit /mnt/e/LLM/trellis-cpp/models_hy2mv/hy2mv_dit_turbo.gguf -1 4 6 16 32 --check-fa
./build/trellis-test-hy2mv-encoder /mnt/e/LLM/trellis-cpp/models_hy2mv/hy2mv_dinov2_giant_mv.gguf /mnt/e/LLM/trellis-cpp/out/diag/hy2mv_sheet_test -1 4 40 --check-fa
./build/trellis-test-hy2mv-vae /mnt/e/LLM/trellis-cpp/models_hy2mv/hy2mv_shape_vae.gguf -1 16 16 8
./build/trellis-test-hy2mv-pipeline /mnt/e/LLM/trellis-cpp/models_hy2mv /mnt/e/LLM/trellis-cpp/out/diag/hy2mv_sheet_test -1
```

## Limitations

- Full-resolution CPU runs (`3072` latents, `518×518` × 4 views, `384³` octree) are intended for GPU; CPU tests use reduced token counts/resolutions to stay within 5.8 GB RAM.
- Image preprocessing reimplements `INTER_AREA`, `INTER_CUBIC` (`A=-0.75`), and bilinear antialias resizing without OpenCV/libtorch (possible ±1/255 rounding differences).
- Only orthogonal horizontal views (`el=0`, azimuths `0/90/180/270`) are supported by `DinoImageEncoderMV`.
- License notice: `tencent/Hunyuan3D-2mv` weights are under the Tencent Hunyuan 3D 2.0 Community License Agreement (see `models_hy2mv/licenses/`).
