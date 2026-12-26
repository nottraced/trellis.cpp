"""Measure DINO input drift on an RGBA image. No model or GPU required."""
import argparse
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from PIL import Image, __version__


def reference_crop(image):
    # trellis2_image_to_3d.py, transparent branch. Keep PIL crop rounding.
    scale = min(1., 1024 / max(image.size))
    if scale < 1:
        image = image.resize(tuple(int(s * scale) for s in image.size), Image.Resampling.LANCZOS)
    y, x = np.where(np.asarray(image)[..., 3] > 0.8 * 255)
    if not len(x):
        raise ValueError("No foreground above the reference alpha threshold")
    cx, cy = (x.min() + x.max()) / 2, (y.min() + y.max()) / 2
    r = max(np.ptp(x), np.ptp(y)) // 2
    if not r:
        raise ValueError("Degenerate foreground")
    crop = np.asarray(image.crop((cx-r, cy-r, cx+r, cy+r)), dtype=np.float32) / 255
    return Image.fromarray((crop[..., :3] * crop[..., 3:] * 255).astype(np.uint8))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("image", type=Path)
    args = parser.parse_args()
    image = Image.open(args.image)
    if image.mode != "RGBA" or image.getextrema()[3][0] == 255:
        parser.error("Expected RGBA with transparency. Opaque inputs require background inference.")
    crop = reference_crop(image)
    print(f"Pillow {__version__}, NumPy {np.__version__}, reference side={crop.width}", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "fixture.png"
        image.save(path)
        subprocess.run([args.executable.resolve(), "--dump-chw", path, Path(tmp)/"x"], check=True)
        for size in (512, 1024):
            rgb = np.asarray(crop.resize((size, size), Image.Resampling.LANCZOS), np.float32) / 255
            ref = (rgb - np.float32([.485, .456, .406])) / np.float32([.229, .224, .225])
            for mode in ("legacy", "reference"):
                got = np.fromfile(Path(tmp)/f"x-{mode}-{size}.f32", np.float32)
                delta = got.reshape(3, size, size).astype(np.float64) - ref.transpose(2, 0, 1)
                if not np.isfinite(delta).all():
                    raise ValueError("Non-finite DINO input")
                print(f"{mode:9} {size:4} MAE={np.abs(delta).mean():.7g} "
                      f"RMSE={np.sqrt(np.mean(delta**2)):.7g} max={np.abs(delta).max():.7g}")


if __name__ == "__main__":
    main()
