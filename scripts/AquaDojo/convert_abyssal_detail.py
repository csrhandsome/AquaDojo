"""Convert the original WebGPU detail bake to Isaac-compatible PBR maps."""
from pathlib import Path

import numpy as np
from PIL import Image

root = Path(__file__).resolve().parents[2] / 'assets/scenes/abyssal_garden/textures'
source = np.asarray(Image.open(root / 'source_rock_detail.png'), dtype=np.float32) / 255
height, mottling = source[..., 2], source[..., 3]
t = np.clip(mottling * 1.5 - .25, 0, 1)[..., None]
linear = ((1-t) * np.array([.11, .12, .13]) + t * np.array([.33, .30, .25]))
linear *= (.22 + 1.3 * height[..., None])
srgb = np.where(linear <= .0031308, 12.92 * linear, 1.055 * np.maximum(linear, 0)**(1/2.4)-.055)
Image.fromarray(np.uint8(np.clip(srgb*255, 0, 255))).save(root / 'rock_albedo.png')
normal = np.dstack((source[..., 0], source[..., 1], np.ones_like(height)))
Image.fromarray(np.uint8(np.clip(normal*255, 0, 255))).save(root / 'rock_normal.png')
