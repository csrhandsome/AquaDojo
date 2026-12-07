"""Validate HDF5 trajectory alignment and, optionally, its corresponding MP4."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import imageio.v2 as imageio
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("--video", type=Path)
    args = parser.parse_args()
    with h5py.File(args.episode, "r") as f:
        image = f["observations/images/front_rgb"]
        n = len(image)
        expected = {"observations/state": (n, 13), "action": (n, 3), "applied_wrench": (n, 6),
                    "timestamp": (n,), "reward": (n,), "done": (n,)}
        if n < 1 or image.ndim != 4 or image.shape[-1] != 3 or image.dtype != np.uint8:
            raise ValueError("Invalid RGB sequence")
        for key, shape in expected.items():
            if f[key].shape != shape:
                raise ValueError(f"{key}: expected {shape}, got {f[key].shape}")
        times = f["timestamp"][:]
        if not np.all(np.isfinite(times)) or not np.allclose(np.diff(times), 0.05, atol=1e-6):
            raise ValueError("Timestamps are not aligned at 20 Hz")
        for key in ("observations/state", "action", "applied_wrench", "reward"):
            if not np.all(np.isfinite(f[key][:])):
                raise ValueError(f"Non-finite values in {key}")
        if not f["done"][-1] or np.any(f["done"][:-1]):
            raise ValueError("Expected exactly one terminal flag at the last step")
        backend = str(f["metadata"].attrs.get("backend", "unknown"))
        report = {"frames": n, "fps": 20, "width": image.shape[2], "height": image.shape[1],
                  "backend": backend, "success": bool(f["metadata"].attrs.get("success", False))}
    if args.video:
        reader = imageio.get_reader(str(args.video))
        try:
            video_meta = reader.get_meta_data()
            count = reader.count_frames()
            if count != n or not np.isclose(video_meta["fps"], 20):
                raise ValueError(f"Video mismatch: {count} frames, {video_meta['fps']} fps")
            if tuple(video_meta["size"]) != (report["width"], report["height"]):
                raise ValueError("Video and RGB frame dimensions differ")
            report["video_frames"] = count
        finally:
            reader.close()
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
