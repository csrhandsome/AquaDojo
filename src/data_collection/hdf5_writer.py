"""AquaDojo HDF5 Episode Writer & Reader matching the v1 VOA Dataset Schema."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from src.eval_client.adapters.base import UnderwaterObservation


class AquaDojoHDF5Writer:
    """Writes episodes in the AquaDojo HDF5 format:

    episode_XXXXXX.hdf5
    ├── observations/
    │   ├── images/
    │   │   └── front_rgb     [T, H, W, 3]
    │   └── state             [T, 13]
    ├── action                [T, 3]
    ├── applied_wrench        [T, 6]
    ├── timestamp             [T]
    ├── reward                [T]
    ├── done                  [T]
    └── metadata/
        └── (task_id, scene_id, seed, language_instruction, start_pose, goal_pose,
             environment_config, success)
    """

    def __init__(self, compression: str = "gzip", compression_opts: int = 4) -> None:
        self.compression = compression
        self.compression_opts = compression_opts
        self._frames: list[np.ndarray] = []
        self._states: list[np.ndarray] = []
        self._actions: list[np.ndarray] = []
        self._wrenches: list[np.ndarray] = []
        self._timestamps: list[float] = []
        self._rewards: list[float] = []
        self._dones: list[bool] = []
        self._meta: dict[str, Any] = {}

    def start_episode(self, metadata: dict[str, Any]) -> None:
        self._frames.clear()
        self._states.clear()
        self._actions.clear()
        self._wrenches.clear()
        self._timestamps.clear()
        self._rewards.clear()
        self._dones.clear()
        self._meta = dict(metadata)

    def update_metadata(self, metadata: dict[str, Any]) -> None:
        """Add episode-level measurements collected while stepping."""
        self._meta.update(metadata)

    def record_step(
        self,
        obs: UnderwaterObservation,
        action: np.ndarray,
        applied_wrench: np.ndarray,
        timestamp: float,
        reward: float,
        done: bool,
    ) -> None:
        cam = obs.vision.get("front_rgb") or obs.vision.get("cam_front")
        if cam is None or "color" not in cam:
            raise ValueError("Every recorded step must include a front RGB frame")
        self._frames.append(np.asarray(cam["color"], dtype=np.uint8))
        self._states.append(np.asarray(obs.state, dtype=np.float32))
        self._actions.append(np.asarray(action, dtype=np.float32).reshape(3))
        self._wrenches.append(np.asarray(applied_wrench, dtype=np.float32).reshape(6))
        self._timestamps.append(float(timestamp))
        self._rewards.append(float(reward))
        self._dones.append(bool(done))

    def save(self, output_path: str | Path, success: bool) -> Path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)

        with h5py.File(out, "x") as f:
            obs_grp = f.create_group("observations")
            img_grp = obs_grp.create_group("images")
            if self._frames:
                img_grp.create_dataset(
                    "front_rgb",
                    data=np.stack(self._frames, axis=0),
                    compression=self.compression,
                    compression_opts=self.compression_opts,
                )
            obs_grp.create_dataset(
                "state",
                data=np.stack(self._states, axis=0) if self._states else np.zeros((0, 13), dtype=np.float32),
                compression=self.compression,
                compression_opts=self.compression_opts,
            )
            f.create_dataset(
                "action",
                data=np.stack(self._actions, axis=0) if self._actions else np.zeros((0, 3), dtype=np.float32),
                compression=self.compression,
                compression_opts=self.compression_opts,
            )
            f.create_dataset(
                "applied_wrench",
                data=np.stack(self._wrenches, axis=0) if self._wrenches else np.zeros((0, 6), dtype=np.float32),
                compression=self.compression,
                compression_opts=self.compression_opts,
            )
            f.create_dataset("timestamp", data=np.asarray(self._timestamps, dtype=np.float64))
            f.create_dataset("reward", data=np.asarray(self._rewards, dtype=np.float32))
            f.create_dataset("done", data=np.asarray(self._dones, dtype=bool))

            meta_grp = f.create_group("metadata")
            meta_payload = {**self._meta, "success": bool(success)}
            for key, val in meta_payload.items():
                if val is None:
                    continue
                if isinstance(val, dict):
                    meta_grp.attrs[key] = json.dumps(val)
                elif isinstance(val, (list, tuple, np.ndarray)):
                    meta_grp.attrs[key] = np.asarray(val)
                else:
                    meta_grp.attrs[key] = val

        return out


def load_aquadojo_episode(h5_path: str | Path) -> dict[str, Any]:
    """Load an AquaDojo HDF5 episode for validation or dataloader inspection."""
    with h5py.File(h5_path, "r") as f:
        return {
            "front_rgb": f["observations"]["images"]["front_rgb"][...],
            "state": f["observations"]["state"][...],
            "action": f["action"][...],
            "applied_wrench": f["applied_wrench"][...],
            "timestamp": f["timestamp"][...],
            "reward": f["reward"][...],
            "done": f["done"][...],
            "metadata": dict(f["metadata"].attrs),
        }
