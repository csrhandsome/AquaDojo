"""XPolicyLab adapter compatible with RoboDojo's WebSocket & local policy contract."""

from __future__ import annotations

import json
import sys
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

from src.eval_client.adapters.base import BaseAdapter, UnderwaterObservation


def load_robot_thruster_dim(
    robot_info_path: str | Path = "configs/robot/_robot_info.json",
    robot_name: str = "rov_3dof",
) -> int:
    """Resolve thruster action dimension from `_robot_info.json` (RoboDojo/XPolicyLab convention)."""
    path = Path(robot_info_path)
    if not path.exists():
        return 6
    data = json.loads(path.read_text(encoding="utf-8"))
    info = data.get(robot_name, {})
    return int(info.get("thruster_dim", sum(info.get("arm_dim", [6]))))


class XPolicyAdapter(BaseAdapter):
    """Adapter bridging UnderwaterNavEnv to XPolicyLab (`WsModelClient` or local policy).

    Supports:
    - `protocol="ws"`: connects to a running `XPolicyLab` WebSocket policy server.
    - `protocol="local"`: imports `XPolicyLab.policy.<policy_name>.model` in-process.
    """

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        super().__init__(config)
        self.host: str = str(self.config.get("host", "localhost"))
        self.port: int = int(self.config.get("port", 9999))
        self.protocol: str = str(self.config.get("protocol", "ws"))
        self.policy_name: str = str(self.config.get("policy_name", "demo_policy"))
        self.env_cfg_type: str = str(self.config.get("env_cfg_type", "rov_3dof"))
        self.timeout_s: float = float(self.config.get("timeout_s", 30.0))
        self.action_dim = load_robot_thruster_dim(
            self.config.get("robot_info_path", "configs/robot/_robot_info.json"),
            robot_name=self.env_cfg_type,
        )
        self._client: Any = None
        self._local_model: Any = None
        self._pending_actions: deque[np.ndarray] = deque()

    def connect(self) -> None:
        """Connect to XPolicyLab WebSocket server or load local XPolicyLab policy module."""
        root = Path(__file__).resolve().parents[3]
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        xpolicy_root = root / "third_party" / "RoboDojo" / "XPolicyLab"
        for directory in (xpolicy_root.parent, xpolicy_root):
            if str(directory) not in sys.path:
                sys.path.insert(0, str(directory))

        if self.protocol == "ws":
            from XPolicyLab.client_server.ws.model_client import WsModelClient

            self._client = WsModelClient(
                url=str(self.config.get("url", f"ws://{self.host}:{self.port}")),
                evaluation_id=str(self.config.get("evaluation_id", "aquadojo-v1")),
                trial_id=str(self.config.get("trial_id", "aquadojo")),
                connect_timeout_s=self.timeout_s,
                request_timeout_s=self.timeout_s,
                max_connect_seconds=self.timeout_s,
            )
        elif self.protocol == "local":
            import importlib

            mod = importlib.import_module(f"XPolicyLab.policy.{self.policy_name}.model")
            model_cls = getattr(mod, "Model", None) or getattr(mod, "PolicyModel", None)
            if model_cls is None:
                raise ImportError(f"Could not find Model class in XPolicyLab.policy.{self.policy_name}.model")
            self._local_model = model_cls(self.config.get("model_config", {}))
        else:
            raise ValueError(f"Unsupported XPolicyAdapter protocol: {self.protocol!r}")

    @staticmethod
    def to_xpolicy_obs(obs: UnderwaterObservation) -> dict[str, Any]:
        """Convert UnderwaterObservation into XPolicyLab's RGB-first observation dict."""
        vision_payload: dict[str, dict[str, Any]] = {}
        for cam_name, cam_data in obs.vision.items():
            vision_payload[cam_name] = {}
            if "color" in cam_data:
                vision_payload[cam_name]["color"] = np.asarray(cam_data["color"], dtype=np.uint8)
            if "depth" in cam_data:
                vision_payload[cam_name]["depth"] = np.asarray(cam_data["depth"], dtype=np.float32)

        return {
            "vision": vision_payload,
            "state": np.asarray(obs.state, dtype=np.float32),
            "instruction": obs.instruction,
            "extra_info": dict(obs.extra_info),
        }

    def from_xpolicy_action(self, raw_action: Any) -> np.ndarray:
        """Normalize and clip XPolicyLab output to (action_dim,) float32 in [-1, 1]."""
        if isinstance(raw_action, dict):
            raw_action = raw_action.get("arm_joint_state", raw_action.get("action"))
            if raw_action is None:
                raise ValueError("Expected action or arm_joint_state in policy action")
        arr = np.asarray(raw_action, dtype=np.float32)
        if arr.shape != (self.action_dim,) or not np.isfinite(arr).all():
            raise ValueError(f"Expected finite action of shape ({self.action_dim},), got {arr.shape}")
        return np.clip(arr, -1.0, 1.0)

    def reset(self, episode_meta: dict[str, Any] | None = None) -> None:
        self._pending_actions.clear()
        if self._client is not None:
            self._client.call(func_name="reset")
        elif self._local_model is not None and hasattr(self._local_model, "reset"):
            self._local_model.reset()

    def predict(self, obs: UnderwaterObservation) -> np.ndarray:
        if self._client is None and self._local_model is None:
            raise RuntimeError("XPolicyAdapter.connect() must be called before predict().")

        payload = self.to_xpolicy_obs(obs)
        if self._client is not None:
            self._client.call(func_name="update_obs", obs=payload)
        else:
            self._local_model.update_obs(payload)
        if not self._pending_actions:
            raw = (
                self._client.call(func_name="get_action")
                if self._client is not None
                else self._local_model.get_action()
            )
            if isinstance(raw, dict) or (isinstance(raw, np.ndarray) and raw.ndim == 1):
                raw = [raw]
            elif isinstance(raw, (list, tuple)) and raw and np.isscalar(raw[0]):
                raw = [raw]
            if not isinstance(raw, (list, tuple, np.ndarray)) or len(raw) == 0:
                raise ValueError("Policy returned an empty or invalid action chunk")
            self._pending_actions.extend(self.from_xpolicy_action(step) for step in raw)
        return self._pending_actions.popleft()

    def close(self) -> None:
        if self._client is not None and hasattr(self._client, "close"):
            self._client.close()
        self._client = None
        self._local_model = None

    def get_metadata(self) -> dict[str, Any]:
        meta = super().get_metadata()
        meta.update(
            {
                "protocol": self.protocol,
                "policy_name": self.policy_name,
                "env_cfg_type": self.env_cfg_type,
            }
        )
        return meta
