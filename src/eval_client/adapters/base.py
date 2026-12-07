"""Base Adapter contract and standardized observation/action types."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class UnderwaterObservation:
    """Standardized observation passed from UnderwaterNavEnv to any Policy Adapter."""

    vision: dict[str, dict[str, np.ndarray]]
    state: np.ndarray
    instruction: str
    goal_pos: np.ndarray | None = None
    extra_info: dict[str, Any] = field(default_factory=dict)


class BaseAdapter(ABC):
    """Abstract base class for all policy/controller adapters.

    All adapters (X-Policy WebSocket, local X-Policy, heuristic/oracle, or future
    VLA/VOA models) must implement this interface so the evaluation & data-collection
    runner can swap policies uniformly.
    """

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = config or {}
        self.action_dim = int(self.config.get("action_dim", 6))

    @abstractmethod
    def connect(self) -> None:
        """Initialize model weights or establish remote connection."""

    @abstractmethod
    def reset(self, episode_meta: dict[str, Any] | None = None) -> None:
        """Reset internal policy/controller state at the start of an episode."""

    @abstractmethod
    def predict(self, obs: UnderwaterObservation) -> np.ndarray:
        """Return a 1-D float32 thruster action vector of shape (action_dim,) in [-1, 1]."""

    def predict_batch(self, obs_list: list[UnderwaterObservation]) -> list[np.ndarray]:
        """Batch prediction; subclasses may override for vectorized inference."""
        return [self.predict(obs) for obs in obs_list]

    def close(self) -> None:
        """Release resources or close network connections."""

    def get_metadata(self) -> dict[str, Any]:
        """Return adapter metadata for benchmark reports and HDF5 logging."""
        return {
            "adapter_class": self.__class__.__name__,
            "action_dim": self.action_dim,
        }
