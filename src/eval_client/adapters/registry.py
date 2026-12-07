"""Adapter registry and factory."""

from __future__ import annotations

from typing import Any

from src.eval_client.adapters.base import BaseAdapter
from src.eval_client.adapters.xpolicy_adapter import XPolicyAdapter

_ADAPTER_REGISTRY: dict[str, type[BaseAdapter]] = {
    "xpolicy": XPolicyAdapter,
}


def register_adapter(name: str, cls: type[BaseAdapter]) -> None:
    """Register a custom BaseAdapter subclass by name."""
    if not issubclass(cls, BaseAdapter):
        raise TypeError(f"{cls} must inherit from BaseAdapter")
    _ADAPTER_REGISTRY[name] = cls


def create_adapter(adapter_cfg: dict[str, Any]) -> BaseAdapter:
    """Instantiate a registered adapter from a config dictionary."""
    adapter_type = str(adapter_cfg.get("type", "pid_3dof"))
    if adapter_type == "pid_3dof" and "pid_3dof" not in _ADAPTER_REGISTRY:
        from env.controller_manager.pid_3dof import PID3DOFController

        _ADAPTER_REGISTRY["pid_3dof"] = PID3DOFController
    if adapter_type not in _ADAPTER_REGISTRY:
        available = ", ".join(sorted(_ADAPTER_REGISTRY))
        raise KeyError(f"Unknown adapter type {adapter_type!r}. Available: {available}")
    return _ADAPTER_REGISTRY[adapter_type](adapter_cfg)
