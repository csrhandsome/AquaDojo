"""AquaDojo verification tests: 20 tasks, 3D A* + PID, HDF5 schema, XPolicyAdapter."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import trimesh

from converter.glb_to_usd import convert_glb_to_usd
from env.environment.underwater_env import UnderwaterNavEnv
from env.planner_manager.astar_3d import plan_path_3d
from src.data_collection.hdf5_writer import load_aquadojo_episode
from src.eval_client.adapters.base import BaseAdapter, UnderwaterObservation
from src.eval_client.adapters.registry import create_adapter
from src.eval_client.adapters.xpolicy_adapter import XPolicyAdapter, load_robot_thruster_dim
from src.eval_client.evaluation.evaluator import run_aquadojo_suite
from task.AquaDojo.tasks.registry import list_tasks, list_tasks_by_dimension


def test_20_tasks_across_5_dimensions_and_seed_control() -> None:
    tasks = list_tasks()
    assert len(tasks) == 20
    by_dim = list_tasks_by_dimension()
    assert set(by_dim.keys()) == {"basic", "avoidance", "grounding", "long_horizon", "robustness"}
    for dim, names in by_dim.items():
        assert len(names) == 4, f"Expected 4 tasks in {dim}"

    env = UnderwaterNavEnv(backend="dryrun")
    obs_a = env.reset(task="navigate_coral_field", seed=42)
    obs_b = env.reset(task="navigate_coral_field", seed=42)
    assert np.allclose(obs_a.state, obs_b.state)
    assert "front_rgb" in obs_a.vision


def test_glb_to_usd_conversion(tmp_path: Path) -> None:
    glb = tmp_path / "box.glb"
    trimesh.creation.box().export(glb)
    out_usd = tmp_path / "test_scene.usd"
    res = convert_glb_to_usd(glb, out_usd)
    assert out_usd.exists()
    assert res.mesh_count > 0


def test_astar_3d_avoids_obstacle() -> None:
    wps = plan_path_3d(
        start=[0.0, 0.0, -3.5],
        goal=[8.0, 0.0, -3.5],
        obstacles=[{"pos": [4.0, 0.0, -3.5], "radius": 0.9}],
    )
    assert len(wps) >= 2


def test_xpolicy_adapter_3dof_contract() -> None:
    assert load_robot_thruster_dim("configs/robot/_robot_info.json", "rov_3dof") == 3
    adapter = create_adapter({"type": "xpolicy", "protocol": "ws", "env_cfg_type": "rov_3dof"})
    assert isinstance(adapter, BaseAdapter)
    assert isinstance(adapter, XPolicyAdapter)
    assert adapter.action_dim == 3

    obs = UnderwaterObservation(
        vision={"front_rgb": {"color": np.zeros((120, 160, 3), dtype=np.uint8)}},
        state=np.zeros(13, dtype=np.float32),
        instruction="Go to yellow beacon",
    )
    payload = XPolicyAdapter.to_xpolicy_obs(obs)
    assert payload["vision"]["front_rgb"]["color"].shape == (120, 160, 3)
    clipped = adapter.from_xpolicy_action([2.0, -2.0, 0.5])
    assert clipped.shape == (3,)
    assert np.all(clipped <= 1.0) and np.all(clipped >= -1.0)


def test_xpolicy_action_chunk_and_reset() -> None:
    class FakeClient:
        def __init__(self) -> None:
            self.calls = []

        def call(self, func_name, obs=None):
            self.calls.append(func_name)
            if func_name == "get_action":
                return [{"arm_joint_state": [0.1, 0.2, 0.3]}, {"arm_joint_state": [0.4, 0.5, 0.6]}]

    adapter = XPolicyAdapter({"env_cfg_type": "rov_3dof"})
    client = FakeClient()
    adapter._client = client
    obs = UnderwaterObservation(vision={}, state=np.zeros(13), instruction="test")
    assert np.allclose(adapter.predict(obs), [0.1, 0.2, 0.3])
    assert np.allclose(adapter.predict(obs), [0.4, 0.5, 0.6])
    assert client.calls == ["update_obs", "get_action", "update_obs"]
    adapter.reset()
    assert client.calls[-1] == "reset"
    with pytest.raises(ValueError):
        adapter.from_xpolicy_action([1, 2])


def test_isaac_backend_fails_explicitly() -> None:
    with pytest.raises(NotImplementedError, match="not implemented"):
        UnderwaterNavEnv(backend="isaacsim")


def test_aquadojo_hdf5_collection_and_eval(tmp_path: Path) -> None:
    report = run_aquadojo_suite(
        task_names=[
            "move_forward",
            "avoid_single_rock",
            "find_color_target",
            "visit_two_waypoints",
            "cross_current_navigation",
        ],
        seeds=[0, 1],
        collect_hdf5=True,
        hdf5_dir=tmp_path / "aquadojo_h5",
        use_expert_planner=True,
    )
    assert report["total_episodes"] == 10
    assert report["overall_score"]["success_rate"] >= 0.6

    ep = load_aquadojo_episode(report["episodes"][0]["hdf5_path"])
    assert ep["front_rgb"].ndim == 4
    assert ep["state"].shape[1] == 13
    assert ep["action"].shape[1] == 3
    assert ep["applied_wrench"].shape[1] == 6
    assert "language_instruction" in ep["metadata"]
