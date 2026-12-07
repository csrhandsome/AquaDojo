"""Physics and synchronization checks for the optional MuJoCo backend."""
import numpy as np
import pytest

mujoco = pytest.importorskip('mujoco')

from env.backends.mujoco_env import MujocoAbyssalEnv
from env.backends.mujoco_physics import MujocoPhysics
from task.AquaDojo.tasks.registry import get_task


class RecordingRenderer:
    def __init__(self, *args, **kwargs):
        self.samples = []

    def render(self, state, time):
        self.samples.append((state.copy(), time))
        return np.zeros((4, 6, 3), dtype=np.uint8)

    def close(self):
        pass


def test_thruster_produces_motion_and_contact():
    instance = get_task('avoid_single_rock').generate(0)
    physics = MujocoPhysics(instance)
    start = physics.state().copy()
    contacts = set()
    for _ in range(300):
        contacts.update(physics.step([40, 0, 0, 0, 0, 0]))
        if contacts:
            break
    assert physics.state()[0] > start[0] + 1
    assert abs(physics.state()[2] - start[2]) < .01
    assert 'task_object' in contacts


def test_control_step_synchronizes_physics_and_rendering():
    env = MujocoAbyssalEnv(renderer_factory=RecordingRenderer)
    try:
        initial = env.reset(seed=0)
        result = env.step(np.array([.5, 0, 0]))
        samples = env.renderer.samples
        assert len(samples) == 2
        assert samples[0][1] == 0
        assert samples[1][1] == pytest.approx(.05)
        assert np.array_equal(initial.state, samples[0][0])
        assert np.array_equal(result.obs.state, samples[1][0])
        assert result.obs.state[0] > initial.state[0]
        assert env.physics.terrain_bounds is not None
    finally:
        env.close()
