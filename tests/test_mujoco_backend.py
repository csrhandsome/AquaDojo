"""Physics and synchronization checks for the optional MuJoCo backend."""
import numpy as np
import pytest

mujoco = pytest.importorskip('mujoco')

from env.backends.mujoco_env import MujocoAbyssalEnv
from env.backends.mujoco_physics import MujocoPhysics
from env.backends.abyssal_renderer import build_page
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
    from task.AquaDojo.tasks.base_task import SceneObject, TaskInstance
    instance = TaskInstance('test', 'test', 'test', 'test', 0, [0, 0, 0], 0,
                            [5, 0, 0], [[5, 0, 0]], 'test',
                            objects=[SceneObject('rock', 'rock', [3, 0, 0], .8)])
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
        assert np.linalg.norm(result.obs.state[:3] - initial.state[:3]) > 0
        assert env.physics.terrain_bounds is not None
    finally:
        env.close()


def test_proxy_success_requires_visible_coverage_and_reports_its_scope():
    class Renderer(RecordingRenderer):
        def object_visible(self, *_args, **_kwargs):
            return False

    env = MujocoAbyssalEnv(renderer_factory=Renderer)
    try:
        env.reset(seed=0)
        env.stage_monitor.index = len(env.instance.stages)
        result = env.step([0, 0, 0])
        assert result.info['success']
        assert result.info['success_scope'] == 'stage_conditions_and_available_collision_proxies'
        assert result.info['benchmark_success'] is None
        env.physics.scene_instances_available = False
        assert not env.step([0, 0, 0]).info['success']
    finally:
        env.close()


def test_reset_rejects_recognizable_initial_goal_and_closes_renderer():
    class VisibleRenderer(RecordingRenderer):
        closed = False

        def object_visible(self, *_args, **_kwargs):
            return True

        def close(self):
            self.closed = True

    env = MujocoAbyssalEnv(renderer_factory=VisibleRenderer)
    with pytest.raises(ValueError, match='recognizable in the initial frame'):
        env.reset(seed=0)
    assert env.renderer is None


def test_return_pilot_requires_checkpoints_before_success():
    env = MujocoAbyssalEnv(renderer_factory=RecordingRenderer)
    try:
        env.reset(task='wreck_return_pilot', seed=0)
        assert not env.step([0, 0, 0]).info['success']
        for waypoint in env.instance.waypoints[:-1]:
            env.physics.data.qpos[:3] = waypoint
            env.physics.data.qvel[:] = 0
            env.physics.mj.mj_forward(env.physics.model, env.physics.data)
            result = env.step([0, 0, 0])
        assert result.info['checkpoints_reached'] == len(env.instance.waypoints) - 1
        env.physics.data.qpos[:3] = env.instance.goal_pos
        env.physics.data.qvel[:] = 0
        env.physics.mj.mj_forward(env.physics.model, env.physics.data)
        result = env.step([0, 0, 0])
        assert result.info['route_completed']
        assert not result.info['success']
        assert result.info['benchmark_success'] is None
    finally:
        env.close()


def test_renderer_encodes_all_pilot_objects_and_colors():
    page = build_page(get_task('wreck_search_pilot').generate(0), 320, 180)
    assert page.count('"mesh": 28') >= 3
    assert 'mat == 7' in page and 'mat == 8' in page
    assert '0.9216,0.7059,0.1373' in page
    assert '0.1569,0.5098,0.9020' in page


def test_pipeline_uses_shared_material_for_repeated_sections():
    import json

    page = build_page(get_task('pipeline_pilot').generate(0), 320, 180)
    assert page.count('"mesh": 29') > 50
    assert 'mat == 7' in page and 'mat == 8' in page and 'mat == 9' in page
    assert 'mat == 10' not in page
    payload = page.split('const TASK=', 1)[1].split(';', 1)[0]
    pipes = [obj for obj in json.loads(payload)['objects'] if obj['mesh'] == 29]
    assert len({tuple(round(v, 3) for v in obj['quat']) for obj in pipes}) > 1


def test_native_ship_proxy_reports_contact():
    from task.AquaDojo.tasks.long_route_pilot import TERRAIN, make_pilot

    instance, _ = make_pilot('T08', 0)
    physics = MujocoPhysics(instance, terrain_path=TERRAIN)
    assert physics.scene_ship_proxy
    physics.data.qpos[:3] = [59.5, -6, 22]
    physics.mj.mj_forward(physics.model, physics.data)
    assert 'scene_ship' in physics.contacts()


def test_native_static_proxy_coordinates_and_counts(tmp_path):
    import json
    import xml.etree.ElementTree as ET

    from task.AquaDojo.tasks.base_task import TaskInstance

    # Native coordinates are x, y-up, z; model coordinates are x, -z, y+45.
    rock = [1, -40, 2, 1, 0, 0, 0, 1, 1, 0, 0, 0]
    prop = [2, -40, 3, .8, 0, 0, 0, 1, 4, 0, 0, 0]
    data = {'solids': rock, 'ranges': [[0, 1], [1, 0], [1, 0], [1, 0]],
            'chunks': [[], [], [], [], [], []], 'props': [prop]}
    (tmp_path / 'upstream_instances.json').write_text(json.dumps(data))
    instance = TaskInstance('test', 'test', 'test', 'test', 0, [0, 0, 5], 0,
                            [4, -4, 5], [[4, -4, 5]], 'test')
    world = ET.Element('worldbody')
    counts = MujocoPhysics._add_scene_rocks(world, instance, tmp_path / 'terrain.density')
    assert counts == (1, 1)
    positions = [np.fromstring(node.attrib['pos'], sep=' ') for node in world]
    assert np.allclose(positions[0], [1, -2, 5])
    assert np.allclose(positions[1], [2, -3, 5])
