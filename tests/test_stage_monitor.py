import numpy as np

from task.AquaDojo.tasks.base_task import TaskStage
from task.AquaDojo.tasks.stage_monitor import StageMonitor, distance_to_polyline


def test_direction_gate_rejects_reverse_and_missed_crossings():
    monitor = StageMonitor([TaskStage('gate', [0, 0, 0], radius_m=2, direction=[1, 0, 0])])
    monitor.update([1, 0, 0], [-1, 0, 0], [0, 0, 0])
    assert not monitor.complete
    monitor.update([-1, 3, 0], [1, 3, 0], [0, 0, 0])
    assert not monitor.complete
    monitor.update([-1, 1, 0], [1, 1, 0], [0, 0, 0])
    assert monitor.complete


def test_observation_requires_evidence_and_consecutive_frames():
    monitor = StageMonitor([TaskStage('observe', [0, 0, 0], object_name='box', hold_steps=2)])
    zero = np.zeros(3)
    monitor.update(zero, zero, zero, visibility=None)
    monitor.update(zero, zero, zero, visibility={'box': True})
    monitor.update(zero, zero, zero, visibility={'box': False})
    assert not monitor.complete
    monitor.update(zero, zero, zero, visibility={'box': True})
    monitor.update(zero, zero, zero, visibility={'box': True})
    assert monitor.complete


def test_visual_difference_requires_sufficient_centered_pixels():
    from env.backends.abyssal_renderer import AbyssalRenderer

    renderer = object.__new__(AbyssalRenderer)
    renderer.width = renderer.height = 100
    renderer.render = lambda *_args, **_kwargs: np.zeros((100, 100, 3), dtype=np.uint8)
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    frame[40:50, 40:50] = 100
    assert renderer.object_visible(np.zeros(13), 0, 0, frame)
    frame[:] = 0
    frame[0:10, 0:10] = 100
    assert not renderer.object_visible(np.zeros(13), 0, 0, frame)


def test_pipeline_distance_uses_segments_and_height():
    path = [[0, 0, 0], [10, 0, 0], [10, 10, 0]]
    assert distance_to_polyline([5, 2, 2], path) == np.sqrt(8)
    assert distance_to_polyline([12, 5, 0], path) == 2
