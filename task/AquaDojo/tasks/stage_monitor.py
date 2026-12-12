"""Ordered direction-gate and observation/arrival stage checks."""
from __future__ import annotations

import numpy as np


def distance_to_polyline(point, points):
    """Distance from a 3D point to the nearest segment of a polyline."""
    point = np.asarray(point, dtype=float)
    points = np.asarray(points, dtype=float)
    starts, delta = points[:-1], np.diff(points, axis=0)
    denom = np.einsum('ij,ij->i', delta, delta)
    t = np.clip(np.einsum('ij,ij->i', point-starts, delta) / np.maximum(denom, 1e-12), 0, 1)
    return float(np.min(np.linalg.norm(starts + t[:, None]*delta - point, axis=1)))


class StageMonitor:
    def __init__(self, stages):
        self.stages = stages
        self.index = 0
        self.hold = 0

    def update(self, before, after, velocity, visibility=None):
        if self.index == len(self.stages):
            return
        stage = self.stages[self.index]
        before = np.asarray(before, dtype=float)
        after = np.asarray(after, dtype=float)
        center = np.asarray(stage.position, dtype=float)
        distance = np.linalg.norm(after - center)
        if stage.kind == 'gate':
            direction = np.asarray(stage.direction, dtype=float)
            norm = np.linalg.norm(direction)
            if norm == 0:
                raise ValueError('gate direction must be nonzero')
            direction /= norm
            previous = np.dot(before - center, direction)
            current = np.dot(after - center, direction)
            crossing = previous < 0 <= current
            if crossing:
                point = before + (after-before) * (-previous / (current-previous))
                crossing = np.linalg.norm(point-center) <= stage.radius_m
            complete = crossing
        elif stage.kind in {'arrive', 'observe'}:
            complete = distance <= stage.radius_m
            if stage.kind == 'arrive':
                complete = complete and np.linalg.norm(velocity) < .2
            else:
                # Missing visibility is unknown, never silently treated as visible.
                complete = complete and visibility is not None and visibility.get(stage.object_name) is True
            self.hold = self.hold + 1 if complete else 0
            complete = self.hold >= stage.hold_steps
        else:
            raise ValueError(f'unknown task stage {stage.kind!r}')
        if complete:
            self.index += 1
            self.hold = 0

    @property
    def complete(self):
        return self.index == len(self.stages)
