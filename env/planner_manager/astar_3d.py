"""3D Grid A* Planner for collision-free underwater waypoint generation."""

from __future__ import annotations

import heapq
import math
from typing import Any

import numpy as np


def _line_is_clear(
    p0: np.ndarray,
    p1: np.ndarray,
    obstacles: list[tuple[np.ndarray, float]],
    safety_margin: float,
    samples: int = 20,
) -> bool:
    for alpha in np.linspace(0.0, 1.0, samples):
        pt = (1.0 - alpha) * p0 + alpha * p1
        for center, radius in obstacles:
            if float(np.linalg.norm(pt - center)) <= radius + safety_margin:
                return False
    return True


def plan_path_3d(
    start: list[float] | np.ndarray,
    goal: list[float] | np.ndarray,
    obstacles: list[dict[str, Any]] | None = None,
    resolution: float = 0.5,
    safety_margin: float = 0.45,
) -> list[list[float]]:
    """Compute a collision-free 3D waypoint path from start to goal using 3D A*."""
    s = np.asarray(start, dtype=np.float32)
    g = np.asarray(goal, dtype=np.float32)
    obs_list = [(np.asarray(o["pos"], dtype=np.float32), float(o.get("radius", 0.5))) for o in (obstacles or [])]

    if not obs_list or _line_is_clear(s, g, obs_list, safety_margin):
        return [[round(float(v), 3) for v in g]]

    pts = [s, g] + [c for c, _ in obs_list]
    pts_arr = np.stack(pts, axis=0)
    b_min = np.min(pts_arr, axis=0) - 2.5
    b_max = np.max(pts_arr, axis=0) + 2.5

    def to_idx(p: np.ndarray) -> tuple[int, int, int]:
        idx = np.round((p - b_min) / resolution).astype(int)
        return int(idx[0]), int(idx[1]), int(idx[2])

    def to_world(idx: tuple[int, int, int]) -> np.ndarray:
        return b_min + np.asarray(idx, dtype=np.float32) * resolution

    grid_max = to_idx(b_max)
    s_idx = to_idx(s)
    g_idx = to_idx(g)

    def is_blocked(idx: tuple[int, int, int]) -> bool:
        if idx == s_idx or idx == g_idx:
            return False
        if not (0 <= idx[0] <= grid_max[0] and 0 <= idx[1] <= grid_max[1] and 0 <= idx[2] <= grid_max[2]):
            return True
        w = to_world(idx)
        for center, radius in obs_list:
            if float(np.linalg.norm(w - center)) <= radius + safety_margin:
                return True
        return False

    neighbors = [
        (dx, dy, dz)
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dz in (-1, 0, 1)
        if not (dx == 0 and dy == 0 and dz == 0)
    ]

    open_heap: list[tuple[float, tuple[int, int, int]]] = [(0.0, s_idx)]
    came_from: dict[tuple[int, int, int], tuple[int, int, int]] = {}
    g_score: dict[tuple[int, int, int], float] = {s_idx: 0.0}

    found = False
    max_expansions = 12000
    expansions = 0

    while open_heap and expansions < max_expansions:
        _, curr = heapq.heappop(open_heap)
        expansions += 1
        if curr == g_idx:
            found = True
            break

        for dx, dy, dz in neighbors:
            nxt = (curr[0] + dx, curr[1] + dy, curr[2] + dz)
            if is_blocked(nxt):
                continue
            step_cost = math.sqrt(dx * dx + dy * dy + dz * dz)
            tentative = g_score[curr] + step_cost
            if tentative < g_score.get(nxt, float("inf")):
                came_from[nxt] = curr
                g_score[nxt] = tentative
                h = math.dist(nxt, g_idx)
                heapq.heappush(open_heap, (tentative + h, nxt))

    if not found:
        return [[round(float(v), 3) for v in g]]

    raw_path: list[np.ndarray] = []
    node = g_idx
    while node in came_from:
        raw_path.append(to_world(node))
        node = came_from[node]
    raw_path.reverse()

    # Shortcut smoothing: keep minimal waypoints with clear line-of-sight
    smoothed: list[np.ndarray] = []
    anchor = s
    i = 0
    while i < len(raw_path):
        j = len(raw_path) - 1
        while j > i:
            if _line_is_clear(anchor, raw_path[j], obs_list, safety_margin):
                break
            j -= 1
        chosen = raw_path[j]
        smoothed.append(chosen)
        anchor = chosen
        i = j + 1

    if not smoothed or float(np.linalg.norm(smoothed[-1] - g)) > 0.25:
        smoothed.append(g)
    else:
        smoothed[-1] = g

    return [[round(float(v), 3) for v in wp] for wp in smoothed]
