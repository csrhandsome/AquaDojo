"""Plan and follow a conservative horizontal path around cylindrical obstacles.

The horizontal footprint is intentional: tall obstacles cannot be bypassed by
an unmodelled vertical shortcut. All coordinates and radii are in metres.
"""
from __future__ import annotations

import heapq
import math

import numpy as np


def segment_clear(a, b, obstacles, terrain_clear=None):
    a, b = np.asarray(a, dtype=float)[:2], np.asarray(b, dtype=float)[:2]
    d = b - a
    for center, radius in obstacles:
        c = np.asarray(center, dtype=float)[:2]
        t = np.clip(np.dot(c - a, d) / max(np.dot(d, d), 1e-12), 0, 1)
        if np.linalg.norm(a + t * d - c) <= radius:
            return False
    return terrain_clear(a, b) if terrain_clear is not None else True


def plan_planar(start, goal, obstacles, resolution=0.25, terrain_clear=None):
    start, goal = np.asarray(start, dtype=float), np.asarray(goal, dtype=float)
    if any(np.linalg.norm(p[:2] - np.asarray(c)[:2]) <= r for p in (start, goal) for c, r in obstacles):
        raise ValueError('Start or goal lies inside an inflated obstacle')
    if terrain_clear is not None and any(not terrain_clear(p, p) for p in (start, goal)):
        raise ValueError('Start or goal lies inside terrain')
    if segment_clear(start, goal, obstacles, terrain_clear):
        return [goal.tolist()]
    points = np.array([start[:2], goal[:2]] + [np.asarray(c)[:2] for c, _ in obstacles])
    margin = max([r for _, r in obstacles] + [0]) + 2.0
    low, high = points.min(axis=0) - margin, points.max(axis=0) + margin
    end = tuple(np.rint((goal[:2] - low) / resolution).astype(int))
    begin = tuple(np.rint((start[:2] - low) / resolution).astype(int))
    bounds = np.ceil((high-low)/resolution).astype(int)
    def point(n): return low + np.array(n) * resolution
    queue = [(0., begin)]
    cost, previous = {begin: 0.}, {}
    while queue:
        _, node = heapq.heappop(queue)
        if node == end:
            break
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx == dy == 0:
                    continue
                nxt = (node[0]+dx, node[1]+dy)
                if not (0 <= nxt[0] <= bounds[0] and 0 <= nxt[1] <= bounds[1]):
                    continue
                if not segment_clear(point(node), point(nxt), obstacles, terrain_clear):
                    continue
                new = cost[node] + math.hypot(dx, dy)
                if new < cost.get(nxt, math.inf):
                    cost[nxt] = new
                    previous[nxt] = node
                    heapq.heappush(queue, (new + math.dist(nxt, end), nxt))
    else:
        raise RuntimeError('No collision-free path found')
    nodes = [end]
    while nodes[-1] != begin:
        nodes.append(previous[nodes[-1]])
    raw = [start[:2]] + [point(n) for n in reversed(nodes[1:-1])] + [goal[:2]]
    result, i = [], 0
    while i < len(raw)-1:
        j = len(raw)-1
        while j > i and not segment_clear(raw[i], raw[j], obstacles, terrain_clear):
            j -= 1
        if j == i:
            raise RuntimeError('No collision-free path segment')
        result.append([float(raw[j][0]), float(raw[j][1]), float(goal[2])])
        i = j
    return result


class PathFollower:
    """Monotonic projected progress and a forward lookahead with speed damping."""
    def __init__(self, start, path, lookahead=1.4):
        self.path = np.asarray([start] + path, dtype=float)
        self.lengths = np.linalg.norm(np.diff(self.path[:, :2], axis=0), axis=1)
        self.cumulative = np.r_[0., np.cumsum(self.lengths)]
        self.progress = 0.
        self.lookahead = lookahead

    def predict(self, obs):
        pos, q, vel, omega = obs.state[:3], obs.state[3:7], obs.state[7:10], obs.state[10:13]
        # Restrict projection to the current segment to avoid skipping around bends.
        idx = min(np.searchsorted(self.cumulative[1:], self.progress, side='right'), len(self.lengths)-1)
        a, b = self.path[idx, :2], self.path[idx+1, :2]
        v = b-a
        t = np.clip(np.dot(pos[:2]-a, v)/max(np.dot(v,v),1e-12), 0, 1)
        self.progress = max(self.progress, self.cumulative[idx] + t*self.lengths[idx])
        # On a sharp bend the vehicle can reach the waypoint without its
        # projection ever passing the end plane. Advance once it is close in
        # 3D, otherwise the lookahead can make it circle the corner forever.
        if idx < len(self.lengths)-1 and np.linalg.norm(pos - self.path[idx+1]) < 1.2:
            self.progress = max(self.progress, self.cumulative[idx+1])
        target_s = min(self.progress+self.lookahead, self.cumulative[-1])
        j = min(np.searchsorted(self.cumulative[1:], target_s, side='right'), len(self.lengths)-1)
        frac = (target_s-self.cumulative[j])/max(self.lengths[j],1e-12)
        target = self.path[j] + frac*(self.path[j+1]-self.path[j])
        yaw = math.atan2(2*(q[0]*q[3]+q[1]*q[2]), 1-2*(q[2]**2+q[3]**2))
        err = (math.atan2(target[1]-pos[1],target[0]-pos[0])-yaw+math.pi)%(2*math.pi)-math.pi
        fwd = math.cos(yaw)*vel[0]+math.sin(yaw)*vel[1]
        remain = max(0., self.cumulative[-1]-self.progress)
        speed = min(0.9, 0.7*remain) * max(0., math.cos(err))**2
        return np.clip(np.array([0.35*(speed-fwd), 0.3*(target[2]-pos[2])-0.3*vel[2],
                                 0.55*err-0.4*omega[2]], dtype=np.float32), -1, 1)


class AbyssalDensityMap:
    """Conservative sampled horizontal clearance from the source density grid.

    The source grid is Y-up and 0.75 m; the USD scene uses Z-up and shifts the
    source floor upward 45 m. Positive density is rock. This coarse sampling is
    an approximation and must be checked against the PhysX mesh during use.
    """
    def __init__(self, path, height, robot_radius=0.45):
        self.grid = np.memmap(path, dtype='<f4', mode='r', shape=(512, 80, 512))
        self.height = height
        self.radius = robot_radius

    def segment_clear(self, a, b):
        a, b = np.asarray(a)[:2], np.asarray(b)[:2]
        n = max(2, int(np.ceil(np.linalg.norm(b - a) / 0.2)) + 1)
        line = a[None, :] + np.linspace(0, 1, n)[:, None] * (b - a)[None, :]
        offsets = np.array([(x, y, z) for x in (-self.radius, 0, self.radius)
                            for y in (-self.radius, 0, self.radius) for z in (-0.25, 0, 0.25)])
        xyz = np.column_stack((line, np.full(n, self.height)))[:, None, :] + offsets[None, :, :]
        ix = np.rint((xyz[..., 0] + 192) / 0.75).astype(int)
        iy = np.rint((xyz[..., 2] - 45 + 56) / 0.75).astype(int)
        iz = np.rint((-xyz[..., 1] + 192) / 0.75).astype(int)
        if np.any((ix < 0) | (ix >= 512) | (iy < 0) | (iy >= 80) | (iz < 0) | (iz >= 512)):
            return False
        return bool(np.all(self.grid[iz, iy, ix] <= 0))

    def segment_clear_3d(self, a, b):
        """Check a sloped segment along its actual height, not a fixed slice."""
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        if a.shape != (3,) or b.shape != (3,):
            raise ValueError('3D segment endpoints must each have three coordinates')
        n = max(2, int(np.ceil(np.linalg.norm(b-a) / .2)) + 1)
        line = a[None, :] + np.linspace(0, 1, n)[:, None] * (b-a)[None, :]
        offsets = np.array([(x, y, z) for x in (-self.radius, 0, self.radius)
                            for y in (-self.radius, 0, self.radius) for z in (-.25, 0, .25)])
        xyz = line[:, None, :] + offsets[None, :, :]
        ix = np.rint((xyz[..., 0] + 192) / .75).astype(int)
        iy = np.rint((xyz[..., 2] + 11) / .75).astype(int)
        iz = np.rint((-xyz[..., 1] + 192) / .75).astype(int)
        if np.any((ix < 0) | (ix >= 512) | (iy < 0) | (iy >= 80) | (iz < 0) | (iz >= 512)):
            return False
        return bool(np.all(self.grid[iz, iy, ix] <= 0))
