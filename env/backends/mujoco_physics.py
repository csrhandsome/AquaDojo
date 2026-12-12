"""MuJoCo 3-DOF ROV dynamics in the AquaDojo Z-up coordinate frame."""
from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np


class MujocoPhysics:
    """Free rigid body with body-frame thrusters and simplified water forces.

    Task objects use spherical proxies; nearby terrain uses a coarse voxel grid.
    """

    def __init__(self, instance, dt=0.01, mass=12.5, buoyancy_ratio=1.0, terrain_path=None):
        try:
            import mujoco
        except ImportError as exc:
            raise RuntimeError("Install the mujoco extra: uv sync --extra mujoco") from exc
        self.mj = mujoco
        self.instance = instance
        self.mass = mass
        self.buoyancy_ratio = buoyancy_ratio
        root = ET.Element("mujoco")
        ET.SubElement(root, "option", timestep=str(dt), gravity="0 0 -9.81", integrator="implicitfast")
        world = ET.SubElement(root, "worldbody")
        for i, obj in enumerate(instance.objects):
            if obj.collidable:
                ET.SubElement(world, "geom", name=f"obstacle_{i}", type="sphere", size=str(obj.radius),
                              pos=" ".join(map(str, obj.pos)), friction="0.7 0.005 0.0001")
        self.terrain_bounds = None
        self.scene_instances_available = bool(terrain_path is not None and
                                              Path(terrain_path).with_name('upstream_instances.json').exists())
        self.scene_ship_mesh_available = bool(terrain_path is not None and
                                              Path(terrain_path).with_name('source_meshes.json').exists())
        if terrain_path is not None:
            self.terrain_bounds = self._add_terrain(world, instance, Path(terrain_path))
            self.scene_rock_count, self.scene_prop_count = self._add_scene_rocks(world, instance, Path(terrain_path))
            self.scene_ship_proxy = self._add_scene_ship(root, world, instance, Path(terrain_path))
        else:
            self.scene_rock_count = 0
            self.scene_prop_count = 0
            self.scene_ship_proxy = False
        robot = ET.SubElement(world, "body", name="rov", pos=" ".join(map(str, instance.start_pos)))
        ET.SubElement(robot, "freejoint")
        ET.SubElement(robot, "geom", name="rov_geom", type="box", size="0.24 0.18 0.14", mass=str(mass))
        self.model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        self.data = mujoco.MjData(self.model)
        self.body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "rov")
        yaw = instance.start_yaw_rad
        self.data.qpos[3:7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
        mujoco.mj_forward(self.model, self.data)
        self.rov_geom = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "rov_geom")

    @staticmethod
    def _add_scene_ship(root, world, instance, terrain_path):
        """Approximate the native ship with a convex hull in world coordinates."""
        mesh_path = terrain_path.with_name('source_meshes.json')
        instance_path = terrain_path.with_name('upstream_instances.json')
        if not mesh_path.exists() or not instance_path.exists():
            return False
        points = np.asarray([instance.start_pos, instance.goal_pos] + instance.waypoints)
        low = points.min(axis=0) - [5., 5., 3.]
        high = points.max(axis=0) + [5., 5., 3.]
        ship_low = np.array([51.2, -31.5, 13.5])
        ship_high = np.array([66., 12.3, 35.3])
        if np.any(high < ship_low) or np.any(low > ship_high):
            return False
        with mesh_path.open() as handle:
            vertices = np.asarray(json.load(handle)['ship']['p'], dtype=float).reshape(-1, 3)
        with instance_path.open() as handle:
            source = json.load(handle)
        index, count = source['ranges'][11]
        if count != 1:
            raise ValueError('Expected exactly one native ship instance')
        row = np.asarray(source['solids'], dtype=float).reshape(-1, 12)[index]
        x, y, z, w = row[4:8]
        rotation = np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                             [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                             [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
        rotated = (vertices * row[3]) @ rotation.T
        converted = rotated[:, [0, 2, 1]] * [1., -1., 1.]
        # Exact duplicate vertices are unnecessary for a convex hull.
        converted = np.unique(np.round(converted, 5), axis=0)
        asset = ET.SubElement(root, 'asset')
        ET.SubElement(asset, 'mesh', name='scene_ship_hull', maxhullvert='128',
                      vertex=' '.join(f'{value:.5f}' for value in converted.flat))
        pos = [row[0], -row[2], row[1]+45.]
        ET.SubElement(world, 'geom', name='scene_ship', type='mesh', mesh='scene_ship_hull',
                      pos=' '.join(map(str, pos)))
        return True

    @staticmethod
    def _add_scene_rocks(world, instance, terrain_path):
        """Add spherical proxies for nearby native rocks, sponges, and corals."""
        path = terrain_path.with_name('upstream_instances.json')
        if not path.exists():
            return 0, 0
        with path.open() as handle:
            source = json.load(handle)
        instances = np.asarray(source['solids'], dtype=float).reshape(-1, 12)
        groups = source['ranges'][:4]
        solids = np.concatenate([instances[start:start+count] for start, count in groups if count])
        chunks = [np.asarray(v, dtype=float).reshape(-1, 12) for v in source['chunks'][:6] if v]
        props = [np.asarray(v, dtype=float).reshape(-1, 12) for v in source['props'] if v]
        points = np.asarray([instance.start_pos, instance.goal_pos] + instance.waypoints)
        low = points.min(axis=0) - [6., 6., 4.]
        high = points.max(axis=0) + [6., 6., 4.]
        counts = []
        for kind, groups in [('rock', [solids] + chunks), ('prop', props)]:
            rows = np.concatenate(groups) if groups else np.empty((0, 12))
            rows = rows[rows[:, 3] >= .5]
            positions = np.column_stack((rows[:, 0], -rows[:, 2], rows[:, 1]+45.))
            radii = rows[:, 3] * (1.15 if kind == 'rock' else 1.4)
            selected = np.all(positions+radii[:, None] >= low, axis=1) & np.all(
                positions-radii[:, None] <= high, axis=1)
            for i in np.flatnonzero(selected):
                ET.SubElement(world, 'geom', name=f'scene_{kind}_{i}', type='sphere',
                              pos=' '.join(map(str, positions[i])), size=str(radii[i]))
            counts.append(int(selected.sum()))
        return tuple(counts)

    @staticmethod
    def _add_terrain(world, instance, path):
        # Samples are spaced at 0.75 m, in source x/y/z order; the raw file
        # is indexed [source z, source y, source x]. Occupied samples become
        # boxes centered on those samples; consecutive x cells are merged.
        spacing = .75
        points = np.asarray([instance.start_pos, instance.goal_pos] + instance.waypoints + [o.pos for o in instance.objects])
        low = points.min(axis=0) - np.array([5., 5., 3.])
        high = points.max(axis=0) + np.array([5., 5., 3.])
        def indices(lo, hi, origin, size):
            a = max(0, int(np.floor((lo-origin)/spacing)))
            b = min(size-1, int(np.ceil((hi-origin)/spacing)))
            return a, b
        x0, x1 = indices(low[0], high[0], -192, 512)
        y0, y1 = indices(low[2], high[2], -11, 80)
        z0, z1 = indices(-high[1], -low[1], -192, 512)
        grid = np.memmap(path, dtype='<f4', mode='r', shape=(512, 80, 512))
        for iz in range(z0, z1+1):
            for iy in range(y0, y1+1):
                row = grid[iz, iy, x0:x1+1] > 0
                edges = np.diff(np.r_[False, row, False].astype(np.int8))
                for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True):
                    x = -192 + spacing*(x0 + (a+b-1)/2)
                    y = 192 - spacing*iz
                    z = -11 + spacing*iy
                    ET.SubElement(world, "geom", name=f"terrain_{iz}_{iy}_{a}", type="box",
                                  pos=f"{x} {y} {z}", size=f"{spacing*(b-a)/2} {spacing/2} {spacing/2}")
        return np.array([[-192+spacing*x0, 192-spacing*z1, -11+spacing*y0],
                         [-192+spacing*x1, 192-spacing*z0, -11+spacing*y1]])

    def contacts(self):
        result = set()
        contacts = self.data.contact[:self.data.ncon]
        robot_contacts = np.flatnonzero((contacts.geom1 == self.rov_geom) | (contacts.geom2 == self.rov_geom))
        for index in robot_contacts:
            contact = contacts[index]
            other = contact.geom2 if contact.geom1 == self.rov_geom else contact.geom1
            name = self.mj.mj_id2name(self.model, self.mj.mjtObj.mjOBJ_GEOM, other) or ''
            if name.startswith('terrain_'):
                result.add('terrain')
            elif name.startswith('scene_rock_'):
                result.add('scene_rock')
            elif name.startswith('scene_prop_'):
                result.add('scene_prop')
            elif name == 'scene_ship':
                result.add('scene_ship')
            else:
                result.add('task_object')
        return result

    def state(self):
        # mj_objectVelocity returns angular then linear, in world coordinates.
        velocity = np.zeros(6)
        self.mj.mj_objectVelocity(self.model, self.data, self.mj.mjtObj.mjOBJ_BODY, self.body_id, velocity, 0)
        return np.r_[self.data.qpos[:7], velocity[3:], velocity[:3]].astype(np.float32)

    def step(self, wrench):
        state = self.state()
        rot = self.data.xmat[self.body_id].reshape(3, 3)
        current = np.asarray(self.instance.current_mps, dtype=float).copy()
        if self.instance.variable_current:
            current[1] += 0.2 * math.sin(1.2 * self.data.time)
        relative = state[7:10] - current
        force = rot @ np.asarray(wrench[:3], dtype=float)
        force += np.array([0., 0., self.mass * 9.81 * self.buoyancy_ratio])
        force -= np.array([8., 12., 12.]) * relative
        torque = rot @ np.asarray(wrench[3:], dtype=float) - state[10:13]
        self.data.xfrc_applied[self.body_id] = np.r_[force, torque]
        self.mj.mj_step(self.model, self.data)
        self.mj.mj_forward(self.model, self.data)
        return self.contacts()
