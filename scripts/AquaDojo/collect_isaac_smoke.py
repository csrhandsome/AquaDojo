"""Collect a PhysX + RTX + underwater optics smoke trajectory on Isaac Sim 5.1.

The RGB recorded at t is captured before action[t] and its five 100 Hz substeps.
This experimental collector supports Abyssal Garden T05 only.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--abyssal-garden", action="store_true", help="Use experimental Abyssal Garden T05 region")
    parser.add_argument("--task", choices=("avoid_single_rock",), default="avoid_single_rock")
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--out-dir", default="datasets/isaac_smoke")
    parser.add_argument("--abyssal-optics", action="store_true",
                        help="GPU Abyssal Garden water optics (haze, surface, caustics, shafts, snow, grade)")
    parser.add_argument("--shaft-gain", type=float, default=1.0)
    parser.add_argument("--exposure", type=float, default=1.0)
    args = parser.parse_args()
    if not args.abyssal_garden or args.task != "avoid_single_rock":
        parser.error("Only --abyssal-garden --task avoid_single_rock is retained")
    if args.steps < 1 or args.width < 2 or args.height < 2 or args.width % 2 or args.height % 2:
        parser.error("--steps must be positive and image dimensions must be positive even numbers")
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    hdf5_path = out_dir / f"episode_seed_{args.seed:04d}.hdf5"
    video_path = out_dir / f"episode_seed_{args.seed:04d}.mp4"
    if hdf5_path.exists() or video_path.exists():
        raise FileExistsError(f"Output already exists for seed {args.seed} in {out_dir}")

    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "width": args.width, "height": args.height})
    try:
        import imageio.v2 as imageio
        import numpy as np
        import omni.replicator.core as rep
        import omni.timeline
        import omni.usd
        from isaacsim.core.api import World
        from isaacsim.core.api.objects import DynamicCuboid
        from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdPhysics, UsdShade

        from env.controller_manager.pid_3dof import PID3DOFController
        from env.planner_manager.astar_3d import plan_path_3d
        from env.planner_manager.planar_navigation import AbyssalDensityMap, PathFollower, plan_planar
        from src.data_collection.hdf5_writer import AquaDojoHDF5Writer
        from src.eval_client.adapters.base import UnderwaterObservation
        from task.AquaDojo.tasks.registry import get_task

        scene_id = "abyssal_garden_full"
        scene_path = ROOT / "assets/scenes/abyssal_garden/abyssal_garden_full.usdc"
        if not scene_path.exists():
            raise FileNotFoundError(scene_path)
        world = World(stage_units_in_meters=1.0, physics_dt=0.01, rendering_dt=0.05, backend="numpy")
        stage = omni.usd.get_context().get_stage()
        ref = stage.DefinePrim("/World/Environment", "Xform")
        ref.GetReferences().AddReference(str(scene_path))
        light = UsdLux.DomeLight.Define(stage, "/World/SkyLight")
        light.CreateIntensityAttr(650)
        sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
        sun.CreateIntensityAttr(1800)
        if args.abyssal_optics:
            from env.camera_manager import abyssal_optics as ao
            # Sun comes from the upstream direction and is attenuated by the water column
            # above the ROV, so RTX shading/shadows already carry the underwater tint.
            depth_z = 4.4
            sc = ao.sun_light_color(depth_z)
            sc = tuple(c / 1.7 for c in sc)
            ac = ao.ambient_light_color(depth_z)
            sun.CreateColorAttr(Gf.Vec3f(*sc))
            sun.CreateIntensityAttr(5200)
            light.CreateColorAttr(Gf.Vec3f(*ac))
            light.CreateIntensityAttr(1600)
            sun_rot = Gf.Rotation(Gf.Vec3d(0, 0, 1), Gf.Vec3d(*ao.SUN_USD))
            sun_quat = sun_rot.GetQuat()
            UsdGeom.Xformable(sun).AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(
                Gf.Quatd(sun_quat.GetReal(), sun_quat.GetImaginary()))
        else:
            UsdGeom.Xformable(sun).AddRotateXYZOp().Set(Gf.Vec3f(35, 25, 15))

        rng = np.random.default_rng(args.seed)
        obstacle = None
        obstacle_radius = 0.0
        if args.task == "move_forward":
            start = np.array([-55.0, 15.0 + float(rng.uniform(-0.2, 0.2)), -1.0], dtype=np.float32)
            waypoints = [start + np.array([5.0, 0.0, 0.0], dtype=np.float32)]
            colors = [(1.0, 0.7, 0.02)]
            task_id = "T01"
            instruction = "Navigate forward to the yellow beacon."
        else:
            task = get_task(args.task).generate(args.seed)
            # Translate the original seed-generated layout to a clear part of S02;
            # waypoint offsets and the task's red-then-blue semantics are preserved.
            offset = np.array([-55.0, 15.0, 2.5], dtype=np.float32)
            start = np.asarray(task.start_pos, dtype=np.float32) + offset
            waypoints = [np.asarray(point, dtype=np.float32) + offset for point in task.waypoints]
            colors = ([(0.92, 0.05, 0.03), (0.03, 0.25, 1.0)]
                      if args.task == "visit_two_waypoints" else [(1.0, 0.7, 0.02)])
            task_id = task.task_id
            instruction = task.language_instruction
            if args.task == "avoid_single_rock":
                rock = next(item for item in task.objects if item.collidable)
                obstacle = np.asarray(rock.pos, dtype=np.float32) + offset
                obstacle_radius = float(rock.radius)
                if args.abyssal_garden:
                    start = np.array([-10.0, 0.0, 4.4], dtype=np.float32)
                    waypoints = [np.array([-2.0, 0.0, 4.4], dtype=np.float32)]
                    obstacle = np.array([-6.0, 0.0, 3.4], dtype=np.float32)
                    obstacle_radius = 1.38
                if args.abyssal_garden:
                    import json
                    data = json.loads((ROOT / "assets/scenes/abyssal_garden/source_meshes.json").read_text())["rock"]
                    vertices = np.asarray(data["p"], dtype=np.float32).reshape(-1, 3)[:, [0, 2, 1]]
                    vertices *= np.array([1.15, -1.15, 1.7], dtype=np.float32)
                    rock_prim = UsdGeom.Mesh.Define(stage, "/World/ObstacleRock")
                    rock_prim.CreatePointsAttr([Gf.Vec3f(*map(float, vertex)) for vertex in vertices])
                    faces = np.asarray(data["i"], dtype=np.int32).reshape(-1, 3)
                    fn = np.cross(vertices[faces[:, 1]] - vertices[faces[:, 0]],
                                  vertices[faces[:, 2]] - vertices[faces[:, 0]])
                    normals = np.zeros_like(vertices)
                    for corner in range(3):
                        np.add.at(normals, faces[:, corner], fn)
                    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8)
                    rock_prim.CreateNormalsAttr([Gf.Vec3f(*map(float, normal)) for normal in normals])
                    rock_prim.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
                    rock_prim.CreateFaceVertexCountsAttr([3] * (len(data["i"]) // 3))
                    rock_prim.CreateFaceVertexIndicesAttr(data["i"])
                    rock_prim.CreateDisplayColorAttr([Gf.Vec3f(0.22, 0.28, 0.21)])
                    rock_prim.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
                    face_vertices = vertices[faces]
                    axis = np.argmax(np.abs(fn), axis=1)
                    uv = np.empty((len(faces), 3, 2), dtype=np.float32)
                    for dim, coords in ((0, (1, 2)), (1, (0, 2)), (2, (0, 1))):
                        mask = axis == dim
                        uv[mask] = face_vertices[mask][:, :, coords] * 0.43
                    primvar = UsdGeom.PrimvarsAPI(rock_prim).CreatePrimvar(
                        "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
                    primvar.Set([Gf.Vec2f(*map(float, p)) for p in uv.reshape(-1, 2)])
                    material = UsdShade.Material.Get(stage, "/World/Environment/Looks/Rock")
                    if material:
                        UsdShade.MaterialBindingAPI.Apply(rock_prim.GetPrim()).Bind(material)
                    UsdGeom.Xformable(rock_prim).AddTranslateOp().Set(Gf.Vec3d(*map(float, obstacle)))
                    mesh = rock_prim.GetPrim()
                UsdPhysics.CollisionAPI.Apply(mesh)
                UsdPhysics.MeshCollisionAPI.Apply(mesh).CreateApproximationAttr("convexHull")
        goal = waypoints[-1]
        guidance_waypoints = waypoints
        if obstacle is not None:
            waypoints = [goal]
        visible_points = [goal] if args.task == "avoid_single_rock" else waypoints
        for i, (point, color) in enumerate(zip(visible_points, colors, strict=True)):
            beacon = UsdGeom.Sphere.Define(stage, f"/World/TargetBeacon{i}")
            beacon.CreateRadiusAttr(0.38)
            beacon.CreateDisplayColorAttr([Gf.Vec3f(*color)])
            if args.abyssal_optics:
                # Self-lit beacon: underwater sun filtering must not turn yellow to green.
                bm = UsdShade.Material.Define(stage, f"/World/Looks/Beacon{i}")
                sh = UsdShade.Shader.Define(stage, f"/World/Looks/Beacon{i}/Shader")
                sh.CreateIdAttr("UsdPreviewSurface")
                sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
                sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*[c * 0.8 for c in color]))
                sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.35)
                bm.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
                UsdShade.MaterialBindingAPI.Apply(beacon.GetPrim()).Bind(bm)
            UsdGeom.Xformable(beacon).AddTranslateOp().Set(Gf.Vec3d(*map(float, point)))
        mass = 12.5
        robot = world.scene.add(DynamicCuboid(prim_path="/World/ROV", name="rov", position=start,
                                              scale=np.array([0.48, 0.36, 0.28]), mass=mass))
        camera = UsdGeom.Camera.Define(stage, "/World/FrontCamera")
        camera.CreateFocalLengthAttr(18.0)
        camera.CreateHorizontalApertureAttr(36.0)
        camera.CreateClippingRangeAttr(Gf.Vec2f(0.05, 100.0))
        cam_transform = UsdGeom.Xformable(camera)
        camera_translation = cam_transform.AddTranslateOp()
        # Camera -Z looks along ROV +X; camera +Y points along ROV +Z.
        camera_orientation = cam_transform.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)

        def update_camera_pose() -> None:
            position, quaternion = robot.get_world_pose()
            base_rotation = Gf.Quatd(float(quaternion[0]), Gf.Vec3d(*map(float, quaternion[1:])))
            offset = Gf.Rotation(base_rotation).TransformDir(Gf.Vec3d(0.32, 0.0, 0.04))
            camera_translation.Set(Gf.Vec3d(*map(float, position)) + offset)
            camera_orientation.Set(base_rotation * Gf.Quatd(0.5, Gf.Vec3d(0.5, -0.5, -0.5)))

        render_product = rep.create.render_product("/World/FrontCamera", (args.width, args.height))
        rgb = rep.AnnotatorRegistry.get_annotator("rgb")
        depth = rep.AnnotatorRegistry.get_annotator("distance_to_camera")
        rgb.attach([render_product])
        depth.attach([render_product])
        world.reset()
        update_camera_pose()
        for _ in range(12):
            world.render()

        optics = None
        if args.abyssal_optics:
            optics = ao.AbyssalOptics(args.width, args.height, seed=args.seed,
                                      shaft_gain=args.shaft_gain, exposure=args.exposure)

        def read_observation() -> UnderwaterObservation:
            position, orientation = robot.get_world_pose()
            linear = robot.get_linear_velocity()
            angular = robot.get_angular_velocity()
            state = np.concatenate((position, orientation, linear, angular)).astype(np.float32)
            image = np.asarray(rgb.get_data(), dtype=np.uint8)
            ranges = np.asarray(depth.get_data(), dtype=np.float32)
            if image.shape != (args.height, args.width, 4) or ranges.shape != (args.height, args.width):
                raise RuntimeError(f"Invalid RTX outputs: RGB {image.shape}, depth {ranges.shape}")
            raw_ranges = np.where(np.isfinite(ranges), ranges, 1e4)
            ranges = np.nan_to_num(ranges, nan=50.0, posinf=50.0, neginf=0.0)
            if read_observation.first:
                from PIL import Image

                Image.fromarray(image[:, :, :3]).save(out_dir / f"camera_debug_seed_{args.seed:04d}.png")
                print(f"CAMERA_DEBUG rgb={image.min()}..{image.max()} mean={image.mean():.2f} "
                      f"depth={ranges.min():.3f}..{ranges.max():.3f}", flush=True)
                read_observation.first = False
            if optics is not None:
                base = Gf.Rotation(Gf.Quatd(float(orientation[0]), Gf.Vec3d(*map(float, orientation[1:]))))
                cam_pos = np.asarray(position, dtype=float) + np.array(base.TransformDir(Gf.Vec3d(0.32, 0.0, 0.04)))
                color = optics(image, raw_ranges, cam_pos, orientation, read_observation.t)
                read_observation.t += 0.05
                return UnderwaterObservation(vision={"front_rgb": {"color": color}},
                                             state=state, instruction=instruction,
                                             goal_pos=goal.copy())
            # Beer-Lambert absorption and veiling light, inspired by the
            # underwater optical attenuation.
            # Work in linear light; background rays converge to water colour.
            rgb_srgb = image[:, :, :3].astype(np.float32) / 255.0
            linear = np.where(rgb_srgb <= 0.04045, rgb_srgb / 12.92,
                              ((rgb_srgb + 0.055) / 1.055) ** 2.4)
            trans = np.exp(-np.minimum(ranges, 60.0)[..., None] * np.array([0.095, 0.033, 0.022]))
            water = np.array([0.015, 0.26, 0.34], dtype=np.float32)
            result = np.clip(linear * trans + water * (1.0 - trans), 0.0, 1.0)
            result = np.where(result <= 0.0031308, 12.92 * result,
                              1.055 * result ** (1.0 / 2.4) - 0.055)
            color = np.asarray(np.clip(result * 255.0, 0, 255), dtype=np.uint8)
            return UnderwaterObservation(vision={"front_rgb": {"color": color}},
                                         state=state, instruction=instruction,
                                         goal_pos=goal.copy())

        read_observation.first = True
        read_observation.t = 0.0
        if obstacle is not None:
            # Includes footprint and tracking margin; use a vertical cylinder
            # instead of allowing A* to cut through the tall rock in 3D.
            inflated = [(obstacle, obstacle_radius + 1.35)]
            terrain_clear = None
            if args.abyssal_garden:
                density = AbyssalDensityMap(ROOT / "assets/scenes/abyssal_garden/full_terrain.density", float(start[2]))
                terrain_clear = density.segment_clear
            planned_waypoints = plan_planar(start, goal, inflated, terrain_clear=terrain_clear)
            controller = PathFollower(start.tolist(), planned_waypoints, lookahead=0.9)
        else:
            controller = PID3DOFController({"kp_surge": 0.24, "kd_surge": 0.35,
                                          "kp_heave": 0.3, "kd_heave": 0.3,
                                          "kp_yaw": 0.4, "kd_yaw": 0.2})
            planned_waypoints = []
            current_point = start
            for point in guidance_waypoints:
                planned_waypoints.extend(plan_path_3d(current_point, point))
                current_point = point
            controller.reset({"planned_waypoints": planned_waypoints})
        writer = AquaDojoHDF5Writer()
        writer.start_episode({"task_id": task_id, "task_name": args.task, "scene_id": scene_id,
                              "seed": args.seed, "language_instruction": instruction,
                              "start_pose": start.tolist(), "goal_pose": goal.tolist(), "backend": "isaacsim",
                              "environment_config": {"render": "RTX + AquaDojo depth-based underwater optics",
                                  "scene_path": str(scene_path.relative_to(ROOT)), "physics_hz": 100,
                                  "waypoints": [point.tolist() for point in waypoints],
                                  "planned_waypoints": planned_waypoints,
                                  "obstacle": (None if obstacle is None else
                                      {"center": obstacle.tolist(), "horizontal_radius": obstacle_radius,
                                       "asset": "abyssal_garden/meshChunk(1,3)",
                                       "inflated_radius": obstacle_radius + 1.35}),
                                  "control_hz": 20, "resolution": [args.width, args.height], "buoyancy_ratio": 1.0,
                                  "linear_drag_coeff": [8.0, 12.0, 12.0],
                                  "attenuation_coeff": [0.095, 0.033, 0.022],
                                  "backscatter_coeff": [0.095, 0.033, 0.022],
                                  "backscatter_color": [0.015, 0.26, 0.34],
                                  "collision_metrics": "not measured"}})
        obs = read_observation()
        frames = []
        success = False
        completed_waypoints = 0
        min_clearance = float("inf")
        for step in range(args.steps):
            frames.append(obs.vision["front_rgb"]["color"])
            action = controller.predict(obs)
            wrench = np.array([80 * action[0], 0, 60 * action[1], 0, 0, 20 * action[2]], dtype=np.float32)
            for _ in range(5):
                vel = robot.get_linear_velocity()
                omega = robot.get_angular_velocity()
                _, quat = robot.get_world_pose()
                yaw = math.atan2(2 * (quat[0] * quat[3] + quat[1] * quat[2]),
                                 1 - 2 * (quat[2] ** 2 + quat[3] ** 2))
                force = np.array([math.cos(yaw) * wrench[0], math.sin(yaw) * wrench[0],
                                  wrench[2] + mass * 9.81]) - np.array([8.0, 12.0, 12.0]) * vel
                torque = np.array([0.0, 0.0, wrench[5]]) - np.array([1.0, 1.0, 1.0]) * omega
                robot._rigid_prim_view.apply_forces_and_torques_at_pos(
                    forces=force.astype(np.float32).reshape(1, 3), torques=torque.astype(np.float32).reshape(1, 3))
                world.step(render=False)
                if obstacle is not None:
                    position, _ = robot.get_world_pose()
                    clearance = float(np.linalg.norm(position[:2] - obstacle[:2])) - obstacle_radius - 0.30
                    min_clearance = min(min_clearance, clearance)
            update_camera_pose()
            world.render()
            next_obs = read_observation()
            distance = float(np.linalg.norm(next_obs.state[:3] - goal))
            if (completed_waypoints < len(waypoints)
                    and np.linalg.norm(next_obs.state[:3] - waypoints[completed_waypoints]) < 0.75):
                completed_waypoints += 1
            success = completed_waypoints == len(waypoints) and (obstacle is None or min_clearance > 0)
            done = success or step == args.steps - 1
            writer.record_step(obs, action, wrench, step * 0.05, 10.0 if success else -0.05 * distance, done)
            obs = next_obs
            if done:
                break
        if obstacle is not None:
            writer.update_metadata({"min_horizontal_clearance_m": min_clearance})
        writer.save(hdf5_path, success=success)
        with imageio.get_writer(video_path, fps=20, codec="libx264", macro_block_size=1) as video:
            for frame in frames:
                video.append_data(frame)
        if args.abyssal_garden:
            print(f"ANIMATION_TIMELINE seconds={omni.timeline.get_timeline_interface().get_current_time():.3f}",
                  flush=True)
        print(f"COLLECTION_OK hdf5={hdf5_path} video={video_path} frames={len(frames)} "
              f"success={success} waypoints={completed_waypoints}/{len(waypoints)} "
              f"final_distance={distance:.3f} min_clearance={min_clearance:.3f}", flush=True)
        world.stop()
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
