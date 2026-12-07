"""Smoke-check 100 Hz PhysX forces and neutral buoyancy in Isaac Sim 5.1."""

from __future__ import annotations


def main() -> None:
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True})
    try:
        import numpy as np
        from isaacsim.core.api import World
        from isaacsim.core.api.objects import DynamicCuboid

        world = World(stage_units_in_meters=1.0, physics_dt=0.01, rendering_dt=0.05, backend="numpy")
        mass = 12.5
        robot = world.scene.add(
            DynamicCuboid(
                prim_path="/World/ROV",
                name="rov",
                position=np.array([0.0, 0.0, 2.0]),
                scale=np.array([0.5, 0.3, 0.2]),
                mass=mass,
            )
        )
        world.reset()
        for _ in range(100):
            velocity = robot.get_linear_velocity()
            # 20 N surge, neutral buoyancy and linear drag in world coordinates.
            force = np.array([[20.0, 0.0, mass * 9.81]]) - 2.2 * velocity.reshape(1, 3)
            robot._rigid_prim_view.apply_forces_and_torques_at_pos(forces=force.astype(np.float32))
            world.step(render=False)
        position, _ = robot.get_world_pose()
        print(f"PHYSX_SMOKE position={position.tolist()}", flush=True)
        if position[0] < 0.25 or abs(position[2] - 2.0) > 0.2:
            raise RuntimeError("PhysX force or buoyancy smoke check failed")
        world.stop()
    finally:
        app.close()


if __name__ == "__main__":
    main()
