"""Render a still preview of a USD scene with Isaac Sim, without changing the USD."""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--usd", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--oceansim", action="store_true", help="Apply OceanSim's depth-based GPU optical kernel")
    args = parser.parse_args()

    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "width": 640, "height": 480})
    try:
        import numpy as np
        import omni.replicator.core as rep
        import omni.usd
        from PIL import Image

        source = Path(args.usd).resolve()
        if not source.exists():
            raise FileNotFoundError(source)
        if not omni.usd.get_context().open_stage(str(source)):
            raise RuntimeError(f"Could not open {source}")
        app.update()
        rep.create.light(light_type="Distant", intensity=3000, rotation=(40, 35, 20))
        camera = rep.create.camera(position=(20, -25, 12), look_at=(0, 0, -2), focal_length=20)
        render_product = rep.create.render_product(camera, (640, 480))
        rgb = rep.AnnotatorRegistry.get_annotator("rgb")
        rgb.attach([render_product])
        depth = None
        if args.oceansim:
            depth = rep.AnnotatorRegistry.get_annotator("distance_to_camera")
            depth.attach([render_product])
        rep.orchestrator.step(rt_subframes=20)
        image = np.asarray(rgb.get_data())
        if image.shape != (480, 640, 4):
            raise RuntimeError(f"Unexpected rendered image shape: {image.shape}")
        if depth is not None:
            import warp as wp

            kernel_path = (
                Path(__file__).resolve().parents[2]
                / "third_party/OceanSim/isaacsim/oceansim/utils/UWrenderer_utils.py"
            )
            spec = importlib.util.spec_from_file_location("aquadojo_oceansim_renderer", kernel_path)
            if spec is None or spec.loader is None:
                raise RuntimeError(f"Cannot load OceanSim kernel: {kernel_path}")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            ranges = np.asarray(depth.get_data(), dtype=np.float32)
            if ranges.shape != image.shape[:2]:
                raise RuntimeError(f"Unexpected depth shape: {ranges.shape}")
            ranges = np.nan_to_num(ranges, nan=50.0, posinf=50.0, neginf=0.0)
            raw = wp.array(np.ascontiguousarray(image), dtype=wp.uint8, device="cuda:0")
            distances = wp.array(np.ascontiguousarray(ranges), dtype=wp.float32, device="cuda:0")
            output_image = wp.zeros_like(raw)
            wp.launch(
                module.UW_render_2,
                dim=image.shape[:2],
                inputs=[raw, distances, 1.0, wp.vec3f(0.04, 0.22, 0.34), wp.vec3f(0.45, 0.12, 0.08),
                        wp.vec3f(0.1, 0.1, 0.1)],
                outputs=[output_image],
                device="cuda:0",
            )
            image = output_image.numpy()
        output = Path(args.out).resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(image[:, :, :3]).save(output)
        print(f"Rendered {output}", flush=True)
        rgb.detach([render_product])
        if depth is not None:
            depth.detach([render_product])
    finally:
        app.close()


if __name__ == "__main__":
    main()
