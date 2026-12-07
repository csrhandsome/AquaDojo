"""GLB -> USD converter for Isaac Sim & OceanSim underwater scenes.

Supports two backends:
1. `isaacsim`: Uses `omni.kit.asset_converter` when running inside Isaac Sim Python.
2. `usd_core` (default fallback): Uses `trimesh` + `pxr` (`usd-core`) to produce a valid
   Z-up `.usda` / `.usd` stage with mesh geometry, PBR preview surface materials,
   coordinate-frame conversion (Three.js Y-up -> Isaac Sim Z-up), and optional physics
   collider schemas (`UsdPhysics.CollisionAPI`).
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
import yaml

# Isaac extensions and bundled USD bindings are available only after Kit starts.
_isaac_app = None
if __name__ == "__main__" and "--isaac" in sys.argv:
    from isaacsim import SimulationApp

    _isaac_app = SimulationApp({"headless": True})
    from isaacsim.core.utils.extensions import enable_extension

    enable_extension("omni.kit.asset_converter")
    _isaac_app.update()

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade


@dataclass
class ConversionResult:
    """Result metadata from converting a GLB asset to USD."""

    glb_path: Path
    usd_path: Path
    mesh_count: int
    vertex_count: int
    face_count: int
    backend: str


def _load_converter_config(config_path: Path | None) -> dict[str, Any]:
    if config_path is None or not config_path.exists():
        return {
            "pipeline": {
                "coordinate_transform": {"rotate_x_deg": 90.0, "scale": 1.0},
                "physics": {"add_colliders": True},
            }
        }
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def convert_glb_to_usd(
    glb_path: str | Path,
    usd_path: str | Path,
    config_path: str | Path | None = None,
    use_isaac_converter: bool = False,
) -> ConversionResult:
    """Convert a `.glb` file into a Z-up `.usd`/`.usda` stage for Isaac Sim."""
    glb_file = Path(glb_path).resolve()
    usd_file = Path(usd_path).resolve()
    usd_file.parent.mkdir(parents=True, exist_ok=True)

    cfg = _load_converter_config(Path(config_path) if config_path else None)
    pipeline_cfg = cfg.get("pipeline", {})
    transform_cfg = pipeline_cfg.get("coordinate_transform", {})
    physics_cfg = pipeline_cfg.get("physics", {})

    rotate_x_deg = float(transform_cfg.get("rotate_x_deg", 90.0))
    scale = float(transform_cfg.get("scale", 1.0))
    add_colliders = bool(physics_cfg.get("add_colliders", True))

    if use_isaac_converter:
        return _convert_via_isaacsim(glb_file, usd_file, rotate_x_deg, scale, add_colliders)

    loaded = trimesh.load(glb_file, force="scene")
    if isinstance(loaded, trimesh.Trimesh):
        scene = trimesh.Scene({"mesh_0": loaded})
    else:
        scene = loaded

    stage = Usd.Stage.CreateNew(str(usd_file))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())

    # Root transform converting Three.js Y-up -> Isaac Sim Z-up
    scene_root = UsdGeom.Xform.Define(stage, "/World/Scene")
    scene_root.AddRotateXOp().Set(rotate_x_deg)
    scene_root.AddScaleOp().Set(Gf.Vec3f(scale, scale, scale))

    looks_scope = UsdGeom.Scope.Define(stage, "/World/Looks")

    mesh_count = 0
    total_verts = 0
    total_faces = 0

    for node_name in scene.graph.nodes_geometry:
        transform_mat, geom_name = scene.graph[node_name]
        geom = scene.geometry[geom_name]
        if not isinstance(geom, trimesh.Trimesh) or len(geom.faces) == 0:
            continue

        safe_name = "".join(c if c.isalnum() or c == "_" else "_" for c in node_name)
        if not safe_name or safe_name[0].isdigit():
            safe_name = f"mesh_{safe_name}"

        prim_path = f"/World/Scene/{safe_name}_{mesh_count}"
        usd_mesh = UsdGeom.Mesh.Define(stage, prim_path)

        # Apply node local-to-scene transform
        mat_gf = Gf.Matrix4d(*transform_mat.T.flatten().tolist())
        usd_mesh.AddTransformOp().Set(mat_gf)

        verts = np.asarray(geom.vertices, dtype=np.float64)
        faces = np.asarray(geom.faces, dtype=np.int32)

        usd_mesh.CreatePointsAttr([Gf.Vec3f(float(v[0]), float(v[1]), float(v[2])) for v in verts])
        usd_mesh.CreateFaceVertexCountsAttr([3] * len(faces))
        usd_mesh.CreateFaceVertexIndicesAttr(faces.flatten().tolist())

        if geom.vertex_normals is not None and len(geom.vertex_normals) == len(verts):
            normals = np.asarray(geom.vertex_normals, dtype=np.float64)
            usd_mesh.CreateNormalsAttr([Gf.Vec3f(float(n[0]), float(n[1]), float(n[2])) for n in normals])
            usd_mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)

        # Bind a simple UsdPreviewSurface material using baseColorFactor if available
        base_color = (0.25, 0.45, 0.55)
        visual = getattr(geom, "visual", None)
        mat = getattr(visual, "material", None)
        if mat is not None and hasattr(mat, "baseColorFactor") and mat.baseColorFactor is not None:
            rgba = np.asarray(mat.baseColorFactor, dtype=np.float32) / 255.0
            if len(rgba) >= 3:
                base_color = (float(rgba[0]), float(rgba[1]), float(rgba[2]))

        mat_path = f"{looks_scope.GetPath()}/Mat_{mesh_count}"
        usd_mat = UsdShade.Material.Define(stage, mat_path)
        shader = UsdShade.Shader.Define(stage, f"{mat_path}/PreviewSurface")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*base_color))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.75)
        usd_mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(usd_mesh.GetPrim()).Bind(usd_mat)

        if add_colliders:
            UsdPhysics.CollisionAPI.Apply(usd_mesh.GetPrim())

        mesh_count += 1
        total_verts += len(verts)
        total_faces += len(faces)

    stage.GetRootLayer().Save()

    # Write sidecar manifest next to USD
    manifest_path = usd_file.with_suffix(".manifest.json")
    manifest_path.write_text(
        json.dumps(
            {
                "source_glb": str(glb_file),
                "usd_path": str(usd_file),
                "mesh_count": mesh_count,
                "vertex_count": total_verts,
                "face_count": total_faces,
                "up_axis": "Z",
                "colliders_enabled": add_colliders,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    return ConversionResult(
        glb_path=glb_file,
        usd_path=usd_file,
        mesh_count=mesh_count,
        vertex_count=total_verts,
        face_count=total_faces,
        backend="usd_core",
    )


def _convert_via_isaacsim(
    glb_file: Path, usd_file: Path, rotate_x_deg: float, scale: float, add_colliders: bool
) -> ConversionResult:
    """Convert GLB -> USD using Isaac Sim's omni.kit.asset_converter extension."""
    import asyncio

    import omni.kit.asset_converter as asset_converter

    ctx = asset_converter.AssetConverterContext()
    ctx.ignore_materials = False
    ctx.use_meter_as_world_unit = True
    instance = asset_converter.get_instance()
    task = instance.create_converter_task(str(glb_file), str(usd_file), None, ctx)
    loop = asyncio.get_event_loop()
    pending = asyncio.ensure_future(task.wait_until_finished(), loop=loop)
    if _isaac_app is None:
        success = loop.run_until_complete(pending)
    else:
        while not pending.done():
            _isaac_app.update()
            loop.run_until_complete(asyncio.sleep(0))
        success = pending.result()
    if not success:
        raise RuntimeError(f"Isaac Sim asset_converter failed: {task.get_error_message()}")
    stage = Usd.Stage.Open(str(usd_file))
    if not stage:
        raise RuntimeError(f"Cannot open converted USD: {usd_file}")
    root = stage.GetDefaultPrim()
    if not root or not root.IsA(UsdGeom.Xformable):
        raise RuntimeError("Converted USD has no transformable default prim")
    source_up = UsdGeom.GetStageUpAxis(stage)
    if source_up == UsdGeom.Tokens.y:
        UsdGeom.Xformable(root).AddRotateXOp(opSuffix="sourceToZ").Set(rotate_x_deg)
    elif source_up != UsdGeom.Tokens.z:
        raise RuntimeError(f"Unsupported converted USD up axis: {source_up}")
    if scale != 1.0:
        UsdGeom.Xformable(root).AddScaleOp(opSuffix="sourceScale").Set(Gf.Vec3f(scale))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    meshes = [prim for prim in stage.Traverse() if prim.IsA(UsdGeom.Mesh)]
    if not meshes:
        raise RuntimeError("Converted USD contains no meshes")
    if add_colliders:
        for prim in meshes:
            UsdPhysics.CollisionAPI.Apply(prim)
    stage.GetRootLayer().Save()
    return ConversionResult(
        glb_path=glb_file,
        usd_path=usd_file,
        mesh_count=len(meshes),
        vertex_count=-1,
        face_count=-1,
        backend="isaacsim",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert Three.js GLB scene to Isaac Sim USD.")
    parser.add_argument("--glb", required=True, help="Input .glb file path")
    parser.add_argument("--usd", required=True, help="Output .usd / .usda file path")
    parser.add_argument("--config", default=None, help="Optional converter YAML config")
    parser.add_argument("--isaac", action="store_true", help="Use Isaac Sim omni.kit.asset_converter")
    args = parser.parse_args()

    res = convert_glb_to_usd(args.glb, args.usd, config_path=args.config, use_isaac_converter=args.isaac)
    print(
        json.dumps(
            {
                "status": "ok",
                "usd_path": str(res.usd_path),
                "mesh_count": res.mesh_count,
                "vertex_count": res.vertex_count,
                "face_count": res.face_count,
                "backend": res.backend,
            }
        )
    )


if __name__ == "__main__":
    try:
        main()
    finally:
        if _isaac_app is not None:
            _isaac_app.close()
