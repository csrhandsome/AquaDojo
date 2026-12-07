"""Build an Isaac USD scene from the Abyssal Garden WebGPU terrain extraction.

The terrain and rock/coral meshes come from Noniv/abyssal-garden (MIT); see
third_party/abyssal-garden/LICENSE. Plants are a static approximation of its
procedural leaf shader, not a port of its animation or lighting shaders.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'assets/scenes/abyssal_garden'


def mesh(stage, path, vertices, faces, color, double_sided=False):
    obj = UsdGeom.Mesh.Define(stage, path)
    obj.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(vertices, dtype=np.float32)))
    obj.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, dtype=np.int32)))
    obj.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.asarray(faces, dtype=np.int32).reshape(-1)))
    vertices = np.asarray(vertices, dtype=np.float32)
    faces = np.asarray(faces, dtype=np.int32).reshape(-1, 3)
    face_normals = np.cross(vertices[faces[:, 1]] - vertices[faces[:, 0]],
                            vertices[faces[:, 2]] - vertices[faces[:, 0]])
    normals = np.zeros_like(vertices)
    for corner in range(3):
        np.add.at(normals, faces[:, corner], face_normals)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8)
    obj.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normals))
    obj.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    obj.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    obj.CreateDoubleSidedAttr(double_sided)
    interpolation = UsdGeom.Tokens.vertex if np.ndim(color) == 2 else UsdGeom.Tokens.constant
    pv = UsdGeom.PrimvarsAPI(obj).CreatePrimvar('displayColor', Sdf.ValueTypeNames.Color3fArray, interpolation)
    c = np.asarray(color, dtype=np.float32).reshape(-1, 3)
    pv.Set(Vt.Vec3fArray.FromNumpy(c))
    return obj


def rock_material(stage, obj, vertices, faces):
    """Bake dominant-axis projection of original procedural detail for USD."""
    vertices = np.asarray(vertices, dtype=np.float32)
    faces = np.asarray(faces, dtype=np.int32).reshape(-1, 3)
    p = vertices[faces]
    normal = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    axis = np.argmax(np.abs(normal), axis=1)
    uv = np.empty((len(faces), 3, 2), dtype=np.float32)
    for dim, coords in ((0, (1, 2)), (1, (0, 2)), (2, (0, 1))):
        mask = axis == dim
        uv[mask] = p[mask][:, :, coords] * 0.43
    st = UsdGeom.PrimvarsAPI(obj).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray,
                                                UsdGeom.Tokens.faceVarying)
    st.Set(Vt.Vec2fArray.FromNumpy(uv.reshape(-1, 2)))
    material = UsdShade.Material.Define(stage, '/World/Looks/Rock')
    preview = UsdShade.Shader.Define(stage, '/World/Looks/Rock/Preview')
    preview.CreateIdAttr('UsdPreviewSurface')
    preview.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(0.8)
    material.CreateSurfaceOutput().ConnectToSource(preview.ConnectableAPI(), 'surface')
    reader = UsdShade.Shader.Define(stage, '/World/Looks/Rock/UV')
    reader.CreateIdAttr('UsdPrimvarReader_float2')
    reader.CreateInput('varname', Sdf.ValueTypeNames.Token).Set('st')
    reader.CreateOutput('result', Sdf.ValueTypeNames.Float2)
    for name, path, input_name in [('Albedo', './textures/rock_albedo.png', 'diffuseColor'),
                                   ('Normal', './textures/rock_normal.png', 'normal')]:
        tex = UsdShade.Shader.Define(stage, '/World/Looks/Rock/' + name)
        tex.CreateIdAttr('UsdUVTexture')
        tex.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(path))
        tex.CreateInput('wrapS', Sdf.ValueTypeNames.Token).Set('repeat')
        tex.CreateInput('wrapT', Sdf.ValueTypeNames.Token).Set('repeat')
        tex.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), 'result')
        if name == 'Normal':
            tex.CreateInput('sourceColorSpace', Sdf.ValueTypeNames.Token).Set('raw')
            tex.CreateInput('scale', Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2, 2, 2, 1))
            tex.CreateInput('bias', Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1, -1, -1, 0))
        tex.CreateOutput('rgb', Sdf.ValueTypeNames.Float3)
        preview.CreateInput(input_name, Sdf.ValueTypeNames.Normal3f if name == 'Normal'
                            else Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), 'rgb')
    UsdShade.MaterialBindingAPI.Apply(obj.GetPrim()).Bind(material)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full', action='store_true', help='Build the full source terrain')
    args = parser.parse_args()
    raw = (OUT / ('full_terrain.bin' if args.full else 'terrain_region.bin')).read_bytes()
    n, ni = np.frombuffer(raw, dtype='<u4', count=2)
    vertices = np.frombuffer(raw, dtype='<f4', count=n * 3, offset=8).reshape(-1, 3).copy()
    faces = np.frombuffer(raw, dtype='<u4', count=ni, offset=8 + n * 12).reshape(-1, 3).copy()
    # WebGPU source is Y-up. Put its y=-45 ocean floor near z=0.
    vertices = vertices[:, [0, 2, 1]] * [1, -1, 1] + [0, 0, 45]
    src = json.loads((OUT / 'source_meshes.json').read_text())
    output = OUT / ('abyssal_garden_full.usdc' if args.full else 'abyssal_garden_region.usda')
    if output.exists():
        output.unlink()
    stage = Usd.Stage.CreateNew(str(output))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, '/World')
    stage.SetDefaultPrim(root.GetPrim())
    # Per-vertex rock and sediment variation. This does not reproduce the
    # original triplanar material or caustics shader.
    x, y, z = vertices.T
    noise = np.sin(x * 2.3 + np.sin(y * 1.4)) * np.cos(y * 1.9 + z * 2.4)
    bright = np.clip(0.64 + 0.14 * noise + 0.04 * np.sin(x * 7 + y * 3), 0.3, 1)
    sand = np.clip((3.4 - z) / 2.0, 0, 1)[:, None]
    col = bright[:, None] * (sand * np.array([0.36, 0.33, 0.23]) + (1-sand) * np.array([0.20, 0.27, 0.25]))
    terrain = mesh(stage, '/World/Terrain', vertices, faces, col)
    rock_material(stage, terrain, vertices, faces)
    UsdPhysics.CollisionAPI.Apply(terrain.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(terrain.GetPrim()).CreateApproximationAttr('none')

    # Read the original chunk generator's coordinates into a reusable mesh.
    for name in ('rock', 'rock2', 'coral', 'fan'):
        data = src[name]
        verts = np.asarray(data['p']).reshape(-1, 3)[:, [0, 2, 1]] * [1, -1, 1]
        obj = mesh(stage, '/World/Prototypes/' + name, verts, np.asarray(data['i']).reshape(-1, 3),
                   [0.25, 0.28, 0.21] if name.startswith('rock') else [0.58, 0.17, 0.30], True)
        UsdGeom.Imageable(obj).MakeInvisible()

    # Original source set-piece geometry and placements. In the upstream demo
    # these two objects are visual only and can be swum through.
    instances = json.loads((OUT / 'upstream_instances.json').read_text())
    solid = np.asarray(instances['solids'], dtype=np.float32).reshape(-1, 12)
    for name, mesh_id, color in [('fluke', 10, [0.20, 0.25, 0.21]),
                                 ('ship', 11, [0.25, 0.16, 0.08])]:
        start, count = instances['ranges'][mesh_id]
        if not count:
            continue
        record = solid[start]
        data = src[name]
        v = np.asarray(data['p'], dtype=np.float32).reshape(-1, 3) * record[3]
        q, qw = record[4:7], record[7]
        cross = np.cross(np.broadcast_to(q, v.shape), v)
        v = v + 2 * (qw * cross + np.cross(np.broadcast_to(q, v.shape), cross))
        v += record[:3]
        v = v[:, [0, 2, 1]] * [1, -1, 1] + [0, 0, 45]
        mesh(stage, '/World/' + name, v, np.asarray(data['i']).reshape(-1, 3), color, True)

    # Recreate a sampled static snapshot of the source W_LEAF vertex shader,
    # using its own makeWorld instance data. Animation and shading differ.
    leaf_dtype = np.dtype([('f', '<f4', (8,)), ('kind', 'u1'), ('s1', 'u1'),
                           ('s2', 'u1'), ('bend', 'u1')])
    leaves = np.fromfile(OUT / 'leaves_big.bin', dtype=leaf_dtype)[::3]
    near = (leaves['f'][:, 0] + 6) ** 2 + leaves['f'][:, 2] ** 2 < 25 ** 2
    stage.SetTimeCodesPerSecond(20)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(400)

    def build_leaves(records, time):
        f = records['f'].astype(np.float32)
        s1, s2 = records['s1'].astype(np.float32) / 255, records['s2'].astype(np.float32) / 255
        kind = records['kind']
        yaw, tilt = f[:, 4], f[:, 5]
        cy, sy, ct, st = np.cos(yaw), np.sin(yaw), np.cos(tilt), np.sin(tilt)
        direction = np.stack((st*cy, ct, st*sy), axis=1)
        perp = np.stack((ct*cy, -st, ct*sy), axis=1)
        side = np.stack((-sy, np.zeros_like(sy), cy), axis=1)
        fls = np.where(kind == 1, .3, np.where(kind == 5, 2., 1.))
        wav_scale = np.where(kind == 1, .3, np.where(kind == 3, 2.4, 1.9))
        bend = ((records['bend'].astype(np.float32)/255 - 0.3)*2
                + np.sin(time*(.8+s1)*fls + s2*40 + f[:, 7]*.25)*.1*fls)*1.7
        bend = np.where(np.abs(bend) < .06, .06, bend)
        count = len(records)
        points = np.empty((count, 14, 3), dtype=np.float32)
        for row in range(7):
            v = np.sin(row / 6 * np.pi / 2)
            sk, ck = np.sin(bend*v), np.cos(bend*v)
            phase = v*(3+5*s2) + s1*30 + time*1.1
            wav = np.sin(phase) * .12 * wav_scale
            center = f[:, :3] + f[:, 3, None] * (direction * (sk/bend)[:, None]
                                                     + perp * ((1-ck)/bend + wav*v)[:, None])
            slope = sk + wav + np.cos(phase)*.10*wav_scale*v*(3+5*s2)
            normal = perp*ck[:, None] - direction*slope[:, None]
            normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-8)
            angle = (s1-.5)*2.4*v + np.sin(time*.9+s2*20)*.25*v
            width_dir = side*np.cos(angle)[:, None] + normal*np.sin(angle)[:, None]
            normal2 = normal*np.cos(angle)[:, None] - side*np.sin(angle)[:, None]
            shape = max(np.sin(np.pi*v**.5), 0)**.32
            half_width = f[:, 6]*.5*shape
            for side_index, sign in enumerate((-1, 1)):
                ruffle = np.sin(v*10+s2*30+time*.6)*f[:, 6]*.36*sign*np.sin(np.pi*v)
                p = center + sign*width_dir*half_width[:, None] + normal2*ruffle[:, None]
                h = np.maximum(f[:, 7] + p[:, 1] - f[:, 1], 0)
                ph = f[:, 0]*.031 + f[:, 2]*.017
                amp = .024 * h**1.25
                p[:, 0] += amp*(np.sin(time*.5+ph+h*.09) + .35*np.sin(time*1.3+ph*3+h*.3))
                p[:, 2] += amp*(np.cos(time*.37+ph*1.3+h*.07) + .35*np.cos(time*1.1+ph*3+h*.23))
                points[:, row*2+side_index] = np.stack((p[:, 0], -p[:, 2], p[:, 1]+45), axis=1)
        return points.reshape(-1, 3)

    def create_leaves(records, path, animated=False):
        count = len(records)
        kind = records['kind']
        colors = np.tile(np.array([.13, .21, .05], dtype=np.float32), (count, 1))
        for typ, color in [(2, [.08, .23, .18]), (3, [.045, .055, .075]), (4, [.33, .19, .03]),
                           (5, [.70, .06, .35]), (6, [.80, .20, .20])]:
            colors[kind == typ] = color
        colors = np.repeat(colors[:, None, :], 14, axis=1).reshape(-1, 3)
        offsets = np.arange(count, dtype=np.int32)[:, None, None] * 14
        pattern = np.asarray([[2*j, 2*j+1, 2*j+2] for j in range(6)]
                             + [[2*j+1, 2*j+3, 2*j+2] for j in range(6)], dtype=np.int32)
        indices = (offsets + pattern[None, :, :]).reshape(-1, 3)
        points = build_leaves(records, 0)
        obj = mesh(stage, path, points, indices, colors, True)
        if animated:
            # Five samples/s interpolate the original W_LEAF motion in the
            # T05 area; the rest of this first world build is still static.
            for tick in range(81):
                obj.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(build_leaves(records, tick/5)), tick*4)
        return len(points)

    nstatic = create_leaves(leaves[~near], '/World/KelpStatic')
    ndynamic = create_leaves(leaves[near], '/World/KelpAnimated', animated=True)
    points = np.empty((nstatic+ndynamic, 3))
    stage.GetRootLayer().Save()
    print(f'{output}: terrain {len(vertices)} vertices, {len(faces)} triangles, kelp {len(points)} vertices')


if __name__ == '__main__':
    main()
