"""Render an Isaac trajectory using Abyssal Garden's original WebGPU renderer.

This produces a separate reference-style video, not Isaac RTX observations.
The renderer, shader effects and world are the upstream project (MIT license);
only camera playback and the two task objects are injected at runtime.
"""
from __future__ import annotations

import argparse
import http.server
import json
import subprocess
import tempfile
import threading
from pathlib import Path

import h5py
import imageio.v2 as imageio
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'third_party/abyssal-garden/source'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trajectory', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--width', type=int, default=960)
    parser.add_argument('--height', type=int, default=540)
    parser.add_argument('--timeout', type=int, default=600)
    parser.add_argument('--chrome', default='google-chrome')
    args = parser.parse_args()
    if args.width % 64 or args.height % 2:
        parser.error('width must be a multiple of 64 and height must be even')
    with h5py.File(args.trajectory) as h:
        state = h['observations/state'][:]
        meta = json.loads(h['metadata'].attrs['environment_config'])
        if h['metadata'].attrs['scene_id'] != 'abyssal_garden_full':
            raise ValueError('Trajectory is not in the Abyssal Garden coordinate frame')
        goal = np.asarray(h['metadata'].attrs['goal_pose'], dtype=float)
        obstacle = np.asarray(meta['obstacle']['center'], dtype=float)
    q = state[:, 3:7]
    yaw = np.arctan2(2*(q[:, 0]*q[:, 3]+q[:, 1]*q[:, 2]), 1-2*(q[:, 2]**2+q[:, 3]**2))
    poses = np.column_stack((state[:, 0] + .32*np.cos(yaw), state[:, 2] + .04 - 45,
                             -(state[:, 1] + .32*np.sin(yaw)), np.pi/2-yaw)).tolist()
    task = {'poses': poses, 'rock': [float(obstacle[0]), float(obstacle[2]-45), -float(obstacle[1])],
            'goal': [float(goal[0]), float(goal[2]-45), -float(goal[1])]}
    files = ['quality.js', 'math.js', 'shaders.js', 'world.js', 'main.js', 'audio.js']
    parts = {f: (SRC / 'src' / f).read_text() for f in files}
    # The added task rock uses the original meshChunk(1,3) with exactly the
    # same non-uniform dimensions as the Isaac collector. The beacon is a sphere.
    main_js = parts['main.js']
    needle = 'const allV = new Uint8Array(nV * 16), allI = new Uint32Array(nI);'
    # Add before offset calculation so they are uploaded alongside source meshes.
    main_js = main_js.replace('let nV = 0, nI = 0;', '''
const taskRock = meshChunk(1, 3);
for (let i = 1; i < taskRock.p.length; i += 3) taskRock.p[i] *= 1.7 / 1.15;
meshes.push(taskRock.build(), icosphere(3).build());
let nV = 0, nI = 0;''')
    main_js = main_js.replace(needle, needle)
    marker = 'const ibSolids = buf(solidData, BU.VERTEX);'
    main_js = main_js.replace(marker, marker + '''
const taskSolid = new Float32Array([
 ...TASK.rock, 1.15, 0, 0, 0, 1, 1, .2, 1, 0,
 ...TASK.goal, .38, 0, 0, 0, 1, 7, .2, 1, 0,
]);
const ibTask = buf(taskSolid, BU.VERTEX);''')
    marker = '  for (let i = 0; i < NCHUNK; i++) {'
    main_js = main_js.replace(marker, '''  r.setVertexBuffer(1, ibTask);
  for (let j = 0; j < 2; j++) { const m = meshes[26+j]; r.drawIndexed(m.ib.length, 1, m.i0, m.v0, j); }
''' + marker, 1)
    # A small emissive yellow material is used only for the task beacon.
    parts['shaders.js'] = parts['shaders.js'].replace('  } else if (mat == 2) {',
        '  } else if (mat == 7) { alb = vec3f(.9,.65,.025); emi = vec3f(.4,.23,.003); gloss = .4; bump = .05;\n'
        '  } else if (mat == 2) {', 1)
    marker = 'resize();\naddEventListener(\'resize\', resize);'
    main_js = main_js.replace(marker, marker + '''
const captureTexture = device.createTexture({size:[W,H,1],format:FMT,
 usage:TU.RENDER_ATTACHMENT|TU.COPY_SRC});
const captureBuffer = device.createBuffer({size:W*H*4,usage:BU.COPY_DST|BU.MAP_READ});
let recording = false;''')
    main_js = main_js.replace('passPost.colorAttachments[0].view = ctx.getCurrentTexture().createView();',
                              'passPost.colorAttachments[0].view = (recording ? captureTexture : ctx.getCurrentTexture()).createView();')
    main_js = main_js.replace("r.setBindGroup(0, bgPost); r.draw(3); r.end();",
        "r.setBindGroup(0, bgPost); r.draw(3); r.end();\n"
        "  if (recording) e.copyTextureToBuffer({texture:captureTexture},"
        "{buffer:captureBuffer,bytesPerRow:W*4},{width:W,height:H});")
    old = 'requestAnimationFrame((t) => { F[LAST] = t; requestAnimationFrame(frame); });'
    new = '''
recording = true;
for (let i=0;i<TASK.poses.length;i++) {
 const p=TASK.poses[i]; F[CX]=p[0]; F[CY]=p[1]; F[CZ]=p[2]; F[YAW]=p[3]; F[PIT]=0; F[TIME]=i*.05;
 render(); await captureBuffer.mapAsync(GPUMapMode.READ);
 const pixels=new Uint8Array(captureBuffer.getMappedRange().slice(0)); captureBuffer.unmap();
 if (FMT.startsWith('bgra')) for(let k=0;k<pixels.length;k+=4){const r=pixels[k];pixels[k]=pixels[k+2];pixels[k+2]=r;}
 const resp=await fetch('/frame',{method:'POST',body:pixels}); if(!resp.ok) throw Error(await resp.text());
}
await fetch('/done',{method:'POST',body:JSON.stringify({width:W,height:H,frames:TASK.poses.length})});
'''
    if old not in main_js or marker not in main_js:
        raise RuntimeError('Upstream source structure changed')
    main_js = main_js.replace(old, new)
    parts['main.js'] = main_js
    script = 'const TASK = ' + json.dumps(task) + ';\n' + '\n'.join(parts[f] for f in files)
    wrapped = "(async()=>{" + script + "})().catch(async e=>{await fetch('/error',{method:'POST',body:String(e.stack)});});"
    html = (SRC / 'template.html').read_text().replace('/*SCRIPT*/', wrapped)
    html = html.replace('</head>', f'<style>#c {{width:{args.width}px !important; height:{args.height}px !important;}}</style></head>')
    event = threading.Event()
    errors = []
    frame_count = [0]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(args.output, fps=20, codec='libx264', macro_block_size=1, quality=8)

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header('Content-Type', 'text/html')
            self.end_headers()
            self.wfile.write(html.encode())

        def do_POST(self):
            data = self.rfile.read(int(self.headers['Content-Length']))
            if self.path == '/frame':
                if len(data) != args.width * args.height * 4:
                    errors.append(f'Unexpected frame size: {len(data)}')
                    event.set()
                else:
                    writer.append_data(np.frombuffer(data, np.uint8).reshape(args.height, args.width, 4)[:, :, :3])
                    frame_count[0] += 1
                    if frame_count[0] % 50 == 0:
                        print(f'RENDERED {frame_count[0]}/{len(poses)}', flush=True)
            elif self.path == '/done':
                print(data.decode(), flush=True)
                event.set()
            else:
                errors.append(data.decode(errors='replace'))
                event.set()
            self.send_response(200)
            self.end_headers()

        def log_message(self, *_):
            pass

    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    with tempfile.TemporaryDirectory(prefix='abyssal-video-') as profile:
        cmd = [args.chrome, '--headless=new', '--no-sandbox', '--disable-dev-shm-usage',
               '--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-angle=vulkan',
               '--force-device-scale-factor=1', f'--window-size={args.width},{args.height}',
               '--user-data-dir='+profile, f'http://127.0.0.1:{server.server_port}/']
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        finished = event.wait(args.timeout)
        proc.terminate()
        try:
            _, stderr = proc.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            _, stderr = proc.communicate()
    server.shutdown()
    writer.close()
    if not finished:
        raise RuntimeError('Timed out: ' + stderr.decode(errors='replace')[-3000:])
    if errors:
        raise RuntimeError(errors[0])
    if frame_count[0] != len(poses):
        raise RuntimeError(f'Expected {len(poses)} frames, got {frame_count[0]}')
    print(f'RENDER_OK {args.output} frames={frame_count[0]}', flush=True)


if __name__ == '__main__':
    main()
