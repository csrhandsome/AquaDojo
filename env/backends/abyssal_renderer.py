"""Synchronous Python-controlled adapter for the original Abyssal Garden renderer."""
from __future__ import annotations

import http.server
import json
import queue
import subprocess
import tempfile
import threading
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'third_party/abyssal-garden/source'


def _replace(source, old, new):
    if old not in source:
        raise RuntimeError(f'Abyssal Garden source changed: missing {old[:60]!r}')
    return source.replace(old, new, 1)


def build_page(instance, width, height):
    objects = list(instance.objects)
    # Visual-only short pipe sections connect the pipeline task's checkpoints.
    if instance.task_id == 'T14' and not any(o.kind == 'pipe_section' for o in objects):
        from task.AquaDojo.tasks.base_task import SceneObject
        for a, b in zip([instance.start_pos] + instance.waypoints[:-1], instance.waypoints):
            a, b = np.asarray(a), np.asarray(b)
            count = max(1, int(np.ceil(np.linalg.norm(b[:2] - a[:2]) / .55)))
            for t in (np.arange(count) + .5) / count:
                pos = (a * (1-t) + b*t + [0, 0, -.8]).tolist()
                objects.append(SceneObject('pipeline', 'pipe_section', pos, .3, [110, 130, 140], False))
    names = ['quality.js', 'math.js', 'shaders.js', 'world.js', 'main.js', 'audio.js']
    parts = {name: (SOURCE / 'src' / name).read_text() for name in names}
    main = parts['main.js']
    main = _replace(main, 'let nV = 0, nI = 0;', '''const taskRock=meshChunk(1,3);
const taskBox=new Mesh(); taskBox.sweep([[-1,0,0],[1,0,0]],1.2,1.2);
const taskPipe=new Mesh(); taskPipe.tube([[-1,0,0],[1,0,0]],.28,12);
meshes.push(taskRock.build(),icosphere(3).build(),taskBox.build(),taskPipe.build());
let nV = 0, nI = 0;''')
    main = _replace(main, 'const ibSolids = buf(solidData, BU.VERTEX);', '''const ibSolids = buf(solidData, BU.VERTEX);
const taskSolid=new Float32Array(TASK.objects.flatMap(o=>[...o.pos,o.radius,...o.quat,o.mat,.2,1,0]));
const ibTask=buf(taskSolid.length ? taskSolid : new Float32Array(12),BU.VERTEX);''')
    main = _replace(main, 'function render() {',
                    'let taskHidden=-1; let cameraBasis=[0,0,-1,1,0,0,0,1,0];\nfunction render() {')
    solid_loop = 'for (let i = 0; i < 12; i++) { const g = Wd.solids.ranges[i]; if (g[1])'
    position = main.rfind(solid_loop)
    if position < 0:
        raise RuntimeError('Abyssal Garden source changed: missing solid draw loop')
    main = (main[:position] + main[position:].replace(
        solid_loop, 'for (let i = 0; i < 12; i++) { const g = Wd.solids.ranges[i]; '
                    'if (g[1] && !(taskHidden===-2 && i===11))', 1))
    main = _replace(main, "  const cp = cos(pitch), fy = sin(pitch), rx = cos(yaw), rz = sin(yaw), fx = cp * rz, fz = -cp * rx;\n  const ux = -rz * fy, uy = rz * fx - rx * fz, uz = rx * fy;", "  const [fx,fy,fz,rx,ry,rz,ux,uy,uz]=cameraBasis;")
    main = _replace(main, 'm[0] = rx * sx; m[4] = 0;', 'm[0] = rx * sx; m[4] = ry * sx;')
    main = _replace(main, 'm[12] = -(rx * cx + rz * cz) * sx;', 'm[12] = -(rx * cx + ry * cy + rz * cz) * sx;')
    main = _replace(main, 'm[36] = rx; m[37] = 0;', 'm[36] = rx; m[37] = ry;')
    main = _replace(main, '  for (let i = 0; i < NCHUNK; i++) {', '''  r.setVertexBuffer(1,ibTask);
  for(let j=0;j<TASK.objects.length;j++){if(j===taskHidden)continue;const m=meshes[TASK.objects[j].mesh];r.drawIndexed(m.ib.length,1,m.i0,m.v0,j);}
  for (let i = 0; i < NCHUNK; i++) {''')
    colors = ''
    materials = {}
    for obj in objects:
        key = (tuple(obj.color_rgb), obj.kind == 'beacon')
        if key in materials:
            continue
        i = len(materials)
        materials[key] = 7 + i
        rgb = ','.join(f'{v / 255:.4f}' for v in obj.color_rgb)
        glow = '.35' if obj.kind == 'beacon' else '.03'
        colors += f'  }} else if (mat == {7+i}) {{ alb=vec3f({rgb}); emi=alb*{glow}; gloss=.4; bump=.05;\n'
    parts['shaders.js'] = _replace(parts['shaders.js'], '  } else if (mat == 2) {',
                                   colors + '  } else if (mat == 2) {')
    if instance.turbidity > .22:
        fog_factor = 1 + (instance.turbidity - .22) * (3 / .43)
        parts['shaders.js'] = _replace(parts['shaders.js'],
            'return mix(SIG, vec3f(.034, .026, .022), z);',
            f'return mix(SIG, vec3f(.034, .026, .022), z) * {fog_factor:.4f};')
    if instance.light_intensity != 1.0:
        parts['shaders.js'] = _replace(parts['shaders.js'], '  c *= g.mis.x;',
                                       f'  c *= g.mis.x * {instance.light_intensity:.4f};')
    main = _replace(main, "resize();\naddEventListener('resize', resize);", '''resize();
if(W!==TASK.width||H!==TASK.height) throw Error(`Unexpected size ${W}x${H}`);
const captureTexture=device.createTexture({size:[W,H,1],format:FMT,usage:TU.RENDER_ATTACHMENT|TU.COPY_SRC});
const row=Math.ceil(W*4/256)*256;
const captureBuffer=device.createBuffer({size:row*H,usage:BU.COPY_DST|BU.MAP_READ});''')
    main = _replace(main, 'passPost.colorAttachments[0].view = ctx.getCurrentTexture().createView();',
                    'passPost.colorAttachments[0].view = captureTexture.createView();')
    main = _replace(main, 'r.setBindGroup(0, bgPost); r.draw(3); r.end();', '''r.setBindGroup(0, bgPost); r.draw(3); r.end();
  e.copyTextureToBuffer({texture:captureTexture},{buffer:captureBuffer,bytesPerRow:row},{width:W,height:H});''')
    main = _replace(main, 'requestAnimationFrame((t) => { F[LAST] = t; requestAnimationFrame(frame); });', '''
const taskAdapterInfo = adapter.info;
await fetch('/ready',{method:'POST',body:JSON.stringify({adapter: taskAdapterInfo ? {
  vendor:taskAdapterInfo.vendor, architecture:taskAdapterInfo.architecture, device:taskAdapterInfo.device,
  description:taskAdapterInfo.description, isFallbackAdapter:taskAdapterInfo.isFallbackAdapter
} : null})});
while(true){
 const response=await fetch('/command'); if(!response.ok) break;
 const p=await response.json(); if(p.stop) break;
 F[CX]=p.pose[0]; F[CY]=p.pose[1]; F[CZ]=p.pose[2]; cameraBasis=p.basis; F[TIME]=p.time; taskHidden=p.hidden??-1;
 render(); await captureBuffer.mapAsync(GPUMapMode.READ);
 const bytes=new Uint8Array(captureBuffer.getMappedRange()), pixels=new Uint8Array(W*H*4);
 for(let y=0;y<H;y++) pixels.set(bytes.subarray(y*row,y*row+W*4),y*W*4);
 captureBuffer.unmap();
 if(FMT.startsWith('bgra')) for(let i=0;i<pixels.length;i+=4){let x=pixels[i];pixels[i]=pixels[i+2];pixels[i+2]=x;}
 await fetch('/frame',{method:'POST',body:pixels});
}''')
    parts['main.js'] = main
    def web(pos):
        return [float(pos[0]), float(pos[2]-45), float(-pos[1])]
    mesh_for = {'rock': 26, 'beacon': 27, 'coral': 7, 'shipwreck': 11, 'container': 28,
                'pipe': 29, 'pipe_section': 29, 'pipe_joint': 28}
    task = {'objects': [{'pos': web(o.pos), 'radius': o.radius, 'mesh': mesh_for.get(o.kind, 26),
                         'quat': [0, float(np.sin(o.yaw_rad/2)), 0, float(np.cos(o.yaw_rad/2))],
                         'mat': materials[(tuple(o.color_rgb), o.kind == 'beacon')]}
                        for o in objects], 'width': width, 'height': height}
    script = 'const TASK=' + json.dumps(task) + ';\n' + '\n'.join(parts[n] for n in names)
    wrapped = "(async()=>{" + script + "})().catch(async e=>{await fetch('/error',{method:'POST',body:String(e.stack||e)});});"
    html = (SOURCE / 'template.html').read_text().replace('/*SCRIPT*/', wrapped)
    return html.replace('</head>', f'<style>#c{{width:{width}px!important;height:{height}px!important}}</style></head>')


class AbyssalRenderer:
    def __init__(self, instance, width=640, height=360, chrome='google-chrome', timeout=180):
        if width < 2 or height < 2 or width % 2 or height % 2:
            raise ValueError('Width and height must be positive even numbers')
        self.width, self.height, self.timeout = width, height, timeout
        self.camera_offset = np.asarray(getattr(instance, 'camera_offset', [.32, 0., .04]), dtype=float)
        self.camera_yaw = float(getattr(instance, 'camera_yaw', 0.))
        self.commands, self.frames = queue.Queue(), queue.Queue()
        self.ready = threading.Event()
        self.error = None
        self.adapter_info = {}
        html = build_page(instance, width, height).encode()
        owner = self
        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == '/command':
                    data = json.dumps(owner.commands.get()).encode()
                    self.send_response(200); self.end_headers(); self.wfile.write(data)
                else:
                    self.send_response(200); self.send_header('Content-Type', 'text/html'); self.end_headers(); self.wfile.write(html)
            def do_POST(self):
                data = self.rfile.read(int(self.headers.get('Content-Length', 0)))
                if self.path == '/ready':
                    owner.adapter_info = json.loads(data.decode()) if data else {}
                    owner.ready.set()
                elif self.path == '/frame': owner.frames.put(data)
                else: owner.error = data.decode(errors='replace'); owner.ready.set(); owner.frames.put(None)
                self.send_response(200); self.end_headers()
            def log_message(self, *_): pass
        self.server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True); self.thread.start()
        self.profile = tempfile.TemporaryDirectory(prefix='aquadojo-chrome-')
        cmd = [chrome, '--headless=new', '--no-sandbox', '--disable-dev-shm-usage', '--enable-unsafe-webgpu',
               '--enable-features=Vulkan', '--use-angle=vulkan', '--force-device-scale-factor=1',
               f'--window-size={width},{height}', '--user-data-dir='+self.profile.name,
               f'http://127.0.0.1:{self.server.server_port}/']
        try:
            self.proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if not self.ready.wait(timeout): raise TimeoutError('Abyssal WebGPU initialization timed out')
            if self.error: raise RuntimeError(self.error)
        except Exception:
            self.close()
            raise

    def render(self, state, time, hidden=None):
        q = np.asarray(state[3:7], dtype=float)
        q = q / np.linalg.norm(q)
        w, x, y, z = q
        rotation = np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                             [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                             [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
        pos = np.asarray(state[:3], dtype=float) + rotation @ self.camera_offset
        yaw = self.camera_yaw
        camera_rotation = rotation @ np.array([[np.cos(yaw), -np.sin(yaw), 0.],
                                                [np.sin(yaw), np.cos(yaw), 0.], [0., 0., 1.]])
        def web(vector):
            return [float(vector[0]), float(vector[2]), float(-vector[1])]
        pose = web(pos)
        pose[1] -= 45
        basis = web(camera_rotation[:, 0]) + web(-camera_rotation[:, 1]) + web(camera_rotation[:, 2])
        self.commands.put({'pose': pose, 'basis': basis, 'time': float(time), 'hidden': hidden})
        try: data = self.frames.get(timeout=self.timeout)
        except queue.Empty as exc: raise TimeoutError('Abyssal frame timed out') from exc
        if data is None: raise RuntimeError(self.error)
        if len(data) != self.width*self.height*4: raise RuntimeError('Invalid WebGPU frame size')
        return np.frombuffer(data, np.uint8).reshape(self.height,self.width,4)[:,:,:3].copy()

    def object_visible(self, state, time, object_index, full_frame, center_only=True):
        """Compare with an object-hidden render to detect visible contribution.

        The policy always receives full_frame; the second frame is only used by
        the evaluator. Bloom and tone mapping make this an approximate mask.
        """
        without = self.render(state, time, hidden=object_index)
        delta = np.max(np.abs(full_frame.astype(np.int16) - without.astype(np.int16)), axis=2)
        mask = delta >= 12
        ys, xs = np.nonzero(mask)
        if len(xs) < self.width * self.height * .003:
            return False
        return bool(not center_only or (.2*self.width <= xs.mean() <= .8*self.width
                                        and .2*self.height <= ys.mean() <= .8*self.height))

    def close(self):
        self.commands.put({'stop': True})
        if hasattr(self, 'proc'):
            self.proc.terminate()
            try: self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired: self.proc.kill(); self.proc.wait()
        self.server.shutdown(); self.server.server_close()
        self.profile.cleanup()
