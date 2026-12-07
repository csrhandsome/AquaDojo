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


def build_page(rock, goal, width, height):
    names = ['quality.js', 'math.js', 'shaders.js', 'world.js', 'main.js', 'audio.js']
    parts = {name: (SOURCE / 'src' / name).read_text() for name in names}
    main = parts['main.js']
    main = _replace(main, 'let nV = 0, nI = 0;', '''const taskRock=meshChunk(1,3); meshes.push(taskRock.build(),icosphere(3).build());
let nV = 0, nI = 0;''')
    main = _replace(main, 'const ibSolids = buf(solidData, BU.VERTEX);', '''const ibSolids = buf(solidData, BU.VERTEX);
const taskSolid=new Float32Array([...TASK.rock, TASK.radius, 0,0,0,1,1,.2,1,0,
 ...TASK.goal,.35,0,0,0,1,7,.2,1,0]); const ibTask=buf(taskSolid,BU.VERTEX);''')
    main = _replace(main, 'function render() {', 'let cameraBasis=[0,0,-1,1,0,0,0,1,0];\nfunction render() {')
    main = _replace(main, "  const cp = cos(pitch), fy = sin(pitch), rx = cos(yaw), rz = sin(yaw), fx = cp * rz, fz = -cp * rx;\n  const ux = -rz * fy, uy = rz * fx - rx * fz, uz = rx * fy;", "  const [fx,fy,fz,rx,ry,rz,ux,uy,uz]=cameraBasis;")
    main = _replace(main, 'm[0] = rx * sx; m[4] = 0;', 'm[0] = rx * sx; m[4] = ry * sx;')
    main = _replace(main, 'm[12] = -(rx * cx + rz * cz) * sx;', 'm[12] = -(rx * cx + ry * cy + rz * cz) * sx;')
    main = _replace(main, 'm[36] = rx; m[37] = 0;', 'm[36] = rx; m[37] = ry;')
    main = _replace(main, '  for (let i = 0; i < NCHUNK; i++) {', '''  r.setVertexBuffer(1,ibTask);
  for(let j=0;j<2;j++){const m=meshes[26+j];r.drawIndexed(m.ib.length,1,m.i0,m.v0,j);}
  for (let i = 0; i < NCHUNK; i++) {''')
    parts['shaders.js'] = _replace(parts['shaders.js'], '  } else if (mat == 2) {',
        '  } else if (mat == 7) { alb=vec3f(.9,.65,.025); emi=vec3f(.4,.23,.003); gloss=.4; bump=.05;\n  } else if (mat == 2) {')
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
await fetch('/ready',{method:'POST'});
while(true){
 const response=await fetch('/command'); if(!response.ok) break;
 const p=await response.json(); if(p.stop) break;
 F[CX]=p.pose[0]; F[CY]=p.pose[1]; F[CZ]=p.pose[2]; cameraBasis=p.basis; F[TIME]=p.time;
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
    task = {'rock': web(rock.pos), 'radius': rock.radius, 'goal': web(goal), 'width': width, 'height': height}
    script = 'const TASK=' + json.dumps(task) + ';\n' + '\n'.join(parts[n] for n in names)
    wrapped = "(async()=>{" + script + "})().catch(async e=>{await fetch('/error',{method:'POST',body:String(e.stack||e)});});"
    html = (SOURCE / 'template.html').read_text().replace('/*SCRIPT*/', wrapped)
    return html.replace('</head>', f'<style>#c{{width:{width}px!important;height:{height}px!important}}</style></head>')


class AbyssalRenderer:
    def __init__(self, instance, width=640, height=360, chrome='google-chrome', timeout=180):
        if width < 2 or height < 2 or width % 2 or height % 2:
            raise ValueError('Width and height must be positive even numbers')
        rocks = [o for o in instance.objects if o.collidable]
        if len(rocks) != 1:
            raise ValueError('Abyssal renderer currently supports one task rock')
        self.width, self.height, self.timeout = width, height, timeout
        self.commands, self.frames = queue.Queue(), queue.Queue()
        self.ready = threading.Event()
        self.error = None
        html = build_page(rocks[0], instance.goal_pos, width, height).encode()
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
                if self.path == '/ready': owner.ready.set()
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

    def render(self, state, time):
        q = np.asarray(state[3:7], dtype=float)
        q = q / np.linalg.norm(q)
        w, x, y, z = q
        rotation = np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                             [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                             [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
        pos = np.asarray(state[:3], dtype=float) + rotation @ np.array([.32, 0., .04])
        def web(vector):
            return [float(vector[0]), float(vector[2]), float(-vector[1])]
        pose = web(pos)
        pose[1] -= 45
        basis = web(rotation[:, 0]) + web(-rotation[:, 1]) + web(rotation[:, 2])
        self.commands.put({'pose': pose, 'basis': basis, 'time': float(time)})
        try: data = self.frames.get(timeout=self.timeout)
        except queue.Empty as exc: raise TimeoutError('Abyssal frame timed out') from exc
        if data is None: raise RuntimeError(self.error)
        if len(data) != self.width*self.height*4: raise RuntimeError('Invalid WebGPU frame size')
        return np.frombuffer(data, np.uint8).reshape(self.height,self.width,4)[:,:,:3].copy()

    def close(self):
        self.commands.put({'stop': True})
        if hasattr(self, 'proc'):
            self.proc.terminate()
            try: self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired: self.proc.kill(); self.proc.wait()
        self.server.shutdown(); self.server.server_close()
        self.profile.cleanup()
