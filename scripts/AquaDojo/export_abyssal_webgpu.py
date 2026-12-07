"""Extract a real Abyssal Garden density-field region via its own WebGPU shader.

Requires Chrome with WebGPU. The source and its MIT license live in
third_party/abyssal-garden; no edits to that project are made.
"""
from __future__ import annotations

import argparse
import http.server
import json
import subprocess
import tempfile
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'third_party/abyssal-garden/source/src'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--chrome', default='google-chrome')
    parser.add_argument('--timeout', type=int, default=240)
    parser.add_argument('--full', action='store_true', help='Export the complete 384 m source world and density grid')
    args = parser.parse_args()
    math = (SOURCE / 'math.js').read_text()
    shaders = (SOURCE / 'shaders.js').read_text().split('// ---------------------------------------------------------------- fullscreen helpers')[0]
    world = (SOURCE / 'world.js').read_text().split('// ---------------------------------------------------------------- terrain mesh from the density grid')[0]
    code = r'''
const nx=96, ny=48, nz=96, spacing=0.75, origin=[-36,-55,-36];
const adapter=await navigator.gpu?.requestAdapter();
if (!adapter) throw Error('No WebGPU adapter');
const device=await adapter.requestDevice();
const usage=GPUBufferUsage;
const make=(data,flags)=>{const b=device.createBuffer({size:data.byteLength,usage:flags|usage.COPY_DST});device.queue.writeBuffer(b,0,data);return b;};
const params=new ArrayBuffer(48), ui=new Uint32Array(params), fl=new Float32Array(params);
ui.set([nx,ny,nz],0);fl.set([...origin,spacing],4);ui.set([MESAS.length,ARCHES.length,HOLES.length,CLEARS.length],8);
const u=make(new Uint8Array(params),usage.UNIFORM), prim=make(primBuffer(),usage.STORAGE);
const size=nx*ny*nz*4, density=device.createBuffer({size,usage:usage.STORAGE|usage.COPY_SRC}),read=device.createBuffer({size,usage:usage.MAP_READ|usage.COPY_DST});
const shader=device.createShaderModule({code:W_DENS});
const info=await shader.getCompilationInfo();if(info.messages.some(m=>m.type==='error'))throw Error(info.messages.map(m=>m.message).join(';'));
const pipeline=device.createComputePipeline({layout:'auto',compute:{module:shader,entryPoint:'main'}});
const group=device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[{binding:0,resource:{buffer:u}},{binding:1,resource:{buffer:density}},{binding:2,resource:{buffer:prim}}]});
const enc=device.createCommandEncoder(), pass=enc.beginComputePass();pass.setPipeline(pipeline);pass.setBindGroup(0,group);pass.dispatchWorkgroups(nx/4,ny/4,nz/4);pass.end();enc.copyBufferToBuffer(density,0,read,0,size);device.queue.submit([enc.finish()]);
await read.mapAsync(GPUMapMode.READ);const d=new Float32Array(read.getMappedRange().slice(0));
const mesh=surfaceNets(d,nx,ny,nz);for(let i=0;i<mesh.pos.length;i+=3){mesh.pos[i]=origin[0]+mesh.pos[i]*spacing;mesh.pos[i+1]=origin[1]+mesh.pos[i+1]*spacing;mesh.pos[i+2]=origin[2]+mesh.pos[i+2]*spacing;}
const header=new Uint32Array([mesh.nv,mesh.ni]);
const payload=new Blob([header,mesh.pos,mesh.idx]);
await fetch('/mesh',{method:'POST',body:payload});
document.body.textContent='DONE '+mesh.nv+' '+mesh.ni;
'''
    if args.full:
        code = code.replace('nx=96, ny=48, nz=96, spacing=0.75, origin=[-36,-55,-36]',
                            'nx=512, ny=80, nz=512, spacing=0.75, origin=[-192,-56,-192]')
        code = code.replace("const mesh=surfaceNets(d,nx,ny,nz);",
                            "await fetch('/density',{method:'POST',body:d});const mesh=surfaceNets(d,nx,ny,nz);")
    html = '<html><body>RUNNING<script>(async()=>{\n' + math + '\n' + shaders + '\n' + world + '\n' + code + r'''})().catch(async e=>{document.body.textContent='ERROR '+e.stack;await fetch('/error',{method:'POST',body:String(e.stack)});});</script></body></html>'''
    event = threading.Event()
    errors = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            content = html.encode()
            self.send_response(200)
            self.send_header('Content-Type', 'text/html')
            self.end_headers()
            self.wfile.write(content)

        def do_POST(self):
            data = self.rfile.read(int(self.headers['Content-Length']))
            if self.path == '/mesh':
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_bytes(data)
                event.set()
            elif self.path == '/density':
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.with_suffix('.density').write_bytes(data)
            else:
                errors.append(data.decode(errors='replace'))
                event.set()
            self.send_response(200)
            self.end_headers()

        def log_message(self, *_):
            pass

    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    with tempfile.TemporaryDirectory(prefix='abyssal-chrome-') as profile:
        cmd = [args.chrome, '--headless=new', '--no-sandbox', '--disable-dev-shm-usage',
               '--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-angle=vulkan',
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
    if not finished:
        raise RuntimeError('WebGPU export timed out: ' + stderr.decode(errors='replace')[-4000:])
    if errors:
        raise RuntimeError(errors[0])
    print(json.dumps({'output': str(args.output), 'bytes': args.output.stat().st_size}))


if __name__ == '__main__':
    main()
