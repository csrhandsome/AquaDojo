"""Bake the original Abyssal Garden WebGPU procedural rock detail texture.

Uses the upstream WGSL unchanged, rather than a made-up substitute. Source and
MIT license: third_party/abyssal-garden/.
"""
from __future__ import annotations

import argparse
import http.server
import subprocess
import tempfile
import threading
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--chrome', default='google-chrome')
    args = parser.parse_args()
    shader_source = (ROOT / 'third_party/abyssal-garden/source/src/shaders.js').read_text()
    shader_source = (shader_source[:shader_source.index('const W_DENS')]
                     + shader_source[shader_source.index('const W_FS'):shader_source.index('const W_BLIT')])
    js = r'''
const adapter=await navigator.gpu.requestAdapter();if(!adapter)throw Error('No WebGPU adapter');
const dev=await adapter.requestDevice();const mod=dev.createShaderModule({code:W_DETAIL});
const pipe=dev.createRenderPipeline({layout:'auto',vertex:{module:mod,entryPoint:'vs'},fragment:{module:mod,entryPoint:'fs',targets:[{format:'rgba8unorm'}]}});
const tex=dev.createTexture({size:[1024,1024],format:'rgba8unorm',usage:GPUTextureUsage.RENDER_ATTACHMENT|GPUTextureUsage.COPY_SRC});
const out=dev.createBuffer({size:1024*1024*4,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
const enc=dev.createCommandEncoder(), pass=enc.beginRenderPass({colorAttachments:[{view:tex.createView(),loadOp:'clear',storeOp:'store'}]});
pass.setPipeline(pipe);pass.draw(3);pass.end();enc.copyTextureToBuffer({texture:tex},{buffer:out,bytesPerRow:4096},{width:1024,height:1024});
dev.queue.submit([enc.finish()]);await out.mapAsync(GPUMapMode.READ);
await fetch('/texture',{method:'POST',body:out.getMappedRange().slice(0)});
'''
    html = ('<html><body><script>(async()=>{' + shader_source + js
            + "})().catch(async e=>{await fetch('/error',{method:'POST',body:String(e.stack)});});</script></body></html>")
    event, errors = threading.Event(), []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(html.encode())

        def do_POST(self):
            data = self.rfile.read(int(self.headers['Content-Length']))
            if self.path == '/texture' and len(data) == 1024 * 1024 * 4:
                args.output_dir.mkdir(parents=True, exist_ok=True)
                Image.fromarray(np.frombuffer(data, np.uint8).reshape(1024, 1024, 4)).save(
                    args.output_dir / 'source_rock_detail.png')
            else:
                errors.append(data.decode(errors='replace'))
            self.send_response(200)
            self.end_headers()
            event.set()

        def log_message(self, *_):
            pass

    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    with tempfile.TemporaryDirectory(prefix='abyssal-detail-') as profile:
        cmd = [args.chrome, '--headless=new', '--no-sandbox', '--disable-dev-shm-usage',
               '--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-angle=vulkan',
               '--user-data-dir='+profile, f'http://127.0.0.1:{server.server_port}/']
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        finished = event.wait(120)
        proc.terminate()
        try:
            _, stderr = proc.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            _, stderr = proc.communicate()
    server.shutdown()
    if not finished:
        raise RuntimeError('Detail bake timed out: ' + stderr.decode(errors='replace')[-3000:])
    if errors:
        raise RuntimeError(errors[0])
    print('BAKED', args.output_dir / 'source_rock_detail.png')


if __name__ == '__main__':
    main()
