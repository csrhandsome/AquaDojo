// Minimal RGBA canvas for GLTFExporter's DataTexture/roughness packing path.
import { PNG } from 'pngjs';

if (typeof globalThis.ImageData === 'undefined') {
  globalThis.ImageData = class ImageData {
    constructor(data, width, height) { this.data = data; this.width = width; this.height = height; }
  };
}
if (typeof globalThis.OffscreenCanvas === 'undefined') {
  globalThis.OffscreenCanvas = class OffscreenCanvas {
    constructor(width, height) { this.width = width; this.height = height; this.data = null; }
    getContext() {
      const canvas = this;
      const allocate = () => {
        if (!canvas.data || canvas.data.length !== canvas.width * canvas.height * 4) {
          canvas.data = new Uint8ClampedArray(canvas.width * canvas.height * 4);
        }
      };
      return {
        fillStyle: '#00ffff',
        translate() { throw new Error('Flipped texture export is not supported by the headless canvas'); },
        scale() { throw new Error('Flipped texture export is not supported by the headless canvas'); },
        fillRect() {
          allocate();
          for (let i = 0; i < canvas.data.length; i += 4) canvas.data.set([0, 255, 255, 255], i);
        },
        putImageData(image) {
          if (image.width !== canvas.width || image.height !== canvas.height) throw new Error('Canvas size mismatch');
          canvas.data = new Uint8ClampedArray(image.data);
        },
        getImageData() {
          allocate();
          return new ImageData(new Uint8ClampedArray(canvas.data), canvas.width, canvas.height);
        },
        drawImage(image) {
          const data = image.data;
          if (!data || image.width !== canvas.width || image.height !== canvas.height) {
            throw new Error('Unsupported image or texture resize');
          }
          canvas.data = new Uint8ClampedArray(data);
        },
      };
    }
    async convertToBlob({ type }) {
      if (type !== 'image/png' || !this.data) throw new Error(`Unsupported canvas export ${type}`);
      const data = PNG.sync.write({ width: this.width, height: this.height, data: Buffer.from(this.data) });
      return new Blob([data], { type });
    }
  };
}
