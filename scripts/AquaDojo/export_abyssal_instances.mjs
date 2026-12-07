// Run the upstream world layout against the exported original density grid.
// Noniv/abyssal-garden, MIT: third_party/abyssal-garden/LICENSE.
import fs from 'node:fs';
import vm from 'node:vm';
const src = 'third_party/abyssal-garden/source/src/';
const math = fs.readFileSync(src + 'math.js', 'utf8');
const world = fs.readFileSync(src + 'world.js', 'utf8');
const main = fs.readFileSync(src + 'main.js', 'utf8');
const flight = main.slice(main.indexOf('const POSES = ['), main.indexOf("await say('Growing kelp"));
const raw = fs.readFileSync('assets/scenes/abyssal_garden/full_terrain.density');
const density = new Float32Array(raw.buffer, raw.byteOffset, raw.byteLength / 4);
const ctx = vm.createContext({density, console, fs});
vm.runInContext(math + '\n' + world + '\n' + flight + `
const LV=0, THIN=1;
console.log('Building upstream terrain layout...');
const terrain=buildTerrain(density);
console.log('Building original plants and objects...');
const worldData=makeWorld(density,terrain,flyPts,POSES);
const out='assets/scenes/abyssal_garden/';
fs.writeFileSync(out+'leaves_big.bin',new Uint8Array(worldData.big.buf));
fs.writeFileSync(out+'leaves_small.bin',new Uint8Array(worldData.small.buf));
fs.writeFileSync(out+'upstream_instances.json',JSON.stringify({
 chunks:worldData.chunks.map(c=>Array.from(c.data)),
 props:worldData.props.map(c=>Array.from(c.data)),
 solids:Array.from(worldData.solids.data), ranges:worldData.solids.ranges
}));
console.log('Leaves:',worldData.big.n,worldData.small.n,'chunks:',worldData.chunks.map(c=>c.n));
`,ctx);
