// Execute the upstream procedural mesh builders without modifying their source.
// Source: Noniv/abyssal-garden, MIT license in third_party/abyssal-garden/LICENSE.
import fs from 'node:fs';
import vm from 'node:vm';
const root = 'third_party/abyssal-garden/source/src/';
const src = fs.readFileSync(root+'math.js','utf8') + '\n' + fs.readFileSync(root+'world.js','utf8');
const context = vm.createContext({});
const data = vm.runInContext(src + `\nconst LV=0; const fluke=meshFluke(); const fp=new Float32Array(fluke.vb); const flukePoints=[]; for(let j=0;j<fp.length;j+=4) flukePoints.push(fp[j],fp[j+1],fp[j+2]); JSON.stringify({rock:meshChunk(1,3), rock2:meshChunk(7,3), coral:meshCoral(0), fan:meshCoral(1), ship:meshShip(), tubes:meshTubes(), fluke:{p:flukePoints,i:Array.from(fluke.ib)}});`, context);
fs.writeFileSync('assets/scenes/abyssal_garden/source_meshes.json', data);
console.log('Exported source procedural meshes');
