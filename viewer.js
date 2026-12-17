import * as T from 'three';
import {OrbitControls} from './vendor/OrbitControls.js';

const ui = Object.fromEntries([...document.querySelectorAll('[id]')].map(el => [el.id, el]));
const canvas = document.querySelector('canvas');
const scene = new T.Scene(), camera = new T.PerspectiveCamera(36, 1, .01, 150);
camera.up.set(0,0,1);
const renderer = new T.WebGLRenderer({canvas, antialias:true});
renderer.setPixelRatio(Math.min(devicePixelRatio,2));
renderer.setClearColor(0x10151c);
const controls = new OrbitControls(camera,canvas);
controls.maxPolarAngle = Math.PI*.52;
controls.minDistance = .08;
controls.maxDistance = 40;
new ResizeObserver(() => {
    const {clientWidth:w, clientHeight:h} = canvas;
    renderer.setSize(w,h,false);
    camera.aspect = w / Math.max(h,1);
    camera.updateProjectionMatrix();
}).observe(canvas);
const grid = new T.GridHelper(100,200,0x526979,0x293743);
grid.rotation.x = Math.PI/2;
scene.add(grid);
const key = new T.DirectionalLight(0xfff4e4,2.4);
key.position.set(4,-3,6);
scene.add(key,new T.HemisphereLight(0xeaf6ff,0x708090,1.8));
const {sources,bodies} = await (await fetch('/sources')).json();
const datasets = new Map();
const labels = new Map([['Embody3d_part','Embody3D'],['amassx','AMASS-X']]);
sources.forEach((path,id) => {
    const [directory,file] = path.split('/');
    if(!datasets.has(directory)){
        datasets.set(directory,[]);
        ui.dataset.add(new Option(labels.get(directory) ?? directory,directory));
    }
    const part = file.replace(/\.pt$/i,'')
        .replace(/^embody3d_(\d+)$/i,'Part $1')
        .replace(/^amass_smplx_/i,'')
        .replace(/^sub(\d+)$/i,'Subject $1')
        .replaceAll('_',' ');
    datasets.get(directory).push({id,file,part:part[0].toUpperCase()+part.slice(1)});
});
function changeDataset(){
    const parts = datasets.get(ui.dataset.value) ?? [];
    parts.sort((a,b) => a.part.localeCompare(b.part,'en',{numeric:true}));
    ui.source.replaceChildren(...parts.map(({id,file,part}) => {
        const option = new Option(part,id);
        option.title = file;
        return option;
    }));
    ui.source.disabled = !parts.length;
    changeSource();
}
let clips = [];

const up = new T.Vector3(0,1,0);
const numbers = s => s.split(' ').map(Number);
const rig = bodies.map(({geoms,parent},i) => {
    const group = new T.Group();
    const color = i===16 || i===2 ? 0x48dabc : i===35 || i===6 ? 0xff9966 : 0xd4e2f3;
    const material = new T.MeshStandardMaterial({color,roughness:.55});
    for(const g of geoms){
        const size = numbers(g.size);
        let mesh;
        if(g.type==='box'){
            mesh = new T.Mesh(new T.BoxGeometry(...size.map(v=>2*v)),material);
            mesh.position.fromArray(numbers(g.pos));
            const [w,x,y,z] = numbers(g.quat || '1 0 0 0');
            mesh.quaternion.set(x,y,z,w).normalize();
        } else {
            const pts = numbers(g.fromto);
            const a = new T.Vector3().fromArray(pts), b = new T.Vector3().fromArray(pts,3);
            mesh = new T.Mesh(new T.CapsuleGeometry(size[0],a.distanceTo(b),8,20),material);
            mesh.position.lerpVectors(a,b,.5);
            mesh.quaternion.setFromUnitVectors(up,b.sub(a).normalize());
        }
        group.add(mesh);
    }
    const finger = (i>=18 && i<=32) || i>=37;
    const dot = new T.Mesh(new T.SphereGeometry(finger?.006:.021),new T.MeshBasicMaterial({color:0x65e1c2}));
    const bone = new T.Mesh(new T.CylinderGeometry(1,1,1,10),material);
    scene.add(group,dot,bone);
    return {group,dot,bone,parent,r: finger?.003:.009};
});
const prop = new T.Mesh(new T.BufferGeometry(), new T.MeshStandardMaterial({
    color:0xe8ad55, roughness:.72, side:T.DoubleSide
}));
prop.visible = false;
scene.add(prop);
const meshes = new Map();
async function geometryFor(source,i,name){
    if(!name) return null;
    const key = source+':'+name;
    if(meshes.has(key)) return meshes.get(key);
    const response = await fetch('/mesh/'+i+'?source='+source);
    if(!response.ok) throw Error('Cannot load mesh for '+name);
    const positions = new Float32Array(await response.arrayBuffer());
    const geometry = new T.BufferGeometry();
    geometry.setAttribute('position',new T.BufferAttribute(positions,3));
    geometry.computeVertexNormals();
    meshes.set(key,geometry);
    if(meshes.size>4){
        const oldest = meshes.keys().next().value;
        meshes.get(oldest).dispose();
        meshes.delete(oldest);
    }
    return geometry;
}
let stride, pose, clip, cursor=0, playing=false, request=0;
const root = new T.Vector3(), delta = new T.Vector3();
function reset(){
    controls.target.copy(root);
    camera.position.copy(root).add(new T.Vector3(2.85,-1.85,.72));
    controls.update();
}
ui.reset.onclick = reset;
function play(value){
    playing = value && !!pose;
    ui.play.textContent = playing ? 'Pause' : 'Play';
}
async function load(i){
    const token = ++request;
    play(false);
    pose = null;
    prop.visible = false;
    ui.info.textContent = 'Loading motion…';
    ui.clips.selectedIndex = i;
    ui.clips.title = clips[i].name;
    try {
        const source = ui.source.value;
        const [response,geometry] = await Promise.all([
            fetch('/clip/'+i+'?source='+source),
            geometryFor(source,i,clips[i].object)
        ]);
        if(!response.ok) throw Error((await response.json()).detail);
        const buffer = await response.arrayBuffer();
        if(token!==request) return;
        clip = clips[i];
        stride = (rig.length + (geometry ? 1 : 0))*7;
        if(buffer.byteLength!==clip.frames*stride*4) throw Error('Invalid motion');
        if(geometry){
            prop.geometry = geometry;
            prop.visible = true;
        }
        pose = new Float32Array(buffer);
        cursor = 0;
        ui.seek.max = clip.frames-1;
        ui.info.textContent = clips.length+' motions   ·   '+Math.round(1/clip.dt)+' fps'+(clip.hands==null?'':clip.hands?'   ·   Hands tracked':'   ·   Hands unavailable');
        if(clip.object) ui.info.textContent += '   ·   '+clip.object;
        root.set(pose[0],pose[1],.87);
        reset();
        play(true);
    } catch(e){ if(token===request) ui.info.textContent = e.message; }
}
ui.clips.onchange = () => load(ui.clips.selectedIndex);
ui.prev.onclick = () => load((ui.clips.selectedIndex+clips.length-1)%clips.length);
ui.next.onclick = () => load((ui.clips.selectedIndex+1)%clips.length);
ui.play.onclick = () => play(!playing);
function seek(i){
    if(!pose) return;
    play(false);
    cursor = Math.max(0,Math.min(i,clip.frames-1));
}
ui.seek.oninput = () => seek(+ui.seek.value);
ui.back.onclick = () => seek(Math.floor(cursor)-1);
ui.forward.onclick = () => seek(Math.floor(cursor)+1);
window.onkeydown = e => {
    if(e.target.matches('select,input,button') || e.altKey || e.metaKey || e.ctrlKey) return;
    const action = {Space:ui.play,ArrowLeft:ui.back,ArrowRight:ui.forward}[e.code];
    if(action){ e.preventDefault(); action.click(); }
};
ui.follow.onchange = () => { if(ui.follow.checked) reset(); };
let last = performance.now();
function draw(now){
    const elapsed = (now-last)/1000;
    last = now;
    if(pose){
        if(playing) cursor = (cursor+elapsed*parseFloat(ui.rate.value)/clip.dt)%clip.frames;
        const frame = Math.floor(cursor), start = frame*stride;
        if(prop.visible){
            const offset = start+rig.length*7;
            prop.position.fromArray(pose,offset);
            prop.quaternion.fromArray(pose,offset+3).normalize();
        }
        delta.set(pose[start],pose[start+1],.87).sub(root);
        root.add(delta);
        if(ui.follow.checked){
            controls.target.add(delta);
            camera.position.add(delta);
        }
        const skeleton = ui.mode.selectedIndex===1;
        rig.forEach(({group,dot,bone,parent,r},i) => {
            const offset = start+7*i;
            group.position.fromArray(pose,offset);
            group.quaternion.fromArray(pose,offset+3).normalize();
            group.visible = !skeleton;
            dot.visible = skeleton;
            bone.visible = skeleton && parent>=0;
            if(!skeleton) return;
            dot.position.copy(group.position);
            if(parent<0) return;
            const a = rig[parent].group.position, b = group.position;
            bone.position.lerpVectors(a,b,.5);
            bone.scale.set(r,a.distanceTo(b),r);
            bone.quaternion.setFromUnitVectors(up,delta.subVectors(b,a).normalize());
        });
        ui.seek.value = frame;
        ui.time.textContent = (frame*clip.dt).toFixed(2)+' / '+((clip.frames-1)*clip.dt).toFixed(2)+' s';
        ui.frame.textContent = (frame+1)+' / '+clip.frames;
    }
    controls.update();
    renderer.render(scene,camera);
    requestAnimationFrame(draw);
}
requestAnimationFrame(draw);
async function changeSource(){
    const token = ++request;
    play(false);
    pose = null;
    prop.visible = false;
    ui.clips.replaceChildren();
    const controls = [ui.clips,ui.prev,ui.next];
    controls.forEach(el => el.disabled = true);
    ui.info.textContent = 'Loading dataset…';
    if(!sources.length){
        ui.info.textContent = 'No .pt files found. Check MOTION_DIRS.';
        return;
    }
    try {
        const response = await fetch('/catalog?source='+ui.source.value);
        if(!response.ok) throw Error((await response.json()).detail);
        const catalog = await response.json();
        if(token!==request) return;
        clips = catalog.clips;
        if(!clips.length) throw Error('Empty dataset');
        const options = document.createDocumentFragment();
        clips.forEach(({name},i) => {
            const shortName = name.split('/').pop().replace(/\.motion$/, '');
            const option = new Option('#'+i+'  ·  '+shortName,i);
            option.title = name;
            options.append(option);
        });
        ui.clips.replaceChildren(options);
        controls.forEach(el => el.disabled = false);
        load(0);
    } catch(e){ if(token===request) ui.info.textContent = e.message; }
}
ui.dataset.onchange = changeDataset;
ui.source.onchange = changeSource;
changeDataset();
