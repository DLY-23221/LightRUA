// Offline viewer. Route coordinates are metric XY, Z is up.
import * as T from "three";
import {OrbitControls} from "three/addons/controls/OrbitControls.js";
import {PLYLoader} from "three/addons/loaders/PLYLoader.js";

export function parse(buffer, transform={}) {
  const {x=0,y=0,yaw=0}=transform;
  const geo=new PLYLoader().parse(buffer);
  geo.rotateZ(yaw);
  geo.translate(x,y,0);
  return geo;
}

// The immutable scan uses packed binary XYZ float32 and RGB bytes. Avoid
// PLYLoader's per-point JS objects and compute colours once in linear space.
export function parseSurvey(buffer,count) {
  const header=new TextDecoder().decode(new Uint8Array(buffer,0,Math.min(512,buffer.byteLength)));
  const end=header.indexOf("end_header\n")+11;
  if(end<11||!header.includes("element vertex "+count+"\n")||buffer.byteLength!==end+count*15)
    throw Error("完整点云数据不匹配");
  const positions=new Float32Array(count*3),colors=new Uint16Array(count*3);
  const lookup=Uint16Array.from({length:256},(_,i)=>Math.round(T.ColorManagement.colorSpaceToWorking(new T.Color(i/255,0,0),T.SRGBColorSpace).r*65535));
  const view=new DataView(buffer);
  for(let i=0,k=end;i<count;i++,k+=15){
    const j=i*3;
    positions[j]=view.getFloat32(k,true);
    positions[j+1]=view.getFloat32(k+4,true);
    positions[j+2]=view.getFloat32(k+8,true);
    colors[j]=lookup[view.getUint8(k+12)];
    colors[j+1]=lookup[view.getUint8(k+13)];
    colors[j+2]=lookup[view.getUint8(k+14)];
  }
  const geometry=new T.BufferGeometry();
  geometry.setAttribute("position",new T.BufferAttribute(positions,3));
  geometry.setAttribute("color",new T.BufferAttribute(colors,3,true));
  geometry.userData.survey=true;
  geometry.computeBoundingSphere();
  return geometry;
}

export function createViewer(host) {
  const renderer=new T.WebGLRenderer({antialias:true,alpha:false});
  renderer.setPixelRatio(Math.min(2,window.devicePixelRatio));
  renderer.setClearColor(0x10222e);
  host.append(renderer.domElement);
  const scene=new T.Scene();
  const camera=new T.OrthographicCamera(-1,1,1,-1,.01,600);
  camera.up.set(0,0,1);
  const controls=new OrbitControls(camera,renderer.domElement);
  controls.maxPolarAngle=Math.PI*.54;
  controls.minZoom=.1;
  controls.maxZoom=28;
  function render(){
    if(!host.clientWidth)return;
    if(cloud?.geometry.userData.survey){
      cloudMaterial.size=Math.max(1.65,Math.min(10,host.clientHeight*camera.zoom/(camera.top-camera.bottom)*.05));
    }else cloudMaterial.size=3.6;
    renderer.render(scene,camera);
  }
  controls.addEventListener("change",render);
  const cloudMaterial=new T.PointsMaterial({vertexColors:true,size:3.6,sizeAttenuation:false});
  const grid=new T.GridHelper(60,60,0x43616c,0x27414b);
  grid.rotation.x=Math.PI/2;
  grid.position.z=-.95;
  grid.material.depthWrite=false;
  grid.renderOrder=-1;
  const routes=new T.Group();
  scene.add(grid,routes);
  let span=8,center=new T.Vector3(),cloud;
  let patch, survey=false;
  function observations(rows){
    if(patch){
      scene.remove(patch);
      patch.geometry.dispose();
      patch.material.dispose();
      patch=null;
    }
    if(rows.length){
      const points=new T.BufferGeometry(),pos=[],rgb=[];
      for(const [x,y,z,r,g,b] of rows){
        pos.push(x,y,z);
        rgb.push(...new T.Color(r/255,g/255,b/255).convertSRGBToLinear().toArray());
      }
      points.setAttribute("position",new T.Float32BufferAttribute(pos,3));
      points.setAttribute("color",new T.Float32BufferAttribute(rgb,3));
      patch=new T.Points(points,new T.PointsMaterial({vertexColors:true,size:2.5,sizeAttenuation:false}));
      scene.add(patch);
    }
    render();
  }
  function resize(){
    const w=host.clientWidth,h=host.clientHeight;
    if(!w||!h)return;
    const v=span*.54*Math.max(1,h/w);
    Object.assign(camera,{left:-v*w/h,right:v*w/h,top:v,bottom:-v});
    camera.updateProjectionMatrix();
    renderer.setSize(w,h);
    render();
  }
  function fit(){
    controls.target.copy(center);
    camera.position.copy(center).add((survey?new T.Vector3(-1.7,-10,15):new T.Vector3(-3,-10,7)).normalize().multiplyScalar(Math.max(24,span)));
    camera.zoom=1;
    controls.update();
    resize();
  }
  const observer=new ResizeObserver(resize);
  observer.observe(host);
  function clear(){
    for(const obj of routes.children){
      obj.geometry.dispose();
      obj.material.dispose();
    }
    routes.clear();
  }
  function update(data,geo,bounds,reset){
    if(cloud?.geometry!==geo){
      if(cloud)scene.remove(cloud);
      cloud=geo?new T.Points(geo,cloudMaterial):null;
      if(cloud)scene.add(cloud);
    }
    clear();
    if(!data){render();return;}
    const {l,r,b,t}=bounds;
    center.set((l+r)/2,(b+t)/2,.25);
    survey=!!data.scan;
    span=survey?Math.max(r-l,t-b)*1.03:Math.max(4,Math.max((r-l)*.62,(t-b)*.83)+1.7);
    grid.position.set(Math.round(center.x),Math.round(center.y),-.55);
    function path(points,color,z,dash=false){
      if(points.length<2)return;
      const shape=new T.BufferGeometry().setFromPoints(points.map(([x,y])=>new T.Vector3(x,y,z)));
      const mat=dash?new T.LineDashedMaterial({color,dashSize:.18,gapSize:.1}):new T.LineBasicMaterial({color});
      if(z>=0){mat.depthTest=false;mat.transparent=true;mat.opacity=.9;}
      const line=new T.Line(shape,mat);
      line.computeLineDistances();
      routes.add(line);
    }
    for(const p of data.paths)path(p.points,0xa2bfd4,-.18);
    path(data.track,0x22ffd2,0);
    path(data.plan,0x87aaff,.03,true);
    function dot([x,y],color,size){
      const mesh=new T.Mesh(new T.OctahedronGeometry(size),new T.MeshBasicMaterial({color,depthTest:false,transparent:true}));
      mesh.position.set(x,y,.07);
      routes.add(mesh);
    }
    data.nodes.filter(n=>!n.history).forEach(n=>dot(n.xy,0xffffff,.1));
    data.targets.forEach(t=>{
      if(t.xy)dot(t.xy,0xff9836,.13);
      else {
        const [x,y,a]=t.ray;
        path([[x,y],[x+1.25*Math.cos(a),y+1.25*Math.sin(a)]],0xff9836,.1,true);
      }
    });
    if(data.robot){
      const [x,y,a]=data.robot;
      const head=new T.Mesh(new T.ConeGeometry(.15,.48,8),new T.MeshBasicMaterial({color:0x00deff,depthTest:false,transparent:true}));
      head.position.set(x,y,.1);
      head.rotation.z=a-Math.PI/2;
      routes.add(head);
    }
    if(reset)fit();
    else render();
  }
  return {update,fit,observations};
}
