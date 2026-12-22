"use strict";
const refreshSpatial = (() => {
  let currentKey, request = 0, loading = false;
  let selected,building=false,available=false,lastState,mapActive=false;
  const build=$("#mapBuild"),download=$("#mapPly"),note=$("#mapNote");
  build.onclick=async()=>{
    if(!selected||building||!available||mapActive)return;
    const run=selected;
    building=true;
    build.disabled=true;
    note.textContent="正在用 CPU 重建路线 "+run.slice(0,8)+"，可继续查看回放。";
    try {
      await api("map-build",{run});
      if(selected===run){
        currentKey=null;
        resetCloud();
        await refreshSpatial(lastState,run);
      }
    }catch(err){if(selected===run)note.textContent=err.message;}
    finally{building=false;build.disabled=!available||!selected||mapActive;}
  };
  download.onclick=async()=>{
    const run=selected;
    try{
      const response=await fetch("/api/map-ply?run="+encodeURIComponent(run),{headers});
      if(!response.ok)throw Error("点云不可用");
      const blob=await response.blob();
      if(selected!==run)return;
      const link=document.createElement("a");
      link.href=URL.createObjectURL(blob);
      link.download=run+".ply";
      link.click();
      setTimeout(()=>URL.revokeObjectURL(link.href),3000);
    }catch(err){warn(err.message);}
  };
  const root=$("#spaceMap"), host=$("#space3d"), badge=$("#mapQuality");
  const map=L.map(root,{crs:L.CRS.Simple, minZoom:-2, maxZoom:10,zoomSnap:.25,
    attributionControl:false,scrollWheelZoom:false}).setView([0,0],5);
  const layers={};
  for(const name of ["环境","通行栅格","通路","轨迹与规划","地标","目标"]) layers[name]=L.layerGroup().addTo(map);
  layers.历史地标=L.layerGroup();
  L.control.layers({},layers,{position:"topright"}).addTo(map);
  L.control.scale({imperial:false}).addTo(map);
  const xy=([x,y])=>[y,x];
  const tip=([x,y,a])=>[x+1.25*Math.cos(a),y+1.25*Math.sin(a)];
  let viewer, latest, geo, key3d, cameraReset=true, bounds, fitNeeded=true, url, abort;
  let livePin;
  function grid(){
    const unit=2**map.getZoom(), size=unit*2**Math.ceil(Math.log2(44/unit));
    const p=map.latLngToContainerPoint([0,0]);
    root.style.backgroundSize=size+"px "+size+"px";
    root.style.backgroundPosition=p.x+"px "+p.y+"px";
  }
  map.on("move zoom",grid);
  root.addEventListener("pointerdown",()=>map.scrollWheelZoom.enable());
  root.addEventListener("pointerleave",()=>map.scrollWheelZoom.disable());
  function fit(){
    if(!bounds||!root.clientWidth)return;
    const {l,r,b,t}=bounds;
    map.invalidateSize({pan:false});
    map.fitBounds([[b,l],[t,r]],{padding:[32,24],maxZoom:7,animate:false});
    grid();
    fitNeeded=false;
  }
  new ResizeObserver(()=>{
    if(!root.clientWidth)return;
    map.invalidateSize({pan:false});
    if(fitNeeded)fit();
  }).observe(root);
  function render3(){
    if(host.hidden||!latest)return;
    viewer??=Room3D.createViewer(host);
    viewer.update(latest,geo,bounds,cameraReset);
    cameraReset=false;
  }
  function mode(three){
    host.hidden=!three;
    root.hidden=three;
    $("#mapFlat").setAttribute("aria-pressed",!three);
    $("#mapScene").setAttribute("aria-pressed",three);
    $("#mapHelp").textContent=three?"拖动旋转，右键平移，滚轮缩放。地面网格间隔 1 m。":"拖动平移，点选地标查看名称，点击地图后滚轮缩放。";
    if(three) {
      if(latest && latest.clouds?.length && !geo && !abort){
        key3d=null;
        setupCloud(latest,latest.clouds);
      }
      try{render3();}
      catch{mode(false);$("#mapHelp").textContent="3D 渲染不可用，请检查浏览器 WebGL 2 支持。";}
    } else if(fitNeeded)fit();
  }
  $("#mapFlat").onclick=()=>mode(false);
  $("#mapScene").onclick=()=>mode(true);
  $("#mapFit").onclick=()=>host.hidden?fit():viewer?.fit();
  const panel=$("#atlasView");
  $("#mapWide").onclick=async()=>{
    try{
      if(document.fullscreenElement)await document.exitFullscreen();
      else await panel.requestFullscreen();
    }catch{warn("浏览器不支持全屏");}
  };
  document.addEventListener("fullscreenchange",()=>{
    $("#mapWide").lastChild.textContent=document.fullscreenElement?" 退出":" 全屏";
    fitNeeded=true;
  });
  function resetCloud(){
    abort?.abort();
    abort=null;
    viewer?.update(null,null);
    geo?.dispose();
    geo=null;
    if(url)URL.revokeObjectURL(url);
    url=key3d=null;
    layers.环境.clearLayers();
    badge.hidden=true;
    cameraReset=fitNeeded=true;
  }
  let rasterURL,rasterKey;
  function drawCosts(cost){
    const key=cost?JSON.stringify([cost.bounds,cost.png]):null;
    if(key===rasterKey)return;
    layers.通行栅格.clearLayers();
    if(rasterURL)URL.revokeObjectURL(rasterURL);
    rasterURL=null;
    rasterKey=key;
    if(!cost)return;
    const bytes=Uint8Array.from(atob(cost.png.split(",")[1]),c=>c.charCodeAt(0));
    rasterURL=URL.createObjectURL(new Blob([bytes],{type:"image/png"}));
    L.imageOverlay(rasterURL,cost.bounds.map(xy),{className:"route-costmap",interactive:false}).addTo(layers.通行栅格);
  }
  function clear(message) {
    drawCosts(null);
    resetCloud();
    selected=latest=bounds=null;
    livePin?.remove();
    for(const group of Object.values(layers))group.clearLayers();
    download.hidden=true;
    build.disabled=true;
    note.textContent="";
    $("#spaceInfo").replaceChildren();
    $("#spaceStatus").textContent=message;
    $("#spaceCaption").textContent="";
    $("#spaceEmpty").hidden=false;
  }
  function extent(points){
    const e={l:Infinity,r:-Infinity,b:Infinity,t:-Infinity};
    for(const [x,y] of points){
      e.l=Math.min(e.l,x);e.r=Math.max(e.r,x);
      e.b=Math.min(e.b,y);e.t=Math.max(e.t,y);
    }
    return e;
  }
  function line(group,points,color,weight,dashArray){
    if(points.length>1)L.polyline(points.map(xy),{color,weight,dashArray,interactive:false}).addTo(group);
  }
  function marker(group,point,text,style,title,size=24){
    const icon=L.divIcon({className:"atlasMarker "+style,html:style==="atlasStart"?"起":String(Number(text)),iconSize:[size,size]});
    const label=document.createElement("span");
    label.textContent=title;
    return L.marker(xy(point),{icon,title}).bindTooltip(label,{direction:"auto"}).addTo(group);
  }
  // Render observed surfaces once per model. Empty pixels stay transparent.
  function project(points,box,done){
    const {l,r,b,t}=box, scale=Math.min(120,1800/Math.max(.1,r-l,t-b));
    const canvas=document.createElement("canvas");
    canvas.width=Math.ceil((r-l)*scale);
    canvas.height=Math.ceil((t-b)*scale);
    const ctx=canvas.getContext("2d");
    const p=points.attributes.position,c=points.attributes.color;
    const size=Math.max(1,.056*scale);
    const paint=[];
    for(const floor of [true,false]){
      for(let i=0;i<p.count;i++){
        const z=p.getZ(i);
        if(z>1.45||z<-.95||floor!==(z<-.35))continue;
        const x=(p.getX(i)-l)*scale,y=(t-p.getY(i))*scale;
        const light=c?Math.sqrt(Math.max(0,c.getX(i)*.3+c.getY(i)*.59+c.getZ(i)*.11)):.55;
        const v=Math.round(65*light);
        const k=v+(floor?100:0);
        paint[k]??=floor?"rgba("+(153+v)+","+(167+v)+","+(175+v)+",.55)":
          "rgba("+(24+v)+","+(50+v)+","+(68+v)+",.36)";
        ctx.fillStyle=paint[k];
        ctx.fillRect(x-size/2,y-size/2,size,size);
      }
    }
    canvas.toBlob(done);
  }
  function status(text){badge.textContent=text;badge.hidden=false;}
  function setupCloud(data,clouds){
    const source=clouds.find(c=>c.info.environment&&(c.run===data.run||c.transform))||clouds.find(c=>c.run===data.run||c.transform);
    const key=JSON.stringify([data.site,data.run,source?.run,source?.info,source?.transform]);
    if(key===key3d)return;
    resetCloud();
    key3d=key;
    const group=layers.环境;
    for(const cloud of clouds){
      const path=L.polyline(cloud.points.map(([x,y])=>[[y,x],[y,x+.006]]),{weight:3,
        color:"#466079",opacity:.45,interactive:false,smoothFactor:0}).addTo(group);
      path.getElement()?.setAttribute("data-cloud",cloud.run);
    }
    if(!source){status(clouds.length?"仅显示已配准的平面投影":"仅路线 · 暂无点云");return;}
    const dense=source.info.environment;
    status(dense?"加载环境中":"稀疏特征");
    if(!dense && host.hidden)return;
    abort=new AbortController();
    const signal=abort.signal;
    fetch("/api/map-ply?run="+encodeURIComponent(source.run),{headers,signal}).then(async response=>{
      if(!response.ok)throw Error();
      const raw=await response.arrayBuffer();
      if(signal.aborted)return;
      geo=Room3D.parse(raw,source.transform);
      status((source.run===data.run?"":"历史对齐 · ")+(dense?(dense.fusion?"彩色环境 · 多视角过滤":"彩色环境 · 旧版待重建"):"稀疏特征")+" · "+geo.attributes.position.count.toLocaleString()+" 点");
      if(dense){
        geo.computeBoundingBox();
        const {min,max}=geo.boundingBox;
        const box={l:min.x-.1,r:max.x+.1,b:min.y-.1,t:max.y+.1};
        project(geo,box,blob=>{
          if(!blob||signal.aborted)return;
          url=URL.createObjectURL(blob);
          group.clearLayers();
          L.imageOverlay(url,[[box.b,box.l],[box.t,box.r]],{className:"surface"}).addTo(group);
        });
        bounds=extent([[box.l,box.b],[box.r,box.t],[bounds.l,bounds.b],[bounds.r,bounds.t]]);
        fitNeeded=cameraReset=true;
        fit();
      }
      render3();
    }).catch(()=>{if(!signal.aborted)status("点云未加载 · 仅显示路线与投影");});
  }
  function draw(data) {
    const {robot,targets,paths,track,plan,nodes,active}=data;
    mapActive=!!active;
    $("#mapWide").disabled=!!active||!!lastState?.active;
    selected=data.run;
    const clouds=data.clouds||[];
    const own=clouds.find(c=>c.run===data.run);
    download.hidden=!own;
    if(!building||own)note.textContent=own?[
      "COLMAP"+(own.info.components?" · "+own.info.components+" 段":"")+" · 配准 "+own.info.registered+"/"+own.info.frames+" 帧",own.info.stable+" 个稳定特征",
      "里程拟合中位误差 "+own.info.median_m+" m",own.info.environment?
      "深度融合 "+own.info.environment.views+" 个视角"+(own.info.environment.fusion?"，剔除深度冲突 "+own.info.environment.contradicted.toLocaleString()+" 点":"，旧版待重建"):(own.info.environment_error||"历史稀疏图，可重新建图")
    ].join(" · "):"任务结束后，可选择一条路线生成环境点云。";
    build.disabled=building||!available||!selected||mapActive;
    const points=[...track,...plan,...paths.flatMap(e=>e.points),...nodes.map(n=>n.xy)];
    if(robot)points.push(robot);
    for(const t of targets)points.push(t.ray,t.xy||tip(t.ray));
    if(!points.length)return clear("暂无定位");
    latest=data;
    bounds=extent(points);
    $("#spaceEmpty").hidden=true;
    setupCloud(data,clouds);
    drawCosts(data.costmap);
    if(geo?.boundingBox && (clouds.some(c=>c.info.environment))){
      const {min,max}=geo.boundingBox;
      bounds=extent([...points,[min.x,min.y],[max.x,max.y]]);
    }
    if(fitNeeded)fit();
    else if(robot&&!root.hidden && !map.getBounds().pad(-.06).contains(xy(robot))){
      map.panTo(xy(robot),{animate:false});
    }
    for(const name of ["通路","轨迹与规划","地标","目标","历史地标"])layers[name].clearLayers();
    livePin?.remove();
    for(const e of paths)line(layers.通路,e.points,"#abbec7",10);
    const group=layers.轨迹与规划;
    line(group,track,"white",6);
    line(group,track,"#008776",3);
    line(group,plan,"#3856d8",4,"9 7");
    for(const n of nodes){
      if(track.length&&Math.hypot(n.xy[0]-track[0][0],n.xy[1]-track[0][1])<.15)continue;
      const pin=marker(n.history?layers.历史地标:layers.地标,n.xy,n.id,"",n.name);
      if(!n.history && nodes.length<=7 && n.name && !data.active){
        const name=document.createElement("span");
        name.textContent=n.name.split(/[，。]/)[0].replace(/^(走到|去往|前往|到达)/,"").replace(/(跟前|附近)$/,"").slice(0,12)||"#"+n.id;
        const below=targets.some(t=>{
          const [x,y]=t.xy||tip(t.ray);
          return Math.abs(x-n.xy[0])<1.55 && y<n.xy[1]-.35 && y>n.xy[1]-2.5;
        });
        pin.bindTooltip(name,{permanent:true,direction:below?"left":"bottom",offset:below?[-16,0]:[0,15],className:"mapLabel"});
      }
    }
    if(track.length){
      marker(layers.地标,track[0],0,"atlasStart","本次起点",26);
      if(!robot)L.circleMarker(xy(track.at(-1)),{radius:5,color:"white",weight:2,fillColor:"#17364e",fillOpacity:1})
        .bindTooltip("末次记录").addTo(group);
    }
    const info=$("#spaceInfo");
    info.replaceChildren();
    targets.forEach((t,i)=>{
      const point=t.xy||tip(t.ray);
      if(!t.xy)line(layers.目标,[t.ray,point],"#c16416",2,"4 6");
      const dot=marker(layers.目标,point,i+1,"atlasTarget"+(t.xy?"":" atlasRay"),t.goal,21);
      dot.setOpacity(t.history ? .73 : 1);
      dot.getElement()?.setAttribute("data-target",i+1);
      const row=document.createElement("div");
      row.textContent=(i+1)+" · "+t.goal+"　"+(t.history?"历史 · ":"")+(t.xy?
        "位置估计 · "+t.inliers+"/"+t.count+" 处支持":"仅方向 · "+t.count+" 处目击");
      info.append(row);
    });
    if(robot){
      const arrow=document.createElement("span");
      arrow.className="atlasRobot";
      arrow.dataset.robot="live";
      arrow.style.transform="rotate("+(-robot[2])+"rad)";
      livePin=L.marker(xy(robot),{icon:L.divIcon({html:arrow,className:"robotPin",iconSize:[29,29]}),zIndexOffset:500}).addTo(map);
    }
    $("#spaceStatus").textContent=robot?"实时 · 朝向 "+Math.round(robot[2]*180/Math.PI)+"°":active?"等待新里程":"历史 · "+data.run.slice(0,8);
    $("#spaceCaption").textContent=[data.site,"已对齐 "+data.aligned+" 条历史路线",paths.length+" 条通路",data.plan_kind,
      data.costmap?(active?"规划栅格":"历史栅格预览，未授权通行")+" "+Math.round(data.costmap.resolution*100)+" cm · 绿为实走，青为估计地面，橙红为障碍或临时排除区":"",
      data.itinerary?.length?"途经 "+data.itinerary.join(" → "):""].filter(Boolean).join(" · ");
    if(!host.hidden)mode(true);
  }
  return async (state,run)=>{
    lastState=state;
    $("#mapWide").disabled=!!state.active||mapActive;
    if(state.active && document.fullscreenElement===panel)document.exitFullscreen().catch(()=>{});
    available=!state.active&&!state.readonly;
    build.disabled=building||!available||!selected||mapActive;
    if(state.active)run="";
    const key=JSON.stringify([state.site,state.version,state.route_key,run,state.active]);
    if(key===currentKey && (!state.active || loading))return;
    if(key!==currentKey && (!latest||latest.site!==state.site||(!state.active&&run&&run!==selected)))clear("加载中");
    currentKey=key;
    const id=++request;
    loading=true;
    try{
      const data=await api("spatial"+(run?"?run="+encodeURIComponent(run):""));
      if(id===request && data.site===state.site)draw(data);
    }catch{
      if(id===request){clear("地图暂不可用");currentKey=null;}
    }finally{if(id===request)loading=false;}
  };
})();
