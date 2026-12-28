"use strict";
const renderPlaces = (() => {
  let graph, list, current, viewed;
  function appendPage() {
    const first = viewed;
    viewed = Math.min(first + 12, list.length);
    $("#morePlaces").hidden = viewed >= list.length;
    for (const n of list.slice(first,viewed)) {
      const card = el("div","");
      const img = el("img","");
      img.alt = "地点 " + n.id;
      card.append(img, el("span", (current === n.id ? "● " : "") + n.id + " · " + n.name));
      $("#places").append(card);
      fetch("/api/place/" + n.id, {headers})
        .then(r => r.ok ? r.blob() : null)
        .then(b => { if (b && img.isConnected) img.src = URL.createObjectURL(b); })
        .catch(() => {});
    }
  }
  $("#morePlaces").onclick = appendPage;
  return s => {
    const store = s.long_memory || {version: 0, objects: []};
    $("#memoryTitle").textContent = "场地长期记忆 · " + store.objects.length + " 个实例 · 地图修订 " + (store.map_version || 0) + " · " + (store.experience?.runs || 0) + " 次任务";
    const key = JSON.stringify([s.site, s.graph, s.current, s.passages, store.version, store.experience, store.objects.map(o => o.review_flag)]);
    if (key !== graph) {
      graph = key;
      $("#memoryItems").replaceChildren(...store.objects.map(obj => {
        const row = document.createElement("p");
        const pos = obj.position ? obj.uncertainty + " · " + obj.position.join(", ") + " m（局部坐标 " + obj.position_frame.slice(0, 7) + "）" : "尚无可靠物体坐标";
        row.textContent = obj.aliases.join(" / ") + " · 停靠点 " + obj.approach + " · 已到访 " + obj.visits + " 次 · " + pos
          + (obj.sensitivity_m ? " · 方位误差敏感度 " + obj.sensitivity_m + " m" : "")
          + (obj.review_flag ? " · 有碰撞或接管记录，停用实例引导" : "");
        row.title = obj.id + " · " + obj.last_observed;
        return row;
      }));
      list = s.graph.nodes;
      current = s.current;
      viewed = 0;
      for (const img of all("#places img")) URL.revokeObjectURL(img.src);
      $("#places").replaceChildren();
      appendPage();
      $("#links").textContent = s.graph.links.length
        ? "观察顺序  " + s.graph.links.map((x) => x.join(" → ")).join("　")
        : "尚未记录相邻地点";
      $("#routeMemory").hidden = !s.passages?.length;
      $("#passages").replaceChildren(...(s.passages || []).map(edge => {
        const p = document.createElement("p");
        p.textContent = [edge.a + " → " + edge.b,
          edge.blocked ? "最近受阻" : edge.reverse ? "双向走过" : "仅本方向走过",
          "约 " + edge.distance + " m",edge.corners.length + " 处转角",
          edge.count + " 次",edge.at].join(" · ");
        return p;
      }));
    }
  };
})();
