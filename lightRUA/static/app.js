"use strict";
const $ = (s) => document.querySelector(s),
  all = (s) => document.querySelectorAll(s);
const icons = {
  nav: "M21 3 3 11l8 2 2 8 8-18Z",
  layers: "M2 7l10-5 10 5-10 5zM2 12l10 5 10-5M2 17l10 5 10-5",
  cube:"M12 2l9 5v10l-9 5-9-5V7zM3 7l9 5 9-5M12 12v10",
  center:"M20 12a8 8 0 1 1-16 0 8 8 0 1 1 16 0M12 1v5m0 12v5M1 12h5m12 0h5m-11 0h2",
  camera:"M3 6h12v12H3zM15 10l6-4v12l-6-4",
  down:"M6 9l6 6 6-6",
  pulse:"M2 12h5l3-8 4 16 3-8h5",
  record:"M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M16 12a4 4 0 1 1-8 0 4 4 0 1 1 8 0",
  tune:"M3 6h3m5 0h10M3 12h11m5 0h2M3 18h3m5 0h10M6 4h5v4H6zM14 10h5v4h-5zM6 16h5v4H6z",
  swap:"M3 8h17l-4-4M21 16H4l4 4",
  chip:"M5 5h14v14H5zM9 9h6v6H9zM9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3",
  history: "M3 11a9 9 0 1 1 2 7 M3 5v6h6 M12 7v5l4 2",
  stop: "M5 3h14l2 2v14l-2 2H5l-2-2V5zM9 9h6v6H9z",
  map: "M3 6l6-3 6 3 6-3v15l-6 3-6-3-6 3zM9 3v15m6-12v15",
  route:
    "M7 6h9a3 3 0 0 1 0 6H8a3 3 0 0 0 0 6h9M7 6a2 2 0 1 1-4 0 2 2 0 1 1 4 0m14 12a2 2 0 1 1-4 0 2 2 0 1 1 4 0",
  pin: "M12 22S4 15 4 10a8 8 0 0 1 16 0c0 5-8 12-8 12M15 10a3 3 0 1 1-6 0 3 3 0 1 1 6 0",
  arrow: "M9 6l6 6-6 6",
  play: "M6 4l13 8-13 8z",
  fit: "M4 9V4h5m6 0h5v5M4 15v5h5m6 0h5v-5",
  info: "M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M12 11v5m0-9v.4",
};
all("[data-i]").forEach(
  (i) =>
    (i.innerHTML =
      '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="' +
      icons[i.dataset.i] +
      '"/></svg>'),
);
let errorTimer;
const tab = crypto.randomUUID().replaceAll("-", "");
const headers = {
  "X-Console": $("meta[name=console]").content,
  "X-Tab": tab,
  "Content-Type": "application/json",
};
function el(tag, text, cls = "") {
  const e = document.createElement(tag);
  e.textContent = text;
  e.className = cls;
  return e;
}
function warn(msg) {
  const b = $("#banner");
  b.hidden = !msg;
  b.textContent = msg;
  clearTimeout(errorTimer);
  errorTimer = setTimeout(() => (b.hidden = true), 5500);
}
async function api(url, body) {
  const r = await fetch("/api/" + url, {
    headers: url === "live" && currentPage !== "memory"
      ? { ...headers, "X-Live-View": "monitor" } : headers,
    method: body ? "POST" : "GET",
    body: body ? JSON.stringify(body) : undefined,
    signal: AbortSignal.timeout(["route-review","map-build"].includes(url) ? 210000 : url.startsWith("probe") ? 45000 : 4000),
  });
  if (!r.ok) {
    const err = await r.json().catch(() => ({}));
    throw Error(
      typeof err.detail === "string" ? err.detail : "连接失败，请刷新控制台",
    );
  }
  return r.json();
}

const titles = {live:"现场导航", history:"执行记录", routes:"路线回放", memory:"空间记忆",
  collect:"数据采集", control:"模拟演练", connect:"系统诊断"};
let currentPage = "live";
function page(name) {
  if (!Object.hasOwn(titles, name)) return;
  if (currentPage === "live" && name !== "live" && field.monitoring()) {
    warn("任务执行中，请在现场导航查看决策和日志。结束任务后可切换工作区。");
    return;
  }
  currentPage = name;
  for (const id of Object.keys(titles)) $("#" + id).hidden = name !== id;
  for (const b of all("[data-page]")) {
    if (b.dataset.page === name) b.setAttribute("aria-current","page");
    else b.removeAttribute("aria-current");
  }
  $("#title").textContent = titles[name];
  document.title = titles[name] + " · LightRUA";
  $("#stop").hidden = !["live","control"].includes(name);
  $("#stop span").textContent = name === "live" ? "停止任务" : "停止演练";
  $("#stop kbd").hidden = name !== "live";
  $("#stop").disabled = name === "control";
  $("main").scrollTop = 0;
  if (name === "control" || name === "connect") simulation();
  field.enter();
}
function openPane(name) {
  for (const btn of all("[data-pane]")) {
    const visible = btn.dataset.pane === name;
    $("#" + btn.dataset.pane).hidden = !visible;
    btn.setAttribute("aria-pressed",visible);
  }
}
document.addEventListener("click", e => {
  const b = e.target.closest("button");
  if (!b) return;
  const {page:name, go, pane, open} = b.dataset;
  if (name || go) page(name || go);
  if (pane || open) openPane(pane || open);
});
$(".brand").onclick = e => { e.preventDefault(); page("live"); };
function countGoal() {
  $("#goalSize").textContent = $("#goal").value.length + " / 500";
  $("#clearGoal").hidden = !$("#goal").value.length;
}
$("#goal").oninput = countGoal;
$("#clearGoal").onclick = () => { $("#goal").value = ""; countGoal(); $("#goal").focus(); };
$("#mapDetails").onclick = () => {
  const info = $("#atlasInfo");
  info.hidden = !info.hidden;
  $("#mapDetails").setAttribute("aria-expanded",!info.hidden);
};
$("#swap").onclick = () => {
  const primary = $("#viewports").classList.toggle("mapPrimary");
  $("#swap span").textContent = primary ? "放大相机" : "放大地图";
};
const divider = $("#splitter");
function resizePanel(width) {
  const clamped = Math.max(314, Math.min(width, Math.min(620, innerWidth * .48)));
  $("#live").style.setProperty("--panelWidth", clamped+"px");
  divider.setAttribute("aria-valuenow", Math.round(clamped));
}
divider.onpointerdown = e => divider.setPointerCapture(e.pointerId);
divider.onpointermove = e => {
  if (divider.hasPointerCapture(e.pointerId)) resizePanel(innerWidth-e.clientX);
};
divider.onkeydown = e => {
  if (e.key === "ArrowLeft" || e.key === "ArrowRight")
    resizePanel($("#inspector").offsetWidth + (e.key === "ArrowLeft" ? 24 : -24));
};
divider.ondblclick = () => $("#live").style.removeProperty("--panelWidth");
