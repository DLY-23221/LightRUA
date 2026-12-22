"use strict";
const $ = (s) => document.querySelector(s),
  all = (s) => document.querySelectorAll(s);
const icons = {
  panel: "M3 3h18v18H3z M3 10h18M10 10v11",
  history: "M3 11a9 9 0 1 1 2 7 M3 5v6h6 M12 7v5l4 2",
  plug: "M8 3v6m8-6v6M5 9h14v4a7 7 0 0 1-14 0zM12 20v2",
  stop: "M5 3h14l2 2v14l-2 2H5l-2-2V5zM9 9h6v6H9z",
  map: "M3 6l6-3 6 3 6-3v15l-6 3-6-3-6 3zM9 3v15m6-12v15",
  logs: "M4 5l6 6-6 6m8 1h8",
  send: "M21 3L3 11l8 2 2 8zM11 13L21 3",
  route:
    "M7 6h9a3 3 0 0 1 0 6H8a3 3 0 0 0 0 6h9M7 6a2 2 0 1 1-4 0 2 2 0 1 1 4 0m14 12a2 2 0 1 1-4 0 2 2 0 1 1 4 0",
  pin: "M12 22S4 15 4 10a8 8 0 0 1 16 0c0 5-8 12-8 12M15 10a3 3 0 1 1-6 0 3 3 0 1 1 6 0",
  user: "M16 8a4 4 0 1 1-8 0 4 4 0 1 1 8 0M4 21a8 7 0 0 1 16 0",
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
const ns = "http://www.w3.org/2000/svg";
for (const x of [313, 380, 447])
  for (const y of [68, 144]) {
    const item = document.createElementNS(ns, "use");
    item.setAttribute("href", "#desk");
    item.setAttribute("x", x);
    item.setAttribute("y", y);
    $("#furniture").append(item);
  }
const tab = crypto.randomUUID().replaceAll("-", "");
const headers = {
  "X-Console": $("meta[name=console]").content,
  "X-Tab": tab,
  "Content-Type": "application/json",
};
const labels = {
  idle: "待命",
  running: "演练中",
  paused: "已暂停",
  cancelled: "已取消",
  stopped: "已停止",
  replaced: "已切换",
  done: "已完成",
  waiting: "等待目标",
  searching: "搜索中",
  following: "跟随中",
  not_found: "未找到",
  interrupted: "已中断",
  failed: "执行失败",
};
const title = {
  live: "现场导航",
  control: "任务控制",
  history: "任务记录",
  connect: "接口联调",
};
const input = $("#control textarea");
const nodes = {
  start: [160, 330],
  door: [160, 217],
  fork: [355, 217],
  room: [631, 152],
  desk: [355, 119],
  stage: [161, 107],
};
let state,
  zoom = 1,
  busy = false,
  polling = false,
  seq = 0,
  last = "",
  errorTimer;
let stamp = "";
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
    headers,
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
function page(name) {
  Object.keys(title).forEach((k) => ($("#" + k).hidden = k !== name));
  all("[data-page]").forEach((btn) =>
    btn.classList.toggle("selected", btn.dataset.page === name),
  );
  $("#title").textContent = title[name];
  $(".preview").textContent = name === "live" ? "现场监护" : "模拟预览";
  $("#stop").lastChild.textContent =
    name === "live" ? "停止现场任务" : "停止演练";
  if (name === "live") window.refreshLive?.();
  else window.leaveLive?.();
  if (name === "connect" && !$("#sample").src) {
    loadSample();
  }
}
let digest = "";
async function loadSample() {
  digest = "";
  const img = $("#sample");
  try {
    const r = await fetch("/api/photo", { headers });
    if (!r.ok) throw Error("样图不可用");
    const blob = await r.blob();
    if (img.src) URL.revokeObjectURL(img.src);
    img.src = URL.createObjectURL(blob);
    await img.decode();
    digest = r.headers.get("X-Photo-Digest");
  } catch (e) {
    img.removeAttribute("src");
    warn(e.message);
  }
}
function line(ids) {
  const points = [];
  let previous;
  for (const id of ids) {
    const [x, y] = nodes[id];
    if (id === "room") points.push([x, 217]);
    if (previous === "room") points.push([631, 217]);
    if (id === "stage") points.push([355, 217], [161, 217]);
    points.push([x, y]);
    previous = id;
  }
  return points.map((p) => p.join(",")).join(" ");
}
function map(s) {
  const route =
    s.kind === "讲台"
      ? ["start", "door", "fork", "desk", "stage"]
      : s.target
        ? ["start", "door"]
        : ["start", "door", "fork", "room"];
  const [x, y] = nodes[s.path.at(-1)];
  $("#robot").setAttribute("transform", "translate(" + x + " " + y + ")");
  $("#guide").setAttribute("points", line(route));
  $("#track").setAttribute("points", line(s.path));
  $("#points").innerHTML = route
    .map((name, i) => {
      const [a, b] = nodes[name];
      return (
        '<circle cx="' +
        a +
        '" cy="' +
        b +
        '" r="' +
        (i === route.length - 1 ? 9 : 6) +
        '" fill="' +
        (i === route.length - 1 ? "#ea9a2c" : "#fff") +
        '" stroke="' +
        (i === route.length - 1 ? "white" : "#168673") +
        '" stroke-width="3"/>'
      );
    })
    .join("");
}
function logEntry(e, kind) {
  const d = el("div", "");
  d.append(el("time", e.time), el("b", kind), el("span", e.message));
  return d;
}
function render(s) {
  state = s;
  $("#network").className = "online";
  $("#network").textContent = s.readonly ? "只读连接" : "控制台在线";
  const active = [
    "running",
    "paused",
    "waiting",
    "searching",
    "following",
  ].includes(s.status);
  if ($("#live").hidden) $("#stop").disabled = !active;
  $("#send").disabled = s.readonly || busy;
  const key = JSON.stringify([s.version, s.index, s.readonly, s.calls]);
  if (key === last) return;
  last = key;
  $("#status").textContent = labels[s.status];
  $("#status").classList.toggle("active", active);
  $("#send span").textContent = active ? "切换任务" : "开始演练";
  $("#toolkit").textContent =
    "v" + s.toolkit + " · 已加载 · 演练工具累计调用 " + s.calls + " 次";
  $("#model").textContent = s.model;
  map(s);
  const p = $("#progress");
  p.replaceChildren(el("h3", s.text ? "任务进度" : "演练流程"));
  if (s.text) p.append(el("p", s.text));
  const steps = el("div", "", "steps");
  const pending = [
    "选择快捷指令或输入任务",
    "查看路线与步骤进度",
    "核对执行日志",
  ].map((t) => ["", t]);
  (s.steps.length ? s.steps : pending).forEach((step, i) => {
    const d = el(
      "div",
      "",
      "step " +
        (i < s.index ? "complete" : i === s.index && active ? "current" : ""),
    );
    d.append(el("b", i < s.index ? "✓" : String(i + 1)), el("span", step[1]));
    steps.append(d);
  });
  p.append(steps);
  if (active && !s.readonly) {
    const actions = el("div", "", "actions");
    const options =
      s.status === "paused" ? { resume: "继续" } : { pause: "暂停" };
    options.cancel = "取消";
    if (s.status === "following") options.lost = "模拟跟丢";
    if (["waiting", "searching"].includes(s.status)) options.found = "模拟找回";
    for (const [action, text] of Object.entries(options)) {
      const btn = el("button", text);
      btn.dataset.action = action;
      actions.append(btn);
    }
    p.append(actions);
  }
  if (s.readonly) p.append(el("p", "另一个页面正在控制。"));
  $("#events").replaceChildren(
    ...(s.events.length
      ? s.events.slice(-4).reverse()
      : [
          { time: stamp, message: "本地任务服务已连接，等待指令" },
          { time: stamp, message: "Open-RUA 工具已加载 · 模拟预览" },
        ]
    ).map((e) => logEntry(e, s.events.length ? "任务" : "系统")),
  );
  const runs = $("#runs");
  const opened = new Set(
    [...runs.querySelectorAll("details[open]")].map((d) => d.id),
  );
  runs.replaceChildren();
  if (!s.history.length)
    runs.append(el("p", "暂无记录。运行一次演练后可在这里查看。"));
  for (const r of s.history) {
    const d = el("details", "");
    d.id = "r" + r.id;
    d.open = opened.has(d.id);
    const sum = el("summary", "");
    sum.append(
      el("span", r.stamp + " · " + labels[r.status]),
      document.createTextNode(r.text),
    );
    d.append(sum);
    for (const e of r.log) d.append(logEntry(e, ""));
    runs.append(d);
  }
}
async function poll() {
  if (polling || busy) return;
  polling = true;
  const n = seq;
  try {
    const s = await api("state");
    if (n === seq) render(s);
  } catch (e) {
    if (n === seq) {
      $("#network").className = "";
      $("#network").textContent = "服务离线";
      $("#send").disabled = true;
    }
  } finally {
    polling = false;
  }
}
async function command(action) {
  if (!state || (busy && action !== "stop")) return;
  const n = ++seq;
  busy = true;
  $("#send").disabled = true;
  try {
    const s = await api("command", {
      action,
      version: state.version,
      text: action === "start" ? input.value.trim() : "",
    });
    if (n !== seq) return;
    if (action === "start") {
      input.value = "";
      count();
      all("[data-case]").forEach((b) => b.classList.remove("picked"));
    }
    warn("");
    render(s);
  } catch (e) {
    warn(e.message);
  } finally {
    if (n === seq) {
      busy = false;
      $("#send").disabled = state.readonly;
      poll();
    }
  }
}
async function probe(name) {
  const out = $("#" + name);
  all("[data-probe]").forEach((b) => (b.disabled = true));
  out.textContent = "正在请求…";
  try {
    if (name === "qwen" && !digest) throw Error("请先检查样图预览");
    const d = await api("probe/" + name, { digest });
    out.textContent = !d.ok
      ? d.error
      : name === "qwen"
        ? d.scene +
          " · " +
          d.landmarks.join("、") +
          " · " +
          d.ms +
          " ms · " +
          (d.tokens ?? "未知") +
          " tokens"
        : d.task +
          " · " +
          d.server_ms +
          " ms · STOP " +
          d.stop +
          " · 轨迹长度 " +
          d.horizon;
  } catch (e) {
    out.textContent = e.message;
    if (name === "qwen") await loadSample();
  } finally {
    out.textContent =
      "上次测试 " + new Date().toLocaleTimeString() + " · " + out.textContent;
    all("[data-probe]").forEach((b) => (b.disabled = false));
  }
}
function count() {
  $("#count").textContent = input.value.length + " / 500";
}
input.oninput = count;
input.onkeydown = (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    if (!$("#send").disabled) command("start");
  }
};
document.addEventListener("click", (e) => {
  const btn = e.target.closest("button");
  if (!btn) return;
  const d = btn.dataset;
  if (d.page || d.go) page(d.page || d.go);
  if (d.case) {
    all("[data-case]").forEach((b) => b.classList.toggle("picked", b === btn));
    input.value = btn.textContent.trim();
    input.focus();
    count();
  }
  if (btn.id === "send") command("start");
  if (btn.id === "stop")
    $("#live").hidden ? command("stop") : window.stopLive();
  if (d.action) command(d.action);
  if (d.probe) probe(d.probe);
  if (d.zoom) {
    zoom =
      d.zoom === "reset"
        ? 1
        : Math.min(1.7, Math.max(0.7, zoom + (d.zoom === "in" ? 0.15 : -0.15)));
    $("#zoomLayer").setAttribute(
      "transform",
      "translate(410 211) scale(" + zoom + ") translate(-410 -211)",
    );
  }
});
$("#send").disabled = true;
stamp = new Date().toTimeString().slice(0, 8);
poll();
setInterval(poll, 800);
