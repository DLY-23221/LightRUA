"use strict";
const simulation = (() => {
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

    busy = false,
    polling = false,
    seq = 0,
    last = "";
  let stamp = "";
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
          (i === route.length - 1 ? "white" : "#758694") +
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
    if (["control","connect"].includes(currentPage)) {
      $("#network").className = "online";
      $("#network").textContent = "服务在线";
    }
    const active = [
      "running",
      "paused",
      "waiting",
      "searching",
      "following",
    ].includes(s.status);
    if (currentPage === "control") $("#stop").disabled = !active;
    $("#send").disabled = s.readonly || busy;
    const key = JSON.stringify([s.version, s.index, s.readonly, s.calls, s.status]);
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
    const active = state && !state.readonly && ["running","waiting","following","searching"].includes(state.status);
    if (polling || busy || (!active && !["control","connect"].includes(currentPage))) return;
    polling = true;
    const n = seq;
    try {
      const s = await api("state");
      if (n === seq) render(s);
    } catch (e) {
      if (n === seq && ["control","connect"].includes(currentPage)) {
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

    if (d.case) {
      all("[data-case]").forEach((b) => b.classList.toggle("picked", b === btn));
      input.value = btn.textContent.trim();
      input.focus();
      count();
    }
    if (btn.id === "send") command("start");
    if (btn.id === "stop" && currentPage === "control") command("stop");
    if (d.action) command(d.action);
    if (d.probe) probe(d.probe);
  });
  stamp = new Date().toTimeString().slice(0, 8);
  setInterval(poll, 800);
  return () => {
    poll();
    if (currentPage === "connect" && !$("#sample").src) loadSample();
  };
})();
