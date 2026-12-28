"use strict";
const field = (() => {
  const {states, describeView, planNames} = records;
  let selectedRoute = "";
  let pendingAction = false;
  const monitoring = () => Boolean(monitor || pendingAction || (state?.active && !state.readonly));

  let state,
    reading = false,
    fetching = false,
    serial = 0,
    monitor,
    pulse = 0,
    frameAt = 0,
    frameStamp = 0,
    currentURL,
    confirmedVersion;
  const showing = () => !$("#live").hidden;
  let demoList = "";
  function demos(s) {
    const d = s.teaching || {}, goals = d.goals || [];
    $("#demoPanel").hidden = !!d.suspended;
    if (d.suspended) return;
    const key = JSON.stringify(goals);
    if (demoList !== key) {
      demoList = key;
      $("#demoHistory").replaceChildren(
        new Option("选择路线，查看训练结果或继续采集", ""),
        ...goals.map(g => new Option(g.n + " 趟 · " + g.goal, g.goal))
      );
    }
    const names = $("#demoGoal").value.split(/→|[，,]\s*然后(?!停|原地停)/).map(t => t.trim());
    const goal = names.every(Boolean) ? names.join(" → ") : "";
    const multi = d.active ? d.total > 1 : names.length > 1;
    $("#demoStage").textContent = d.active
      ? d.all_marked ? "已标记全部站点，请结束并保存"
        : "第 " + (d.stops + 1) + " / " + d.total + " 站 · " + d.current_goal + " · 本站动作 " + d.leg_actions + " 帧"
      : multi ? (goal ? names.length + " 站 · " + goal : "请填写下一站目标") : "";
    $('[data-teach=near]').textContent = d.active && multi ?
      (d.stops + 1 < d.total ? "到达本站，记录下一站" : "到达终点") : "已到附近";
    const row = goals.find(g => g.goal === goal);
    const engaged = !!(d.active || d.training);
    const locked = s.readonly || s.active || s.paused || s.odom.verifying ||
      ["armed", "moving"].includes(s.odom.phase);
    $("#demoHistory").value = row?.goal || "";
    $("#demoHistory").disabled = engaged || !goals.length;
    $("#demoGoal").disabled = engaged;
    $("#demoAppend").disabled = engaged || !goal;
    $("#demoCount").textContent = goal ? "本路线已存 " + (row?.n || 0) + " 趟" : "本场地 " + goals.length + " 个目标";
    $("#demoStart").disabled = engaged || locked || !goal || s.age == null || !s.odom.connected;
    $("#demoEnd").disabled = !d.active || s.readonly;
    $("#demoTags").hidden = !d.active;
    $("#demoTrain").disabled = engaged || locked || !(row?.n >= 2);
    $("#demoResult").textContent = (goal === d.training_goal && d.result) || row?.report || "";
    $("#demoStatus").textContent = d.message ?
      (d.active && !d.synced ? "等待同步" : d.message) + " · " + d.count +
      " 帧 · 动作 " + d.actions + " · 跳过 " + d.dropped + " · 标记 " + d.labels +
      (d.last_label ? "（最近第 " + d.last_label + " 帧 " + document.querySelector('[data-teach="' + d.label_name + '"]').textContent + "）" : "") : "";
    for (const b of document.querySelectorAll("[data-teach]")) {
      b.disabled = s.readonly || !d.active || (b.dataset.teach === "undo" ? !d.last_label : !d.synced || d.all_marked);
    }
    if (engaged) {
      for (const id of ["odoStart","odoLink","liveDrive","livePreview","chooseSite","clearSite","linkCamera","unload"])
        $("#" + id).disabled = true;
    }
  }
  $("#demoHistory").onchange = e => {
    $("#demoGoal").value = e.target.value;
    demos(state);
  };
  $("#demoAppend").onclick = () => {
    const input = $("#demoGoal");
    input.value = input.value.trim() + " → ";
    input.focus();
    demos(state);
  };
  $("#demoGoal").oninput = () => { if (state) demos(state); };
  $("#demoStart").onclick = () => send("teach_start");
  $("#demoEnd").onclick = () => send("teach_end");
  $("#demoTrain").onclick = () => send("teach_train");
  for (const b of document.querySelectorAll("[data-teach]"))
    b.onclick = () => send("teach_" + b.dataset.teach);
  function feedback(s) {
    const o = s.odom;
    const recording = ["armed", "moving"].includes(o.phase);
    $("#odoRate").textContent = o.fresh
      ? o.hz + " Hz · " + o.age_ms + " ms · 模式 " + o.mode
      : o.connected
        ? "等待有效反馈"
        : "里程未连接";
    $("#odoV").textContent = o.fresh ? o.speed.toFixed(3) : "—";
    $("#odoX").textContent = o.id ? o.forward.toFixed(2) : "—";
    $("#odoY").textContent = o.id ? o.side.toFixed(2) : "—";
    $("#odoYaw").textContent = o.id ? o.turn.toFixed(1) : "—";
    const phase = {
      armed: o.kind === "sdk" ? "等待底盘运动反馈" : "已开始记录，等待遥控运动",
      moving: "已观察到运动，等待停稳",
      idle: "",
    };
    $("#odoInfo").textContent =
      (o.verifying
        ? "核验停车中"
        : o.fresh
          ? o.still
            ? "反馈静止"
            : "尚未停稳"
          : o.connected
            ? o.fault || "正在连接"
            : "里程已断开") +
      "　" +
      (phase[o.phase] ?? o.reason) +
      (o.peak_request != null && o.peak_speed != null
        ? ` · 本段平移峰值　请求 ${o.peak_request.toFixed(3)} m/s　反馈 ${o.peak_speed.toFixed(3)} m/s`
        : "");
    $("#odoLink").textContent = o.connected ? "断开里程" : "连接里程";
    $("#odoLink").disabled = s.active || s.readonly || o.verifying || recording;
    $("#odoStart").textContent = recording ? "结束记录" : "开始遥控记录";
    $("#odoStart").disabled =
      s.readonly || s.active || o.verifying || (!recording && !o.still);
    if (recording) {
      $("#livePreview").disabled = true;
      $("#chooseSite").disabled = true;
      $("#clearSite").disabled = true;
    }
    if (recording || o.verifying || !o.still || o.mode !== 3)
      $("#liveDrive").disabled = true;
  }
  $("#odoLink").onclick = () =>
    send(state?.odom.connected ? "odom_off" : "odometry");
  $("#odoStart").onclick = () =>
    send(
      ["armed", "moving"].includes(state.odom.phase) ? "end_record" : "record",
    );
  function showSupervisor(h) {
    const box = $("#harnessStatus");
    box.hidden = !h;
    if (!h) return;
    const lines = ["稠密地图 · " + (states[h.alignment || h.layer] || "等待定位")];
    const risk = {open:"未触发", slow:"减速", stop:"近场受阻", stale:"画面过期", unavailable:"等待数据", model_error:"模型未加载", invalid:"输入异常"};
    if (h.front) lines.push("前视近场 · " + (risk[h.front] || "数据异常"));
    if (h.recovery) lines.push("最近恢复 · " + h.recovery);
    if (Number.isFinite(h.distance)) lines.push("目标估距约 " + h.distance.toFixed(1) + " m");
    else if (h.range_evidence) {
      const why = {no_pixel:"目标像素缺失", short_track:"连续观测不足", weak_parallax:"视差不足", weak_expansion:"尺度变化不足", inconsistent_scale:"尺度变化不一致", conflict:"位置证据冲突"};
      lines.push("暂缺距离 · " + (why[h.range_evidence] || "等待观测"));
    }
    if (h.observations) lines.push("参考历史观察 " + h.observations + " 次");
    if (h.choice) lines.push("最近观察计划 · " + describeView(h.choice));
    const window = h.coverage_window;
    if (window) lines.push(states[window.state] + (Number.isFinite(window.displacement_m) ?
      " · 近期净位移 " + window.displacement_m.toFixed(2) + " m · 累计转动 " + window.rotation_deg + "°" : ""));
    else if (h.coverage === "active") lines.push(h.overlap ? "经过已搜索视角" : "正在记录搜索范围");
    if (h.survey_cells) lines.push("规划经过 " + h.survey_cells + " 个新增地面栅格");
    if (h.goal) lines.push(h.goal + (h.verdict ? " · " + states[h.verdict] : ""));
    if (h.candidates || h.conflicts) lines.push("候选 " + h.candidates + " 个 · 近期反证 " + h.conflicts + " 条");
    if (h.grounding) lines.push("当前目标 · " + h.grounding);
    if (h.instance_conflict) lines.push("本段出现实例或方位冲突");
    if (h.memory_id) lines.push("目标记忆 · " + h.memory_id.slice(-12));
    if (h.prepared) lines.push("已复用技能计划 · " + planNames[h.prepared]);
    if (h.effect) lines.push("恢复反馈 · " + states[h.effect]);
    if (h.endpoint) lines.push(h.endpoint);
    if (h.prefetched) lines.push("已复用后台检索结果");
    box.replaceChildren(el("strong", h.progress ? "第 " + (h.step + 1) + " 段 · " + (states[h.progress] || h.progress) : "LightRUA 4.0"), lines.join("\n"));
  }
  function draw(s) {
    if (state && s.version !== state.version) {
      clearMonitor();
      hideFrame();
    }
    if (s.active && !state?.active && showing()) openPane("mission");
    if (s.active || state?.site !== s.site) selectedRoute = "";
    if (s.connected !== state?.connected) {
      $("#viewports").classList.remove("mapPrimary");
      $("#swap span").textContent = "放大地图";
    }
    state = s;
    if (showing()) refreshSpatial(s, selectedRoute);
    $("#camera").hidden = $("#swap").hidden = !s.connected;
    $("#viewports").classList.toggle("dual", s.connected);
    $("#network").className = "online";
    $("#network").textContent = s.readonly ? "只读连接" : "服务在线";
    $("#siteButton span").textContent = s.site;
    $("#taskTitle").textContent = s.active || s.paused ? "当前任务" : "新任务";
    $("#phase").textContent = s.reconnecting ? "重连中" : s.paused ? "已暂停" :
      s.active ? (s.authorized ? "执行中" : s.driving ? "实机预检" : "预览中") : "待命";
    $("#phase").classList.toggle("running", s.active);
    $("#inspector").classList.toggle("inMission", !!(s.active || s.paused));
    $("#recents").hidden = s.active || s.paused;
    $("#livePause").hidden = !(s.active || s.paused);
    $("#clearGoal").disabled = $("#goal").readOnly = !!(s.active || s.paused);
    if ((s.active || s.paused) && s.text && $("#goal").value !== s.text) {
      $("#goal").value = s.text;
      countGoal();
    }
    $("#collectState").textContent = (s.connected ? "相机已连接" : "相机未连接") + " · " +
      (s.odom.connected ? "里程已连接" : "里程未连接") +
      (s.teaching.suspended ? " · 导航期间采集不可用" : "");
    if (showing()) $("#stop").disabled = false;
    $("#restoreRoute").disabled = s.paused || s.readonly;
    $("#restoreRoute").textContent = s.paused ? "结束暂停任务后可载入路线" : "载入剩余路线";
    $("#linkCamera").textContent = s.connected ? "断开相机" : "连接相机";
    $("#linkCamera").disabled = s.readonly;
    $("#cameraAge").title = s.interface || "";
    $("#cameraAge").textContent = s.carrier === false ? "相机链路中断"
      : !s.connected ? "相机未连接"
      : s.age == null ? "等待画面" : s.age + " ms 前取帧";
    $("#emptyFrame").textContent = s.error || "连接 AS2-W 查看第一视角";
    if (s.age == null) hideFrame();
    $("#mode").textContent = s.readonly
      ? "只读连接"
      : s.driving
        ? "实机 ×0.3"
        : s.enabled
          ? "实机入口已启用"
          : "底盘已禁用";
    if (s.trial_only)
      $("#mode").textContent = s.driving ? "短试 · 实机" : "仅短试";
    const mode = $("#mode");
    mode.textContent += s.build_id ? " · " + s.build_id : " · 版本未知";
    if (s.outdated !== undefined) mode.dataset.stale = String(s.outdated);
    if (mode.dataset.stale === "true") mode.textContent += " · 代码已更新，空闲时请重启服务";
    $("#driveZone").hidden = !s.driving || !s.active || (s.authorized && !s.reconnecting);
    $("#liveDrive").hidden = $("#livePreview").hidden = !!(s.active || s.paused);
    $("#liveDrive").textContent = s.trial_only ? "准备低速短试" : "实机任务";
    $("#livePreview").disabled = s.age == null || s.readonly;
    $("#liveDrive").disabled =
      s.carrier === false ||
      (!s.enabled && !s.trial_only) ||
      (s.trial_only && s.active) ||
      s.age == null ||
      s.readonly ||
      !!s.error;
    $("#authorize").textContent = s.authorized
      ? s.reconnecting ? "等待重连 · 恢复后自动重规划，按 Esc 取消" : "运行中 · 停止请点右上角或按 Esc"
      : "确认启动";
    $("#authorize").disabled =
      s.carrier === false ||
      !s.driving ||
      !s.run_ready ||
      s.authorized ||
      !!monitor ||
      s.readonly ||
      s.age == null ||
      confirmedVersion !== s.version;
    $("#livePause").disabled =
      (s.trial_only && s.driving) || s.readonly || !(s.active || s.paused);
    $("#livePause").textContent = s.paused ? "继续" : "暂停";
    $("#unload").disabled = s.active || s.readonly || !s.engine;
    $("#chooseSite").disabled = $("#clearSite").disabled =
      s.active || s.paused || s.readonly;
    feedback(s);
    demos(s);
    if (s.active) $("#reviewBox").hidden = true;
    records.update(s);
    if (currentPage === "memory" && s.graph) renderPlaces(s);
    const m = s.retrieval,
      h = s.guidance;
    $("#matchInfo").textContent =
      s.matcher +
      (m
        ? " · 相似候选 " +
          m.node +
          " · 相似度 " +
          m.score.toFixed(3) +
          " · " +
          m.ms +
          " ms"
        : "");
    $("#guideInfo").textContent =
      s.active && h
        ? h.direction === "home"
          ? "自主返程 · " + (h.near ? "起点附近，等待核验" : "起点约 " + h.goal_distance_m + " m") +
            (h.near ? "" : " · " + (h.turn_deg === 0 ? "正前方" : (h.turn_deg > 0 ? "偏左 " : "偏右 ") + Math.abs(h.turn_deg) + "°"))
          : "路线引导 · " +
          (h.near ? "终点附近" : "下一路标约 " + h.distance_m + " m") +
          (h.goal_distance_m != null ? " · 距终点约 " + h.goal_distance_m + " m" : "") +
          " · " +
          (h.turn_deg === 0
            ? "正前方"
            : (h.turn_deg > 0 ? "偏左 " : "偏右 ") + Math.abs(h.turn_deg) + "°") +
          (h.fusion ? " · LoTIS " + h.fusion.status + (h.fusion.side ? "（" + h.fusion.side + "）" : "") : "")
        : "";
    if (s.trial_only && s.driving) $("#livePreview").disabled = true;
    $("#siteLabel").textContent = s.site + (s.graph ? " · " + s.graph.nodes.length + " 处" : "");
    $("#siteName").placeholder = s.site;
    $("#usage").textContent = "千问 " + s.calls + " / 60";
    const run = s.execution;
    $("#execution").textContent = run && s.active
      ? run.mode + " · " + run.state + " · 本段观察 " + run.coverage + " 个方位 · 恢复 " + run.recoveries + " 次"
        + (run.replan ? " · 重规划 " + run.replan.reason + " → " + run.replan.action + " · " + run.replan.result : "")
        + (run.remembered_steps?.length ? " · 已记住第 " + run.remembered_steps.join("、") + " 段目标" : "")
      : "";
    if (s.cloud && s.models && $("#inferenceStats")) {
      const cloud = s.cloud;
      $("#inferenceStats").textContent =
        "LightNav " +
        s.predictions +
        " 次预测　·　跳过迟到 " +
        (s.skipped ?? 0) +
        " 次　·　后台复核 " +
        cloud.background +
        " 次" +
        (cloud.local_plan ? "　·　本机拆解" : "") +
        "　·　本地地标复核 " + (cloud.local_checks ?? 0) + " 次";
      $("#routing").textContent =
        cloud.ms == null
          ? "本地优先　·　云端 " + s.models.observe
          : "上次云端请求 " +
            cloud.model + (cloud.effort==="high" ? " · 深度思考" : cloud.effort==="low" ? " · 低档思考" : "") +
            "　·　" +
            (cloud.ms / 1000).toFixed(2) +
            " 秒";
    }
    showSupervisor(s.harness);
    $("#executionBlock h3").textContent = s.steps.length
      ? "执行进度 · " + Math.min(s.index + 1, s.steps.length) + " / " + s.steps.length
      : s.active ? "执行进度" : "运行状态";
    $("#liveStatus").textContent = s.error || s.status;
    $("#vision").textContent = s.scene || "相机预览仅在本机显示。";
    $("#instruction").textContent = s.local || "等待局部指令";
    const p = s.pred;
    $("#velocity").textContent = p
      ? p.ms +
        " ms · STOP " +
        p.stop +
        " · " +
        (p.course ? p.course + " · " : "") +
        (s.driving ? (s.trial_only ? "短试请求" : "×0.3 建议") : "预览末帧") +
        " " +
        p.limited.join(" / ") +
        " (m/s, m/s, rad/s)"
      : "暂无运动建议";
    if (currentPage === "live" && !$("#logs").hidden) {
      $("#liveLog").replaceChildren(...[...s.log].reverse().map(text => el("p",text)));
      if (!s.log.length) $("#liveLog").textContent = "暂无运行日志";
    }
    $("#liveSteps").replaceChildren(
      ...s.steps.map((k, i) =>
        el(
          "li",
          (i < s.index ? "✓ " : "") + k.goal,
          i === s.index ? "selected" : "",
        ),
      ),
    );
  }
  function hideFrame() {
    $("#feed").hidden = true;
    $("#feed").removeAttribute("src");
    if (currentURL) URL.revokeObjectURL(currentURL);
    currentURL = null;
  }
  const frameVisible = () => showing() || currentPage === "collect";
  async function frame() {
    if (!frameVisible() || !state?.connected || fetching || pendingAction) return;
    const n = serial, version = state.version;
    const current = () => n === serial && version === state.version && frameVisible() && state.connected;
    fetching = true;
    try {
      const r = await fetch("/api/frame", {
        headers,
        signal: AbortSignal.timeout(1100),
      });
      if (!current()) return;
      if (r.status === 409) {
        hideFrame();
        return;
      }
      if (!r.ok) throw Error();
      const blob = await r.blob();
      if (!current()) return;
      const old = currentURL;
      currentURL = URL.createObjectURL(blob);
      $("#feed").src = currentURL;
      $("#feed").hidden = false;
      frameAt = performance.now();
      frameStamp = Number(r.headers.get("X-Frame-Stamp"));
      if (old) URL.revokeObjectURL(old);
    } catch {
      if (!current()) return;
      hideFrame();
      release();
    } finally {
      fetching = false;
    }
  }
  async function refresh() {
    const keepSession = state && !state.readonly && (state.paused || state.connected ||
      state.odom.connected || state.teaching.active || state.teaching.training);
    if ((!keepSession && ["control","connect"].includes(currentPage)) || reading || pendingAction) return;
    reading = true;
    const n = serial;
    try {
      const s = await api("live");
      if (serial === n) draw(s);
    } catch {
      if (n !== serial) return;
      release();
      hideFrame();
      $("#network").className = "";
      $("#network").textContent = "服务离线";
      $("#liveStatus").textContent = "控制台失联，请检查设备";
      for (const id of ["liveDrive","livePreview","livePause","linkCamera","odoLink"])
        $("#" + id).disabled = true;
      $("#authorize").disabled = true;
    } finally {
      reading = false;
    }
  }
  async function send(action, site = "") {
    if ((!state || pendingAction) && action !== "stop") return;
    pendingAction = true;
    const n = ++serial;
    clearMonitor();
    try {
      const s = await api("live", {
        action,
        site,
        text: $(action.startsWith("teach_") ? "#demoGoal" : "#goal").value.trim(),
        version: state?.version || "",
      });
      if (n !== serial) return;
      if (action === "drive" || action === "trial" || action === "resume")
        confirmedVersion = s.version;
      draw(s);
      if (["site","clear"].includes(action)) {
        $("#siteName").value = "";
        warn(s.status);
      }
    } catch (e) {
      if (n === serial) warn(e.message);
    } finally {
      if (n === serial) pendingAction = false;
    }
  }
  function clearMonitor() {
    clearInterval(monitor);
    monitor = null;
  }
  function release() {
    if (!monitor) return;
    clearMonitor();
    send("stop");
  }
  $("#authorize").onclick = () => {
    if (
      monitor || pendingAction || !state ||
      !state.driving ||
      !state.run_ready ||
      state.version !== confirmedVersion ||
      !currentURL ||
      performance.now() - frameAt > 750
    )
      return;
    const version = state.version, n = serial;
    $("#authorize").disabled = true;
    function beat(action) {
      if (n !== serial) return;
      if (
        !showing() ||
        document.hidden ||
        state.version !== version
      )
        return release();
      if (!currentURL || performance.now() - frameAt > 750) action = "hold";
      api("live", { action, sent_ms: Date.now(), pulse: ++pulse, version, frame_stamp: frameStamp })
        .then((s) => {
          if (n !== serial) return;
          if (s.version !== version) {
            if (state.version === version) {
              clearMonitor();
              refresh();
            }
            return;
          }
          if (version === state.version && !s.authorized && monitor) release();
        })
        .catch(() => {
          if (n === serial && state.version === version) release();
        });
    }
    monitor = setInterval(() => beat("heartbeat"), 120);
    beat("authorize");
  };
  window.addEventListener("pagehide", release);
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) release();
  });
  window.addEventListener("keydown", (e) => {
    if (showing() && e.key === "Escape") send("stop");
  });
  $("#linkCamera").onclick = () =>
    send(state?.connected ? "disconnect" : "camera");
  $("#livePause").onclick = () => send(state.paused ? "resume" : "pause");
  $("#chooseSite").onclick = () => send("site", $("#siteName").value.trim());
  $("#clearSite").onclick = () => {
    if (
      confirm(
        "清除「" + state.site + "」的全部地点图片、路线、示范与训练结果？此操作不可撤销。" +
          (state.scan_key != null ? "任务新增的观测也会清除，完整场地底图将保留。" : ""),
      )
    )
      send("clear", state.site);
  };
  $("#unload").onclick = () => send("unload");
  $("#livePreview").onclick = () => send("preview");
  $("#liveDrive").onclick = () => {
    if (state.trial_only) {
      if (
        confirm(
          "仅测试一次向前低速运动。请确认平地空旷、周边无人并手持遥控器。等待预检后点击确认启动。最多下发约 1 秒，实际停车距离未知。",
        )
      )
        send("trial");
      return;
    }
    if (
      confirm(
        "启用当前任务的实机控制？请确认现场可通行，手持遥控器并持续监护。预检后点击确认启动，使用停止按钮或 Esc 终止。",
      )
    )
      send("drive");
  };
  $("#stop").onclick = () => { if (showing()) send("stop"); };
  setInterval(refresh,550);
  setInterval(frame,200);
  refresh();
  return {
    monitoring,
    mapRoute(id) { selectedRoute = id; },
    enter() {
      if (currentPage === "collect") $("#collectPreview").append($("#camera"));
      else $("#viewports").insertBefore($("#camera"),$("#swap"));
      if (!frameVisible()) hideFrame();
      if (showing()) openPane("mission");
      if (state) draw(state);
      refresh();
    },
  };
})();
