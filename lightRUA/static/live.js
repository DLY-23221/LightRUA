"use strict";
(() => {
  let state,
    graph = "",
    reading = false,
    fetching = false,
    serial = 0,
    monitor,
    pulse = 0,
    frameAt = 0,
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
        : "未连接";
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
  let lastRoute,
    frames = [],
    photoURL,
    photoRequest = 0;
  const slider = $("#routeSlider");
  let reviewing = false;
  const analyze = $("#reviewStart"), conflict = $("#reviewConflict");
  function renderReview() {
    const start = frames[0], i = +slider.value, f = frames[i];
    const report = start?.review;
    const row = report?.frames[f?.id];
    const layer = $("#routePoints");
    layer.replaceChildren();
    $("#reviewBox").hidden = state.active || !f || frames.length < 3 || !start?.run;
    if ($("#reviewBox").hidden) return;
    analyze.disabled = reviewing || state.readonly || i < 1 || i >= frames.length - 1 || i >= 40;
    analyze.textContent = reviewing ? "本机分析中…" : "以帧 " + f.id + " 为去程终点分析";
    conflict.hidden = !report?.lotis.behind_frames;
    $("#reviewStats").textContent = report
      ? "去程截至帧 " + report.through + " · 返程 " + report.lotis.queries +
        " 帧中有 " + report.lotis.visible_frames + " 帧预测出可见路标，" +
        report.lotis.behind_frames + " 帧与里程方向冲突。"
      : "把滑块拖到掉头前最后一帧，点击分析。最多 40 帧去程参照，需保留返程画面。";
    $("#reviewFrame").textContent = !row ? (report ? "正在查看去程参照。" : "") :
      "DINOv2 匹配帧 " + row.dino[0] + "（相距约 " + row.dino[1] + " m） · " +
      (row.points.length ? "LoTIS 预测可见帧 " + row.points.map(p =>
        p.id + (p.behind ? "（方向冲突）" : "")).join("、") : "LoTIS 未检出可见路标");
    if (!row || !$("#showPoints").checked) return;
    for (const point of row.points) {
      const tag = document.createElement("span");
      tag.className = point.behind ? "conflict" : "";
      tag.textContent = point.id;
      tag.title = "帧 " + point.id + " · 可见性得分 " + point.score.toFixed(2);
      tag.style.left = point.x * 100 + "%";
      tag.style.top = point.y * 100 + "%";
      layer.append(tag);
    }
  }
  $("#showPoints").onchange = renderReview;
  conflict.onclick = () => {
    const report = frames[0]?.review;
    for (let n = 1; n <= frames.length; n++) {
      const i = (+slider.value + n) % frames.length;
      if (report?.frames[frames[i].id]?.points.some(p => p.behind)) {
        slider.value = i;
        showMark();
        return;
      }
    }
  };
  analyze.onclick = async () => {
    if (reviewing || state.active || !frames.length) return;
    const start = frames[0], through = frames[+slider.value].id;
    reviewing = true;
    const note = $("#reviewNote");
    note.textContent = "正在用 CPU 分析旧画面，无需连接机器狗。";
    renderReview();
    try {
      const report = await api("route-review", {run: start.run, through});
      if (frames[0] !== start || state.active) return;
      start.review = report;
      slider.value = frames.findIndex(f => f.id === through) + 1;
      note.textContent = "分析完成。蓝色数字为预测路标，橙色表示里程推算在机身后方。仅供回放。";
      showMark();
    } catch (err) {
      if (frames[0] === start) note.textContent = err.message;
    } finally {
      reviewing = false;
      renderReview();
    }
  };
  async function showMark() {
    const f = frames[+slider.value];
    if (!f) return;
    renderReview();
    const id = ++photoRequest;
    const g = $("#routeMap").getContext("2d");
    g.clearRect(0, 0, 620, 340);
    const xs = frames.map((p) => p.x),
      ys = frames.map((p) => p.y);
    const x0 = Math.min(...xs),
      x1 = Math.max(...xs),
      y0 = Math.min(...ys),
      y1 = Math.max(...ys);
    const scale = Math.min(
      540 / Math.max(0.5, x1 - x0),
      260 / Math.max(0.5, y1 - y0),
    );
    const xy = (p) => [
      310 + scale * (p.x - (x0 + x1) / 2),
      170 - scale * (p.y - (y0 + y1) / 2),
    ];
    g.lineWidth = 5;
    g.lineCap = "round";
    frames.forEach((p, i) => {
      g.fillStyle = g.strokeStyle = p.event === "back" ? "#425bc5" : "#008274";
      if (i) {
        g.beginPath();
        g.moveTo(...xy(frames[i - 1]));
        g.lineTo(...xy(p));
        g.stroke();
      }
      g.beginPath();
      g.arc(...xy(p), p.node ? 10 : 5, 0, Math.PI * 2);
      g.fill();
    });
    g.save();
    g.translate(...xy(f));
    g.rotate((-f.yaw * Math.PI) / 180);
    g.beginPath();
    g.moveTo(22, 0);
    g.lineTo(-14, -14);
    g.lineTo(-8, 0);
    g.lineTo(-14, 14);
    g.closePath();
    g.strokeStyle = "white";
    g.stroke();
    g.fillStyle = "#dd6808";
    g.fill();
    g.restore();
    const label = {
      start: "起点",
      place: "到达",
      corner: "转前",
      turn: "转后",
      back: "回程或重访",
      sample: "沿途",
    };
    $("#routeDetail").textContent = [
      +slider.value + 1 + " / " + frames.length + " · 帧 " + f.id,
      f.created,
      label[f.event],
      f.node ? "地点 " + f.node : "",
      "朝向 " + f.yaw + "°",
    ]
      .filter(Boolean)
      .join(" · ");
    const img = $("#routePhoto");
    img.removeAttribute("src");
    if (photoURL) URL.revokeObjectURL(photoURL);
    try {
      const r = await fetch("/api/keyframe/" + f.id, { headers });
      if (!r.ok) return;
      const blob = await r.blob();
      if (id === photoRequest) img.src = photoURL = URL.createObjectURL(blob);
    } catch {}
  }
  slider.oninput = showMark;
  const routePicker = $("#routeSelect");
  let routeListKey;
  routePicker.onchange = () => { showRoute(state); refreshSpatial(state,routePicker.value); };
  async function listRoutes(s) {
    const key = JSON.stringify([s.site, s.active, s.route_key]);
    if (key === routeListKey) return;
    routeListKey = key;
    routePicker.hidden = true;
    routePicker.replaceChildren(new Option("最新路线", ""));
    if (s.active || !s.route_key) return;
    try {
      const routes = await api("routes");
      if (routeListKey !== key || !routes.length) return;
      for (const [i, r] of routes.entries()) {
        const label = r.created.slice(5, 16) + " · " + r.run.slice(0, 8) + " · " + r.count + " 帧";
        if (i === 0) routePicker.options[0].text = "最新 · " + label;
        else routePicker.add(new Option(label, r.run));
      }
      routePicker.hidden = false;
    } catch {
      if (routeListKey === key) routeListKey = null;
    }
  }
  async function showRoute(s) {
    const run = routePicker.value;
    const key = JSON.stringify([s.site, s.route_key, run, s.active, s.readonly]);
    if (lastRoute === key) return;
    lastRoute = key;
    const following = !frames.length || +slider.value === frames.length - 1;
    if (!s.route_key || frames[0]?.site !== s.site || frames[0]?.selection !== run) {
      photoRequest++;
      frames = [];
      if (photoURL) URL.revokeObjectURL(photoURL);
      $("#routePhoto").removeAttribute("src");
      $("#routeView").hidden = true;
      $("#routeSize").textContent = "";
      $("#routeNote").textContent = "实机导航时自动记录，预览不产生轨迹。";
    }
    if (!s.route_key) return;
    try {
      const points = await api(run ? "route?run=" + encodeURIComponent(run) : "route");
      if (lastRoute !== key || !points.length) return;
      const newRun = frames[0]?.id !== points[0].id;
      frames = points;
      frames[0].site = s.site;
      frames[0].selection = run;
      $("#reviewNote").textContent = "蓝色数字为预测路标，橙色表示里程推算在机身后方。仅供回放。";
      slider.max = frames.length - 1;
      if (following || newRun) slider.value = slider.max;
      $("#routeView").hidden = false;
      $("#routeSize").textContent = frames.length + " 帧";
      $("#routeNote").textContent =
        "拖动回看 · 橙色箭头表示所选朝向，蓝色为返程或重访采样。相对里程可能漂移。";
      showMark();
    } catch {
      if (lastRoute === key) lastRoute = null;
    }
  }
  let historyKey, historySerial = 0;
  const picker = $("#fieldSelect");
  const form = $("#assessment"), sample = $("#sampleIndex");
  let sampleURL, corrections, predictions, sampleID = 0;
  function resetAssessment() {
    renderTiming([], "");
    form.hidden = true;
    form.open = false;
    ++sampleID;
    URL.revokeObjectURL(sampleURL);
    $("#observation").hidden = true;
  }
  async function showObservation() {
    if (!form.open || form.hidden || !predictions.length) return;
    const seq = ++sampleID, index = Number(sample.value), event = predictions[index-1];
    const image = $("#observation");
    image.hidden = true;
    URL.revokeObjectURL(sampleURL);
    $("#correction").disabled = !event;
    $("#correction").value = corrections.get(index) || "";
    const desc = $("#observedCommand");
    desc.textContent = event ? "第 " + index + " / " + predictions.length + " 次 · " +
      (event.prediction.stop ? "STOP" : "预测 " + event.prediction.speed.join(" / ")) : "请选择有效序号";
    if (!event) return;
    try {
      const res = await fetch("/api/observation/" + picker.value + "/" + index, {headers});
      if (!res.ok || res.status === 204) throw Error();
      const blob = await res.blob();
      if (seq !== sampleID) return;
      image.src = sampleURL = URL.createObjectURL(blob);
      image.hidden = false;
    } catch {
      if (seq === sampleID) desc.textContent += " · 无对应缩略图";
    }
  }
  sample.onchange = showObservation;
  form.ontoggle = showObservation;
  $("#correction").onchange = ({target}) => {
    const index = Number(sample.value);
    if (!predictions[index-1]) return;
    if (target.value) corrections.set(index, target.value);
    else corrections.delete(index);
  };
  let originalResult;
  function showFieldResult({outcome, note, collision}) {
    const label = {success:"完成",failed:"失败",aborted:"中止"}[outcome];
    $("#fieldResult").textContent = label
      ? ["现场判定" + label, collision===true?"有碰撞，未通过":collision===false?"无碰撞":"碰撞待核实", note, "原始判定", originalResult].filter(Boolean).join(" · ")
      : originalResult;
  }
  $("#saveAssessment").onclick = async () => {
    const id = historySerial, takeovers = $("#takeovers");
    const reference = $("#referenceMeters");
    if (!takeovers.reportValidity() || !reference.reportValidity()) return;
    const msg = $("#assessmentStatus");
    try {
      const submitted = {run:picker.value, task:$("#fieldTask").value,
        setting:$("#fieldSetting").value, outcome:$("#fieldOutcome").value,
        collision: ({"":null,yes:true,no:false})[$("#fieldCollision").value],
        interventions: takeovers.value === "" ? null : Number(takeovers.value),
        reference_m: reference.value === "" ? null : Number(reference.value),
        note:$("#fieldNote").value, corrections:Array.from(corrections, ([index,action])=>({index,action}))};
      await api("assess", submitted);
      if (id === historySerial) {
        msg.textContent = "已保存到当前场地";
        showFieldResult(submitted);
      }
    } catch (e) { if (id === historySerial) msg.textContent = e.message; }
  };
  form.oninput = () => { $("#assessmentStatus").textContent = "尚未保存"; };
  async function loadEvents() {
    resetAssessment();
    const restore = $("#restoreRoute");
    restore.hidden = true;
    const id = ++historySerial;
    const list = $("#fieldEvents");
    list.replaceChildren();
    $("#fieldResult").textContent = "读取任务中…";
    try {
      const events = await api("field-runs/" + picker.value);
      if (id !== historySerial) return;
      renderTiming(events, picker.value);
      const cp = events.findLast(e => e.kind === "checkpoint");
      if (cp?.draft && events.at(-1).kind === "finish") {
        restore.hidden = false;
        restore.onclick = () => {
          if (id !== historySerial) return;
          $("#goal").value = cp.draft;
          $("#goal").focus();
        };
      }
      const n = (kind) => events.filter((e) => e.kind === kind).length;
      originalResult = $("#fieldResult").textContent =
        "任务 " + picker.value.slice(0, 8) + " · " + (events[0].text || "") + " · " +
        n("cloud") + " 次云端请求 · " + n("prediction") + " 次预测 · " +
        (events.at(-1).missing_final_heading ? "缺少返程后朝向核验 · 旧版记录为完成" :
          events.at(-1).kind === "finish" ? events.at(-1).message : "记录未结束");
      for (const e of events) {
        let msg;
        if (e.kind === "segment") msg = e.instruction;
        if (e.kind === "cloud")
          msg = [e.model, e.ms + " ms", e.error, e.answer?.action, e.answer?.evidence,
            e.guide && "目标帧 " + e.guide.frame].filter(Boolean).join(" · ");
        if (e.kind === "replan_result") msg = "恢复 · " + e.strategy + " · " + e.result;
        if (e.kind === "replan_retry") msg = "切换恢复策略 · " + e.cause;
        if (e.kind === "rua_finished") msg="Open-RUA · "+e.calls+" 次技能调用 · "+e.steps+" 段完成";
        if (e.kind === "rua_tool" && e.phase==="finished") msg="Open-RUA · "+e.skill+(e.success?" · 已返回":" · 未完成");
        if (e.kind === "rua_replan") msg="Open-RUA · "+(e.phase==="ready_to_replan"?"实况已更新，可以重新规划":e.phase==="observation_required"?"等待停稳后的新观察":e.phase);
        if (e.kind === "home_goal") msg = "自主返程 · 起点相距约 " + e.range_m.toFixed(2) + " 米，去程参考线 " + e.outbound_m.toFixed(2) + " 米";
        if (e.kind === "home_replan") msg = "自主返程 · 重新选路";
        if (e.kind === "route_dispatch") msg = (e.guide?.direction==="home"?"起点方位引导":e.grid?"栅格 A*":"本机路线")+" · " + (e.action === "align" ? "调整朝向" : "沿规划路径行进") + (e.guide.frame>0?" · 路标 "+e.guide.frame:"");
        if (e.kind === "map_scan") msg="按多视角目标方位观察 · "+(e.degrees<0?"右":"左")+"转 "+Math.abs(e.degrees)+"°";
        if (e.kind === "pivot_observation") msg="原地转向 · 保留上一视角的观察位线索";
        if (e.kind === "local_proximity") msg="观察位与近景一致 · "+(e.confirming?"第二帧":"第一帧")+"目标核验";
        if (e.kind === "near_brake") msg=(e.source==="visual_growth"?"目标区域持续放大":"接近历史观察位")+" · 停车核验原目标";
        if (e.kind === "approach_watch") msg=e.review_only?"保留多视角目标估计 · 仅提示停车观察":"多条历史路线定位一致 · 跟踪目标观察位";
        if (e.kind === "feedback_fault") msg="里程异常 · "+e.reason+" · 模式 "+(e.mode??"未知")+" · 数据年龄 "+(e.age_ms??"未知")+" ms";
        if (e.kind === "approach_review") msg="已停稳 · 重新观察原目标，记忆方位 "+e.degrees+"°";
        if (e.kind === "route_reorient") msg="转向后进展不足 · 保留通路，按实测朝向重新规划";
        if (e.kind === "grid_route") msg="通行栅格 A* · "+e.original_m.toFixed(2)+" → "+e.planned_m.toFixed(2)+" 米";
        if (e.kind === "grid_replan") msg="第 "+e.attempt+" 次重规划 · "+e.reason+" · "+(e.points.length?"已重新选路":"未找到可用路线");
        if (e.kind === "grid_exit") msg="偏离通行栅格，停车更新位置";
        if (e.kind === "yaw_damping") msg="交替转向平滑 · "+e.raw[2].toFixed(2)+" → "+e.adjusted[2].toFixed(2)+" rad/s";
        if (e.kind === "sfm_conflict") msg="定位不一致，未采用本次配准";
        if (e.kind === "exception") msg=e.error+" · "+e.file+" "+e.line;
        if (e.kind === "map_registered") msg = (e.source||"视觉")+" · 历史路线 " + e.reference.slice(0,8) + " · 对齐 " + e.pairs.length + " 处" + (e.odometry_gap?" · 里程延续 "+e.odometry_gap+" 帧":"");
        if (e.kind === "stall_observe") msg = "平移停滞 · 先在原位核对 " + e.identity;
        if (e.kind === "arc_blend") msg = "近段转向融合 · 角速度 " + e.raw[2].toFixed(2) + " → " + e.adjusted[2].toFixed(2) + " rad/s";
        if (e.kind === "registered_return") msg = "返程采用历史通路 · 参考线 " + e.original_m.toFixed(2) + " → " + e.planned_m.toFixed(2) + " 米";
        if (e.kind === "return_loop_removed") msg = "返程去除重叠段或微小折线 · 参考线 " + e.original_m.toFixed(2) + " → " + e.planned_m.toFixed(2) + " 米";
        if (e.kind === "face_plan") msg = "面向地点 " + e.node + " · " +
          ({initial:"出发航向",rays:"本次多视角估计",visit:"到访位置",registered_visit:"历史位置配准"}[e.source] || "地图估计") +
          " · " + (e.degrees >= 0 ? "左" : "右") + "转约 " + Math.abs(e.degrees).toFixed(1) + "°";
        if (e.kind === "face_verified") msg = "已停稳 · 与估计方位相差 " + Math.abs(e.error_deg).toFixed(1) + "°";
        if (e.kind === "explore_view") msg="观察未探索分支 · "+(e.degrees>0?"左":"右")+Math.abs(e.degrees)+"° · 剩余 "+e.remaining+" 个方向";
        if (e.kind === "route_reconnect") msg="重新接入路线 · "+(e.source||"视觉复核")+" · 帧 "+e.frames.join("、");
        if (e.kind === "instance_trace") {
          const reason = {flow:"光流不符",score:"置信度低",edge:"边缘或遮挡",gap:"采样中断",image:"图像无效",complete:"样本结束",unavailable:"跟踪器不可用"}[e.end] || "跟踪结束";
          msg = "停车后连续跟踪 "+e.track.length+" / "+e.frames+" 帧 · "+reason+" · "+e.ms+" ms";
          if(e.recovered?.length) msg+=" · 重新找到 "+e.recovered.length+" 张候选参照";
        }
        if (e.kind === "endpoint_check") msg = "停车近景核对 · " + (e.tracked ? "采用跟踪参照 · " : "") + e.evidence;
        if (e.kind === "arrival_rejected") msg = "到达核验未通过 · " + e.reason;
        if (e.kind === "landmark_lock") msg = "本段目标 · " + e.identity;
        if (e.kind === "landmark_support") msg = "DINOv2 目标区域相似度 · " + e.score;
        if (e.kind === "landmark_conflict") msg = "地标冲突 · " + e.reason + " · 本次候选 " + (e.candidate || "未见");
        if (e.kind === "arrival_check") msg = "独立核验 · " + e.goal + " · " +
          ({near:"近处", distant:"远处", absent:"未见目标", uncertain:"不确定"}[e.proximity] || "不确定");
        if (e.kind === "verified") msg = "第 " + e.completed + " 段原始核验 · 地点 " + e.node + " · " + e.goal;
        if (e.kind === "status") msg = e.message;
        if (e.kind === "sighting") msg = "提前记住第 " + (e.target_step + 1) + " 段目标 · 横坐标 " + e.image_x + "/1000";
        if (e.kind === "visual_stop") msg = "本段结束，停车复核地标";
        if (e.kind === "step") msg = e.mode + " · " + e.goal;
        if (e.kind === "backtrack") msg = "沿原路返回路口 " + e.node;
        if (e.kind === "rejoin") msg = "已返回路口 " + e.node + "，继续探索";
        if (e.kind === "blocked") msg = "受阻 " + e.edge.join(" → ") + (e.alternate.length ? " · 备选 " + e.alternate.join(" → ") : " · 没有已知备选");
        if (e.kind === "link_down") msg = e.interface + " 链路中断";
        if (!msg) continue;
        const p = document.createElement("p");
        p.textContent = e.at.slice(11, 19) + " · " + msg;
        list.append(p);
      }
      const details = document.createElement("details");
      const summary = document.createElement("summary");
      summary.textContent = "预测与底盘请求明细（速度单位 m/s、m/s、rad/s）";
      details.append(summary);
      details.ontoggle = () => {
        if (!details.open || details.childElementCount > 1) return;
        for (const e of events) {
          let text;
          if (e.kind === "prediction")
            text = "预测 " + (e.prediction.stop ? "STOP" : e.prediction.speed.join(" / ")) + " · 帧龄 " + e.age_ms + " ms";
          if (e.kind === "request")
            text = (e.controller ? "里程纠偏 " : "请求 ") + e.speed.join(" / ") + (e.trial ? " · 记录 " + e.trial.slice(0, 8) : "");
          if (e.kind === "route_stop")
            text = "停车复核 · 路标 " + e.frame + " · 距终点约 " + e.goal_distance_m.toFixed(2) + " m";
          if (!text) continue;
          const line = document.createElement("p");
          line.textContent = e.at.slice(11, 23) + " · " + text;
          details.append(line);
        }
      };
      if (n("prediction") || n("request")) list.append(details);
      list.scrollTop = list.scrollHeight;
      if (events.at(-1)?.kind !== "finish") return;
      const data = await api("assess/" + picker.value);
      if (id !== historySerial) return;
      showFieldResult(data);
      $("#fieldTask").value = data.task || "unknown";
      $("#fieldSetting").value = data.setting || "unknown";
      $("#fieldCollision").value = data.collision==null?"":data.collision?"yes":"no";
      $("#fieldOutcome").value = data.outcome || "unknown";
      $("#takeovers").value = data.interventions ?? "";
      $("#referenceMeters").value = data.reference_m ?? "";
      $("#fieldNote").value = data.note || "";
      $("#assessmentStatus").textContent = "仅保存标注，不发送动作";
      predictions = events.filter(e => e.kind === "prediction");
      corrections = new Map((data.corrections || []).map(x=>[x.index,x.action]));
      sample.max = predictions.length;
      sample.value = 1;
      $("#correctFrame").hidden = predictions.length === 0;
      form.hidden = false;
    } catch (err) {
      if (id === historySerial) $("#fieldResult").textContent = err.message;
    }
  }
  picker.onchange = loadEvents;
  async function history(s) {
    const key = JSON.stringify([s.site, s.active, s.version]);
    if (key === historyKey) return;
    historyKey = key;
    const id = ++historySerial;
    $("#fieldEvents").replaceChildren();
    $("#fieldCount").textContent = "";
    resetAssessment();
    picker.hidden = true;
    $("#fieldResult").textContent = s.active ? "任务结束后可查看回放。" : "当前场地暂无新版实机记录。";
    if (s.active) return;
    try {
      const items = await api("field-runs");
      if (id !== historySerial || !items.length) return;
      picker.replaceChildren(...items.map(({run, first}) =>
        new Option(first.at.slice(5,16).replace("T"," ") + " · " + first.text, run)));
      $("#fieldCount").textContent = "最近 " + items.length + " 次";
      picker.hidden = false;
      loadEvents();
    } catch (err) {
      if (id === historySerial) $("#fieldResult").textContent = err.message;
    }
  }
  function draw(s) {
    if (!showing()) return;
    if (state && s.version !== state.version) clearMonitor();
    state = s;
    refreshSpatial(s,routePicker.value);
    $("#stop").disabled = false;
    $("#linkCamera").textContent = s.connected ? "断开相机" : "连接相机";
    $("#linkCamera").disabled = s.readonly;
    $("#cameraAge").textContent =
      s.interface +
      (s.carrier === false ? " · 链路中断" : "") +
      " · " +
      (s.age == null
        ? s.connected
          ? "等待画面"
          : "未连接"
        : s.age + " ms 前取帧");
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
    $("#driveZone").hidden = !s.enabled && !s.trial_only;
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
      ? "运行中 · 停止请点右上角或按 Esc"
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
      s.active || s.readonly;
    feedback(s);
    demos(s);
    if (s.active) $("#reviewBox").hidden = true;
    listRoutes(s);
    showRoute(s);
    history(s);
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
    $("#siteLabel").textContent = s.site + " · " + s.graph.nodes.length + " 处";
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
            cloud.model +
            "　·　" +
            (cloud.ms / 1000).toFixed(2) +
            " 秒";
    }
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
    $("#liveLog").textContent = [...s.log].reverse().join("\n");
    $("#liveSteps").replaceChildren(
      ...s.steps.map((k, i) =>
        el(
          "li",
          (i < s.index ? "✓ " : "") + k.goal,
          i === s.index ? "selected" : "",
        ),
      ),
    );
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
      for (const img of all("#places img")) URL.revokeObjectURL(img.src);
      $("#places").replaceChildren(
        ...s.graph.nodes.map((n) => {
          const d = el("div", ""),
            img = el("img", "");
          img.alt = "地点 " + n.id;
          d.append(
            img,
            document.createTextNode(
              (s.current === n.id ? "● " : "") + n.id + " · " + n.name,
            ),
          );
          fetch("/api/place/" + n.id, { headers })
            .then((r) => (r.ok ? r.blob() : null))
            .then((b) => {
              if (b && img.isConnected) img.src = URL.createObjectURL(b);
            })
            .catch(() => {});
          return d;
        }),
      );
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
  }
  function hideFrame() {
    $("#feed").hidden = true;
    $("#feed").removeAttribute("src");
    if (currentURL) URL.revokeObjectURL(currentURL);
    currentURL = null;
  }
  async function frame() {
    if (!showing() || !state?.connected || fetching) return;
    fetching = true;
    try {
      const r = await fetch("/api/frame", {
        headers,
        signal: AbortSignal.timeout(1100),
      });
      if (!r.ok) throw Error();
      const blob = await r.blob();
      if (!showing() || !state.connected) return;
      const old = currentURL;
      currentURL = URL.createObjectURL(blob);
      $("#feed").src = currentURL;
      $("#feed").hidden = false;
      frameAt = performance.now();
      if (old) URL.revokeObjectURL(old);
    } catch {
      hideFrame();
      release();
    } finally {
      fetching = false;
    }
  }
  async function refresh() {
    if (!showing() || reading) return;
    reading = true;
    const n = serial;
    try {
      const s = await api("live");
      if (serial === n) draw(s);
    } catch {
      release();
      hideFrame();
      $("#liveStatus").textContent = "控制台失联，请检查设备";
      $("#authorize").disabled = true;
    } finally {
      reading = false;
    }
  }
  async function send(action, site = "") {
    if (!state && action !== "stop") return;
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
      if (action === "site") $("#siteName").value = "";
    } catch (e) {
      warn(e.message);
      refresh();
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
      monitor ||
      !state.driving ||
      !state.run_ready ||
      state.version !== confirmedVersion ||
      !currentURL ||
      performance.now() - frameAt > 750
    )
      return;
    const version = state.version;
    $("#authorize").disabled = true;
    function beat(action) {
      if (
        !showing() ||
        document.hidden ||
        !currentURL ||
        performance.now() - frameAt > 750 ||
        state.version !== version
      )
        return release();
      api("live", { action, sent_ms: Date.now(), pulse: ++pulse, version })
        .then((s) => {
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
          if (state.version === version) release();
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
        "清除「" + state.site + "」的全部地点图片、路线、示范与训练结果？此操作不可撤销。",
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
  window.stopLive = () => send("stop");
  window.refreshLive = () => {
    $("#stop").disabled = false;
    refresh();
  };
  window.leaveLive = () => {
    release();
    hideFrame();
    if (state?.active && !state.readonly) send("stop");
  };
  setInterval(refresh, 550);
  setInterval(frame, 200);
})();
