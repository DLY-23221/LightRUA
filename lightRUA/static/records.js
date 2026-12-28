"use strict";
const records = (() => {
  let state, openedRun;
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
  routePicker.onchange = () => showRoute(state);
  $("#showOnMap").onclick = () => {
    field.mapRoute(routePicker.value);
    page("live");
  };
  async function listRoutes(s) {
    const key = JSON.stringify([s.site, s.active, s.route_key]);
    if (key === routeListKey) return;
    routeListKey = key;
    routePicker.hidden = $("#showOnMap").hidden = true;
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
      routePicker.hidden = $("#showOnMap").hidden = false;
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
  const states = {
    failed:"动作未完成", interrupted:"中断", pending:"待核验", verified:"已核验",
    needs_observation:"待观察", goal_interrupted:"中断", candidate_seen:"已看到候选", verification_pending:"等待到达核验",
    route_observed:"已重新观测路线", needs_recovery:"需要重新规划", conflict:"身份冲突", searching:"继续搜索", person_seen:"看到跟随目标",
    sampling:"采集新视角", pixel_seen:"画面出现线索", revisiting:"再次经过已搜索区域", sweeping:"原地改变视角", surveying:"正在搜索",
    uncertain:"目标进度待定", search_detour:"正在调整搜索方向", on_track:"正在接近", approaching:"视觉接近",
    turning:"调整朝向", stalled:"平移停滞", deviating:"偏离估计位置",
    overshot:"可能经过目标", edge_lost:"目标移出视野",
    new_view:"获得新视角", reacquired:"再次看到候选", unchanged:"没有新证据",
    absent:"未安装底图", disabled:"底图导航已关闭", invalid:"底图校验未通过",
    loading:"正在加载", ready:"底图就绪", loaded:"已配准并载入",
    few_fixes:"等待更多定位帧", stale:"定位已过期", inconsistent:"多帧定位不一致",
    residual:"配准误差过大", unavailable:"缺少匹配底图", site:"场地不同",
    version:"地图版本不符", outside:"地图范围外"
  };
  const actions = {scan_left:"左转观察",scan_right:"右转观察",retreat:"退至观察位",restart_leg:"回到本段起点"};
  const planNames = {navigate:"接近目标", route_follow:"沿地图路线导航", explore:"探索"};
  function describeView(choice) {
    const cues = {registered_view:"历史观察位", candidate_pixel:"本帧疑似目标", opening:"当前画面分支",
      departure:"离站方向", edge:"视野边缘", coverage:"搜索覆盖", fork:"未搜索路口", fork_view:"回到路口后未探索的方向", recent_pixel:"近期目标方位",
      dense_sector:"稠密地图", survey_view:"场地地图", candidate:"历史候选", local:"本段视觉线索", aligned:"已配准地图"};
    return (cues[choice.source] || "现场线索") + " · " + (choice.degrees > 0 ? "向左" : choice.degrees<0 ? "向右" : "当前方向") + Math.abs(choice.degrees) + "°";
  }
  async function showEvidence(id) {
    const box = $("#evidenceSummary");
    const d = await api("evidence/" + picker.value);
    if (id !== historySerial) return;
    const lines = [];
    if (d.loaded != null) lines.push("地图载入 " + d.loaded + " 次 · 选用新增地面 " + d.paths + " 次 · 里程经过 " + d.crossings + " 格");
    if (d.reacquired != null) lines.push("恢复观察 · 找回候选 " + d.reacquired + " 次 · 新视角 " + d.views + " 次 · 无变化 " + d.unchanged + " 次");
    if (d.prefetch != null) lines.push("后台检索复用 " + d.prefetch + " 次 · 同帧复用 " + d.reused + " 次");
    if (d.ranked != null) lines.push("历史经验参与排序 " + d.ranked + " 次 · 本次可用经验 " + d.examples.length + " 条");
    if (d.reports || d.resolved || d.commits) lines.push("执行报告 " + d.reports + " 份 · 已观察 " + d.resolved + " 份 · 接续计划 " + d.resumed + " 次 · 到访核验 " + d.commits + " 次");
    if (d.reflections) lines.push("已检索历史观察经验 " + d.reflections + " 次");
    if (d.fork_changes) lines.push("连续搜索后改选路口 " + d.fork_changes + " 次");
    if (d.checks) lines.push("进度判断 " + d.checks + " 次 · 有估距 " + (d.checks - d.missing_distance) + " 次 · 目标进度待定 " + d.uncertain + " 次 · 触发调整 " + d.reviews + " 次");
    if (d.coverage_active) lines.push("搜索监测 " + d.coverage_active + " 帧 · 重复视角 " + d.overlaps + " 帧");
    if (d.skill_probes) lines.push("技能计划就绪 " + d.skill_ready + " / " + d.skill_probes + " 次");
    if (d.failed) lines.push("恢复动作未完成 " + d.failed + " 次");
    if (d.prepared_requests) lines.push("后台预取请求 " + d.prepared_requests + " 次 · 采用技能计划 " + d.prepared + " 次");
    if (d.local_range || d.cloud_range) lines.push("停车核验 · 本地估距 " + d.local_range + " 帧 · 云端判断远近 " + d.cloud_range + " 帧");
    if (d.continuity) lines.push("近景连续匹配 " + d.continuity + " 帧 · 本地复用目标身份");
    if (d.pivots || d.scan_extensions) lines.push("离站转向去除微小平移 " + d.pivots + " 次 · 扩大观察范围 " + d.scan_extensions + " 次");
    if (d.detail_plans) lines.push("近景重定位 " + d.detail_plans + " 次 · 后续核验通过 " + d.detail_recovered + " 段");
    if (d.detours || d.map_rejected) lines.push("绕行候选 " + d.detours + " 次 · 排除历史图层 " + d.map_rejected + " 次");
    if (d.prepared && !d.prepared_requests) lines.push("复用后台计划 " + d.prepared + " 次");
    if (d.route_priors) lines.push("通路经验参与排序 " + d.route_priors + " 次");
    if (d.high_calls) lines.push("深度思考 " + d.high_calls + " 次 · 请求用时合计 " + (d.high_ms/1000).toFixed(1) + " 秒" +
      (d.high_usage ? " · 已报告推理 Token " + d.high_tokens : ""));
    if (d.low_calls) lines.push("低档思考 " + d.low_calls + " 次 · 请求用时合计 " + (d.low_ms/1000).toFixed(1) + " 秒" +
      (d.reported_usage ? " · 已报告推理 Token " + d.thinking_tokens : ""));
    box.replaceChildren(el("strong","执行证据"));
    if (d.checks && Number.isFinite(d.missing_distance)) {
      const stats = el("div", "", "decisionStats");
      for (const [title, value] of [
        ["有效估距", (d.checks - d.missing_distance) + " / " + d.checks],
        ["进度待定", d.uncertain], ["触发调整", d.reviews]
      ]) {
        const metric = el("div", title);
        metric.append(el("b", value ?? "—"));
        stats.append(metric);
      }
      box.append(stats);
    }
    for (const row of d.episodes) {
      const station = row.node ? " · 地点 " + row.node : "";
      box.append(el("p", "第 " + (row.step+1) + " 段 · " + row.goal + " · " + (states[row.result] || row.result) + station));
      lines.push("第 " + (row.step+1) + " 段 · 模型停止 " + row.stops + " 次 · 冲突 " + row.conflicts + " 次 · 重规划 " + row.replans + " 次");
    }
    for (const row of d.routes) lines.push("实走通路 " + row.a + " → " + row.b + " · " + row.distance.toFixed(2) + " m · 已纳入经验");
    for (const row of d.examples) lines.push("第 " + (row.step+1) + " 段 · " + actions[row.strategy] + " · " + states[row.effect]);
    if (lines.length) {
      const detail = el("details", "");
      detail.append(el("summary", "查看全部指标"), lines.join("\n"));
      box.append(detail);
    }
    box.hidden = box.childElementCount === 1;
  }
  function resetAssessment() {
    $("#evidenceSummary").hidden = true;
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
        exclude_learning:$("#excludeLearning").checked, setting:$("#fieldSetting").value, outcome:$("#fieldOutcome").value,
        collision: ({"":null,yes:true,no:false})[$("#fieldCollision").value],
        interventions: takeovers.value === "" ? null : Number(takeovers.value),
        reference_m: reference.value === "" ? null : Number(reference.value),
        note:$("#fieldNote").value, corrections:Array.from(corrections, ([index,action])=>({index,action}))};
      await api("assess", submitted);
      if (id === historySerial) {
        msg.textContent = "已保存到当前场地";
        showFieldResult(submitted);
        showEvidence(id).catch(() => {
          if (id === historySerial) $("#evidenceSummary").hidden = true;
        });
      }
    } catch (e) { if (id === historySerial) msg.textContent = e.message; }
  };
  form.oninput = () => { $("#assessmentStatus").textContent = "尚未保存"; };
  async function loadEvents() {
    if (!picker.value) return;
    openedRun = picker.value;
    $("#fieldTiming").hidden = true;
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
          page("live");
          openPane("mission");
          countGoal();
          $("#goal").focus();
        };
      }
      const n = (kind) => events.filter((e) => e.kind === kind).length;
      const controls = events.filter(e => e.kind === "request" &&
        typeof e.local_tracking === "boolean" && e.speed?.some(v => v !== 0));
      const gaps = controls.filter(e => e.gap_ms > 0);
      const cadence = controls.length ? "本地续跟 " +
        controls.filter(e => e.local_tracking).length + " 次 · 指令空档 " +
        gaps.length + " 次 / " + gaps.reduce((sum, e) => sum + e.gap_ms, 0) + " ms · " : "";
      originalResult = $("#fieldResult").textContent =
        "任务 " + picker.value.slice(0, 8) + " · " + (events[0].text || "") + " · " +
        n("cloud") + " 次云端请求 · " + n("prediction") + " 次预测 · " + cadence +
        (events.at(-1).missing_final_heading ? "缺少返程后朝向核验 · 旧版记录为完成" :
          events.at(-1).kind === "finish" ? events.at(-1).message : "记录未结束");
      let brakeFrame = 0;
      for (const e of events) {
        let msg;
        if (e.kind === "front_frame" && e.available) {
          const index = ++brakeFrame;
          const panel = document.createElement("details");
          panel.append(el("summary", e.at.slice(11,19) + " · 查看制动触发帧"));
          panel.ontoggle = async () => {
            if (!panel.open || panel.childElementCount > 1 || id !== historySerial) return;
            const content = el("span", "读取中…");
            panel.append(content);
            try {
              const response = await fetch("/api/observation/" + picker.value + "/" + index + "?source=front_frame", {headers});
              if (!response.ok) throw Error();
              const blob = await response.blob();
              if (id !== historySerial) return;
              const img = new Image();
              img.alt = "近场制动时的前视画面";
              const url = URL.createObjectURL(blob);
              img.onload = img.onerror = () => URL.revokeObjectURL(url);
              img.src = url;
              content.replaceChildren(img);
            } catch {
              content.textContent = "当前无法读取制动帧";
            }
          };
          list.append(panel);
        }
        if (e.kind === "subgoal") msg = "第 " + (e.step+1) + " 段 · " + e.goal;
        if (e.kind === "dense_layer") msg = "稠密地图 · " + (states[e.reason] || e.reason);
        if (e.kind === "dense_comparison") {
          const why = {detour:"原路径与底图冲突，发现绕行候选",origin_conflict:"当前位置和地图冲突",endpoint_conflict:"停靠位置和地图冲突",disconnected:"地面不连续",no_gain:"无明显距离优势",shorter:"候选路线更短",connection:"发现新连接"};
          msg = "捷径比较 · " + why[e.reason] + " · 原路线 " + (e.baseline_m?.toFixed(1) ?? "—") + " m · 候选 " + (e.candidate_m?.toFixed(1) ?? "—") + " m";
        }
        if (e.kind === "dense_path") msg = "本次规划经过 " + e.new_cells + " 个新增地面栅格";
        if (e.kind === "dense_alignment_lost") msg = "底图定位失效，重新定位";
        if (e.kind === "instance_conflict") msg = "历史位置或目标实例存在冲突，暂不采用";
        if (e.kind === "progress_review") msg = "执行反馈 · " + states[e.state] + " · 转交重新观察";
        if (e.kind === "execution_resolution") msg = "实况反馈 · " + states[e.status];
        if (e.kind === "look_turn") msg = "转向观察完成 · " + describeView(e);
        if (e.kind === "execution_commit") msg = "执行反馈 · 已核验到访";
        if (e.kind === "search_choice") msg = "观察计划 · " + describeView(e);
        if (e.kind === "experience_loaded") msg = "已检索此前 " + e.runs.length + " 趟任务的观察结果";
        if (e.kind === "plan_resumed") msg = "新画面符合条件 · 接续" + planNames[e.skill];
        if (e.kind === "decision_prepared") msg = "复用后台计划 · " + planNames[e.skill];
        if (e.kind === "orientation_verified") msg = "转向与停稳已核验";
        if (e.kind === "dense_conflict") msg = "备选路径与已配准底图不符";
        if (e.kind === "route_prior") msg = "通路经验 · " + e.edges.map(x=>x.a+" → "+x.b+"（"+x.runs.length+" 趟）").join("、");
        if (e.kind === "execution_report") msg = "分段反馈 · " + states[e.state] + " · 待核验";
        if (e.kind === "recovery_evidence") msg = actions[e.strategy] + " · " + states[e.effect];
        if (e.kind === "recovery_rank" && Object.keys(e.scores).length)
          msg = "恢复经验 · " + Object.values(e.source_runs).flat().map(run=>run.slice(0,8)).join("、");
        if (e.kind === "segment") msg = e.instruction;
        if (e.kind === "cloud")
          msg = [e.model, e.effort==="high" ? "深度思考" : e.effort==="low" && "低档思考", e.ms + " ms", e.error, e.answer?.action, e.answer?.evidence,
            e.guide && "目标帧 " + e.guide.frame].filter(Boolean).join(" · ");
        if (e.kind === "edge_reframe") msg = "目标靠近视野边缘 · 按原目标方位重新取景";
        if (e.kind === "edge_unpaired") msg = "等待同步的位姿与画面";
        if (e.kind === "recovery_preference") msg = "采纳恢复建议 · 优先向" + (e.choice==="scan_left" ? "左" : "右") + "观察";
        if (e.kind === "mission_suspended") msg = "保留任务进度 · " + e.reason;
        if (e.kind === "goal_context") msg = "当前目标 · " + e.summary;
        if (e.kind === "active_observation") msg = "主动换视角 · " + (e.strategy === "scan_left" ? "向左" : "向右");
        if (e.kind === "recovery_exhausted") msg = "已保留进度 · " + e.reason;
        if (e.kind === "front_brake") {
          const pivot = e.rejected?.length === 3 && !e.rejected[0] && !e.rejected[1];
          msg = (e.level === "stop" ? "本地近场制动" : "前视数据失效 · " + e.level) +
            (pivot ? " · 中断原地转向" : " · 撤销当前动作");
        }
        if (e.kind === "front_clear") msg = "停稳后连续 " + e.samples.length + " 帧近场恢复，等待新观测";
        if (e.kind === "front_replan") msg = "重新规划 · " + (Number.isFinite(e.residual_deg) ?
          "按实测航向剩余 " + e.residual_deg + "°" : e.action === "change_approach" ?
          "原地反复制动，检查目标和其他观察位置" : e.action === "reorient" ? "重新计算转角" : "从停车位置重新定位");
        if (e.kind === "front_deferred" || e.kind === "alignment_deferred") msg = "恢复未执行 · " + e.reason;
        if (e.kind === "route_alignment") msg = "路线对准 · 剩余角差 " + e.error_deg + "° · " +
          (e.stalled ? "未收敛，重选路线" : e.gain_deg >= 0 ? "缩小 " + e.gain_deg + "°" : "增大 " + -e.gain_deg + "°");
        if (e.kind === "route_recovery") msg = e.reason + " · " + e.action;
        if (e.kind === "link_wait") msg = e.reason + " · 等待恢复";
        if (e.kind === "link_restored") msg = "通信恢复 · " + (e.new_frame ? "重新定位剩余路线" : "继续当前目标");
        if (e.kind === "replan_result") msg = "恢复 · " + e.strategy + " · " + e.result;
        if (e.kind === "endpoint_policy") msg = "停车核验 · " + (e.source==="semantic" ? "分别辨认目标与远近" : e.source==="track_alignment" ? "本地配准停车前后的目标区域" : "本地估距，云端核对身份");
        if (e.kind === "endpoint_policy" && e.source === "foreground") msg="LightNav 停止与近景位置一致 · 核对本体";
        if (e.kind === "endpoint_geometry_lost") msg = "停靠配准丢失或位置冲突 · 保留进度";
        if (e.kind === "endpoint_continuity") msg = "新画面连续匹配 · 本地复用目标身份";
        if (e.kind === "departure_pivot") msg = "离站转向 · 已去除微小平移";
        if (e.kind === "departure_conflict") msg = "旧版离站拦截 · 预测方向与上一站重叠";
        if (e.kind === "departure_shared") msg = "离站方向与上一站重叠 · 仅记录方位，按当前观测控制";
        if (e.kind === "departure_flank") msg = "离站轨迹朝向" + (e.side === "left" ? "左" : "右") + "侧近障，重新选向";
        if (e.kind === "recovery_switch") msg = "原观察方向未取得进展 · 改向" + (e.strategy === "scan_left" ? "左" : "右") + "侧观察";
        if (e.kind === "approach_switch") msg = "重选接近方式 · 保留当前目标";
        if (e.kind === "scan_extended") msg = "未找到目标，向" + (e.degrees < 0 ? "右" : "左") + "扩大观察范围";
        if (e.kind === "stop_projection" && e.source==="motion_scale") msg = "视觉尺度与里程估距约 " + e.range_m.toFixed(1) + " 米";
        if (e.kind === "endpoint_recovery") msg = "近景重定位 · " + ({planned:e.view==="full"?"高分辨率全景观察":"重新取景并提取局部细节",aligned:"本帧一致，等待独立核验",unresolved:"证据仍不足"})[e.result];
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
        if (e.kind === "endpoint_check") {
          const identity = e.identity === true ? "已辨认原目标" : e.identity === false ? "未辨认出原目标" : "目标身份待核实";
          const proximity = {near:"位于附近", distant:"仍有间隔", absent:"未见目标", uncertain:"远近未定"};
          const detail = e.distance ? identity+" · "+proximity[e.distance] : (e.tracked ? "采用跟踪参照" : "停车近景核对");
          msg = detail + " · " + e.evidence;
        }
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
        p.append(el("time", e.at.slice(11,19)), el("span",msg));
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
      $("#excludeLearning").checked = !!data.exclude_learning;
      if (events.some(e => ["subgoal","verified","step"].includes(e.kind))) showEvidence(id).catch(() => {});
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
    openedRun = null;
    picker.hidden = $("#restoreRoute").hidden = $("#fieldTiming").hidden = true;
    picker.replaceChildren();
    $("#recentRuns").replaceChildren();
    $("#fieldResult").textContent = s.active ? "任务结束后可查看回放。" : "当前场地暂无新版实机记录。";
    if (s.active) return;
    try {
      const items = await api("field-runs");
      if (id !== historySerial) return;
      if (!items.length) {
        $("#recentRuns").textContent = "当前场地还没有实机任务";
        return;
      }
      picker.replaceChildren(...items.map(({run, first}) =>
        new Option(first.at.slice(5,16).replace("T"," ") + " · " + first.text, run)));
      $("#fieldCount").textContent = "最近 " + items.length + " 次";
      picker.hidden = false;
      for (const {run,first} of items.slice(0,4)) {
        const button = el("button","");
        button.append(el("time",first.at.slice(5,16).replace("T","  ")), el("span",first.text));
        button.title = first.text;
        button.onclick = () => { picker.value = run; page("history"); };
        $("#recentRuns").append(button);
      }
      if (currentPage === "history") loadEvents();
    } catch (err) {
      if (id === historySerial) $("#fieldResult").textContent = err.message;
    }
  }
  return {
    states, describeView, planNames,
    update(s) {
      state = s;
      if (["live","history"].includes(currentPage)) history(s);
      if (currentPage === "history" && picker.value && picker.value !== openedRun) loadEvents();
      if (currentPage === "routes") {
        listRoutes(s);
        showRoute(s);
      }
    },
  };
})();
