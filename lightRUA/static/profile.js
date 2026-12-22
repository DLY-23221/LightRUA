"use strict";
// Reuse the selected local replay. The export contains timing and skill names
// only. Keep overlapping cloud, inference and controller spans on separate tracks.
function missionTiming(events) {
  const timed = events.filter(e => Number.isFinite(e.t));
  if (!timed.length) return null;
  const start = timed[0].t, end = timed.at(-1).t;
  const rows = [], traceEvents = [], skills = new Map();
  const tracks = ["Mission", "Open-RUA", "Qwen", "LightNav", "Registration", "LoTIS", "Control"];
  tracks.forEach((name, tid) => traceEvents.push({
    ph:"M", name:"thread_name", pid:1, tid:tid+1, args:{name}
  }));
  function span(tid, name, t, ms) {
    if (!(ms >= 0 && Number.isFinite(ms))) return;
    const finish = Math.round((t-start)*1e6);
    const ts = Math.max(0, finish-Math.round(ms*1e3));
    traceEvents.push({ph:"X", name, pid:1, tid, ts, dur:Math.max(1,finish-ts)});
  }
  const metrics = new Map();
  function sample(label, value) {
    if (!Number.isFinite(value) || value < 0) return;
    if (!metrics.has(label)) metrics.set(label, []);
    metrics.get(label).push(value);
  }
  let row, lastCommand, navigating = false;
  function close(t) {
    if (!row) return;
    row.elapsed = Math.max(0, t-row.t);
    span(1, row.label, t, 1000*row.elapsed);
  }
  for (const e of timed) {
    if (!row || e.kind === "step") {
      close(e.t);
      row = {t:e.t, label:e.kind === "step" ? "第 " + (e.step+1) + " 段" : "准备",
        calls:0, cloud:0, predictions:0, recoveries:0, local:0};
      rows.push(row);
    }
    if (e.kind === "segment") navigating = e.task === "vlnce";
    if (e.kind === "segment_end") navigating = false;
    if (["segment","segment_end","brake","route_stop"].includes(e.kind)) lastCommand = undefined;
    if (navigating && e.kind === "request") {
      const now = e.speed?.some(v => v !== 0) ? e.t : undefined;
      if (now > lastCommand) sample("指令间隔", (now-lastCommand)*1000);
      lastCommand = now;
    }
    switch (e.kind) {
      case "cloud":
        row.calls++;
        row.cloud += Number.isFinite(e.ms) ? e.ms : 0;
        span(3, e.tool, e.t, e.ms);
        break;
      case "prediction":
        row.predictions++;
        if (navigating) {
          sample("取帧到预测",e.age_ms);
          sample("引擎",e.prediction?.ms);
          sample("引擎外",e.age_ms-e.prediction?.ms);
          sample("选帧时帧龄",e.picked_age_ms);
          sample("准备",e.prepare_ms);
          sample("本机往返",e.roundtrip_ms);
          if(e.history_count) sample("历史补帧",e.history_ms);
        }
        span(4, "prediction", e.t, e.prediction?.ms);
        break;
      case "rua_tool":
        if (e.phase === "started") skills.set(e.execution, e.t);
        else if (skills.has(e.execution)) {
          span(2, e.skill, e.t, (e.t-skills.get(e.execution))*1000);
          skills.delete(e.execution);
        }
        break;
      case "instance_trace": span(5, "NanoTrack + LK", e.t, e.ms); break;
      case "registration_cost": span(5, "ORB + PnP", e.t, e.ms); break;
      case "fusion": span(6, "LoTIS", e.t, e.result?.ms); break;
      case "grid_replan":
      case "replan": row.recoveries++; break;
      case "route_dispatch": row.local++; break;
      case "request": case "brake": case "verified": case "route_stop":
        span(7, e.kind, e.t, 0); break;
    }
  }
  close(end);
  const order = ["取帧到预测","引擎","引擎外","选帧时帧龄","准备","本机往返","历史补帧","指令间隔"];
  const p95 = order.filter(label => metrics.has(label)).map(label => {
    const values = metrics.get(label);
    values.sort((a,b) => a-b);
    const pos=.95*(values.length-1), i=Math.floor(pos);
    return label+" "+Math.round(values[i]+(values[Math.ceil(pos)]-values[i])*(pos-i));
  });
  return {rows, total:end-start, traceEvents, p95};
}

function renderTiming(events, run) {
  const target = document.querySelector("#fieldTiming");
  target.replaceChildren();
  const stats = missionTiming(events);
  target.hidden = !stats;
  if (!stats) return;
  const title = document.createElement("summary");
  const cloud = stats.rows.reduce((sum,r) => sum+r.cloud,0)/1000;
  title.textContent = "分段耗时 · 全程 " + stats.total.toFixed(1) + " s · 千问累计 " + cloud.toFixed(1) + " s";
  const table = document.createElement("table");
  table.setAttribute("aria-label","实机分段性能");
  function line(values, header=false) {
    const tr = table.insertRow();
    for (const v of values) {
      const el = document.createElement(header ? "th" : "td");
      el.textContent = v;
      tr.append(el);
    }
  }
  line(["阶段","用时 s","千问次 / s","预测","恢复","本机选路"], true);
  for (const r of stats.rows) {
    line([r.label,r.elapsed.toFixed(1),r.calls+" / "+(r.cloud/1000).toFixed(1),r.predictions,r.recoveries,r.local]);
  }
  const save = document.createElement("button");
  save.className = "soft";
  save.textContent = "导出 Perfetto 时间线";
  save.onclick = () => {
    const file = new Blob([JSON.stringify({traceEvents:stats.traceEvents})],{type:"application/json"});
    const link = document.createElement("a");
    link.download = "timing-"+run.slice(0,8)+".json";
    link.href = URL.createObjectURL(file);
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href),1000);
  };
  const note = document.createElement("p");
  note.className = "caption";
  note.textContent = "各段包含停车等待。千问按请求累计，可能与本机处理重叠。导出仅含相对时间和事件名称。";
  target.append(title,table);
  if (stats.p95.length) {
    const metrics = document.createElement("p");
    metrics.className="caption";
    metrics.textContent="LightNav 各项 P95（毫秒） · "+stats.p95.join(" · ")+
      "。指令间隔只统计同段连续非零请求。引擎外含帧等待、准备和通信。";
    target.append(metrics);
  }
  target.append(note,save);
}
