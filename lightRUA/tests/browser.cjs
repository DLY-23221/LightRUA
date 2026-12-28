// Optional browser acceptance test on an isolated preview instance.
const { chromium } = require("playwright-core");
const custom = process.env.LIGHTRUA_CHROMIUM;
const headless = custom ? null : require("@sparticuz/chromium");
const shots = require("node:fs").mkdtempSync(require("node:path").join(require("node:os").tmpdir(), "lightrua-"));
const assert = require("node:assert/strict");
(async () => {
  const browser = await chromium.launch({
    args: custom ? [] : headless.args.filter((x) => x !== "--disable-web-security"),
    executablePath: custom || await headless.executablePath(),
    headless: true,
  });
  try {
    const page = await browser.newPage({
      viewport: { width: 1440, height: 920 },
    });
    const errors = [];
    page.on("pageerror", (e) => errors.push(e.message));
    page.on("pageerror", (e) => console.log("JS", e.message));
    page.on("response", (r) => {
      if (r.status() >= 400) console.log("HTTP", r.status(), r.url());
    });
    page.setDefaultTimeout(7500);
    const at = "2026-12-18T14:00:00";
    const first = { at, t:10, kind: "start", text: "返回展位" };
    await page.route("**/api/field-runs", (route) =>
      route.fulfill({ json: [{ run: "abcf", first }] }),
    );
    await page.route("**/api/field-runs/abcf", (route) =>
      route.fulfill({ json: [
        first, {at,t:11,kind:"step",step:0,mode:"Navigate",goal:"返回展位"},
        {at,t:12,kind:"cloud",tool:"observe",ms:530,model:"qwen4-max"},
        { at,t:12.2, kind:"segment",task:"vlnce",instruction:"靠近"},
        { at,t:12.3, kind:"departure_shared" },
        { at,t:12.4, kind:"request",speed:[0.1,0,0],local_tracking:false,gap_ms:40 },
        { at,t:12.5, kind:"request",speed:[0.1,0,0],local_tracking:true,gap_ms:0 },
        { at,t:13, kind: "prediction", prediction: {stop: true,ms:90}, age_ms: 120,prepare_ms:8,roundtrip_ms:95 },
        { at,t:13.1,kind:"instance_trace",end:"flow",ms:78,frames:24,track:[{}, {}, {}, {}] },
        { at, kind: "request", speed: [0.2, 0, 0], trial: "d123" },
        { at, kind: "arrival_rejected", reason:"尚未离开上一站" },
        { at, kind: "stall_observe", identity: "蓝色服务台" },
        { at, kind: "return_loop_removed", original_m: 10.72, planned_m: 6.97 },
        { at, kind: "status", message: "接近起点" },
        { at, kind: "front_brake", level:"stop", rejected:[0,0,-0.45] },
        { at, kind: "front_frame", available:true },
        { at, kind: "front_clear", samples:[1,2,3] },
        { at, kind: "front_replan", action:"realign", residual_deg:-78 },
        { at, kind: "recovery_switch", strategy:"scan_right" },
        { at, kind: "route_alignment", error_deg:78, gain_deg:33 },
        { at, kind: "face_plan", source: "visit", node: 2, degrees: -79 },
        { at, kind: "face_verified", error_deg: -2.1 },
        { at, kind: "checkpoint", draft: "恢复任务 abcf · 回到展位" },
        { at,t:14, kind: "finish", message: "待核对" },
      ] }),
    );
    let assessment={outcome:"failed",note:"第二段未执行"};
    await page.route("**/api/evidence/abcf",route=>route.fulfill({json:{
      episodes:[],routes:[],examples:[],checks:14,missing_distance:9,uncertain:10,reviews:0
    }}));
    await page.route("**/api/assess/abcf",route=>route.fulfill({json:assessment}));
    await page.route("**/api/assess",route=>{
      assessment=route.request().postDataJSON();
      return route.fulfill({json:{saved:true}});
    });
    await page.route("**/api/observation/abcf/1",route=>route.fulfill({status:204}));
    await page.route(/\/api\/observation\/abcf\/1\?source=front_frame$/,route=>route.fulfill({
      contentType:"image/svg+xml", body:'<svg xmlns="http://www.w3.org/2000/svg" width="40" height="24"/>'
    }));
    const requests = [];
    page.on("request", r => requests.push([r.method(), new URL(r.url()).pathname]));
    // Never run the interactive suite on the device console.
    const host = process.env.LIGHTRUA_PREVIEW_HOST;
    assert.ok(/^127\.0\.0\.1:\d{5}$/.test(host), "Run tests/browser_preview.py");
    await page.goto("http://" + host);
    assert.ok(await page.locator("#live").isVisible(), "start on the field workspace");
    await page.locator("#recentRuns button").first().waitFor();
    assert.ok(await page.locator("#spacePlot").isVisible());
    assert.ok(await page.locator("#authorize").isHidden());
    assert.ok(await page.locator("#liveDrive").isDisabled());
    await page.fill("#goal","测试任务");
    await page.click("[data-pane=diagnostics]");
    await page.locator("#inferenceStats").waitFor();
    await page.click("[data-pane=mission]");
    assert.equal(await page.inputValue("#goal"),"测试任务");
    await page.fill("#goal","");
    assert.ok(!requests.some(([method, url])=>method==="POST" || /field-runs\/|place\//.test(url)));
    await page.click("[data-page=control]");
    await page.locator("#network.online").waitFor();
    await page.screenshot({ path: shots+"/rua-desktop.png", fullPage: true });
    await page.locator("[data-case=room]").click();
    await page.click("#send");
    await page.locator("[data-action=pause]").click();
    await page.getByText("继续", { exact: true }).click();
    await page.getByText("取消", { exact: true }).click();
    await page.click("[data-case=follow]");
    await page.click("#send");
    await page.click("[data-action=lost]");
    await page.getByText("原地环视", { exact: true }).first().waitFor();
    await page.click("[data-action=found]");
    await page.fill("#control textarea", "转去跟随红衣人");
    await page.click("#send");
    await page.getByText("确认并跟随红衣人", { exact: true }).first().waitFor();
    await page.click("#stop");
    await page
      .locator("#status")
      .getByText("已停止", { exact: true })
      .waitFor();
    await page.click("#simHistory summary");
    await page
      .locator("#runs summary")
      .filter({ hasText: "转去跟随红衣人" })
      .first()
      .waitFor();
    await page.click("[data-page=connect]");
    await page.waitForFunction(
      () => document.querySelector("#sample").naturalWidth > 0,
    );
    let demoFixture = false;
    await page.route("**/api/live", async (route) => {
      const response = await route.fetch();
      const state = await response.json();
      if (state.site === "默认场地") state.route_key = 3;
      if (state.site === "默认场地") state.teaching.goals = [{goal:"绿植 → 灭火器 → 起点",n:2,report:"回放测试结果"}];
      if (demoFixture) state.teaching = {...state.teaching,stops:1,total:3,current_goal:"灭火器",leg_actions:9,active:true, synced:true, count:21, actions:9, labels:1,
        last_label:16, label_name:"visible", message:"同步采集中", dropped:0};
      return route.fulfill({ response, json: state });
    });
    const cloud=["ply","format ascii 1.0","element vertex 3","property float x","property float y",
      "property float z","property uchar red","property uchar green","property uchar blue","end_header",
      "0 0 0 40 80 120","1 1 0 255 255 255","2 1 .4 20 150 70",""].join("\n");
    await page.route("**/api/map-ply*",route=>route.fulfill({body:cloud,contentType:"application/octet-stream"}));
    let mapSite = "默认场地";
    await page.route("**/api/spatial*",route=>route.fulfill({json:{
      costmap:{bounds:[[0,0],[3,2]],cells:55,resolution:0.1,png:"data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="},
      site:mapSite,run:"abcf",active:true,robot:[2,1,0.5],track:[[0,0],[1,1],[2,1]],
      targets:[{goal:"蓝色柜台",xy:[3,2],ray:[1,0,.7],count:3,inliers:2},
        {goal:"东入口",xy:null,ray:[2,1,-.5],count:1}],
      paths:[{a:8,b:11,points:[[0,0],[1,1],[2,1]]}],nodes:[{id:8,xy:[0,0],name:"起点"}],
      plan:[[2,1],[2.7,1.3],[3,1.7]],plan_kind:"路线引导",aligned:1,clouds:[{run:"abcf",info:{points:100,registered:7,frames:9,stable:81,median_m:0.1},points:[[1,1],[2,2]]}]
    }}));
    await page.route("**/api/routes", (route) =>
      route.fulfill({json: [
        {run: "abcf", created: at, count: 3},
        {run: "dead", created: at, count: 1},
      ]}),
    );
    await page.route("**/api/route?run=dead", (route) =>
      route.fulfill({json: [{id: 7, x: 0, y: 0, yaw: 90, event: "start", node: 8}]}),
    );
    await page.route("**/api/route", (route) =>
      route.fulfill({
        json: [
          { id: 1, x: 0, y: 0, yaw: 0, event: "start", node: 15, run: "abcf" },
          { id: 2, x: 2, y: 0, yaw: -90, event: "turn" },
          { id: 3, x: 2, y: -2, yaw: -90, event: "place", node: 17 },
        ],
      }),
    );
    await page.route("**/api/route-review", async (route) => {
      assert.deepEqual(route.request().postDataJSON(), {run: "abcf", through: 2});
      await route.fulfill({json: { through: 2,
        lotis: {queries: 1, visible_frames: 1, behind_frames: 1},
        frames: {3: {dino: [2, 1.5], points: [{id: 1, x:.25, y:.4, behind:true, score:.9}]}}
      }});
    });
    await page.route("**/api/keyframe/*", async (route) => {
      const response = await route.fetch({
        url: new URL("/api/photo", page.url()).href,
      });
      await route.fulfill({ response });
    });
    await page.click("[data-page=live]");
    await page.locator("#spaceMap [data-robot]").waitFor();
    assert.equal(await page.locator("#spaceMap [data-target]").count(),2);
    assert.equal(await page.locator("#spaceMap [data-cloud]").count(),1);
    assert.ok(await page.locator("#mapBuild").isDisabled());
    await page.click("#mapScene");
    await page.locator("#space3d canvas").waitFor();
    await page.locator("#mapQuality").filter({hasText:"3 点"}).waitFor();
    await page.click("#mapFit");
    await page.click("#mapFlat");
    assert.ok(await page.locator("#space3d").isHidden());
    assert.ok(await page.locator("#spaceMap .leaflet-control-scale").isVisible());
    assert.match(await page.locator("#spaceCaption").innerText(),/10 cm/);
    assert.ok(await page.locator("#spaceMap .route-costmap").isVisible());
    assert.match(await page.innerText("#spaceInfo"),/蓝色柜台.*2.3.*\s东入口|蓝色柜台.*2.3/s);
    assert.match(await page.innerText("#spaceInfo"),/东入口.*仅方向/);
    await page.locator("#spacePanel").screenshot({path:shots+"/rua-space.png"});
    await page.click("#recentRuns button");
    await page.locator("#fieldSelect").waitFor();
    await page.locator("#fieldResult").filter({hasText: "1 次预测"}).waitFor();
    await page.locator("#fieldResult").filter({hasText: "现场判定失败"}).waitFor({timeout:3000});
    assert.match(await page.innerText("#fieldResult"), /第二段未执行.*原始判定.*待核对/);
    assert.match(await page.innerText("#fieldEvents"), /尚未离开上一站/);
    assert.match(await page.innerText("#fieldEvents"), /接近起点/);
    await page.locator("#evidenceSummary details").waitFor();
    assert.match(await page.innerText("#evidenceSummary"), /5 \/ 14/);
    await page.click("#evidenceSummary summary");
    assert.match(await page.innerText("#evidenceSummary"), /进度判断 14 次/);
    assert.doesNotMatch(await page.innerText("#evidenceSummary"), /undefined|NaN/);
    const details = await page.innerText("#fieldEvents");
    assert.match(details,/连续跟踪 4.*24.*光流/);
    assert.match(details, /原位核对 蓝色服务台/);
    assert.match(details, /10.72 → 6.97/);
    assert.match(details, /右转约 79.0°/);
    assert.match(details, /估计方位相差 2.1°/);
    await page.click("#fieldTiming summary");
    assert.match(await page.innerText("#fieldTiming"),/全程 4.0 s/);
    assert.match(await page.innerText("#fieldTiming"),/取帧到预测 120.*引擎外 30.*指令间隔 100/s);
    assert.match(await page.innerText("#fieldTiming"),/1 \/ 0.5/);
    const [file] = await Promise.all([
      page.waitForEvent("download"), page.click("#fieldTiming button"),
    ]);
    const timing = require("node:fs").readFileSync(await file.path(), "utf8");
    assert(!timing.includes("返回展位"));
    assert(JSON.parse(timing).traceEvents.some(e=>e.name==="observe" && e.dur===530000));
    await page.click("#fieldTiming summary");
    assert.equal(await page.inputValue("#goal"), "");
    await page.click("#restoreRoute");
    assert.equal(await page.inputValue("#goal"),"恢复任务 abcf · 回到展位");
    assert.ok(await page.locator("#live").isVisible());
    await page.click("[data-page=history]");
    await page.click("#assessment summary");
    await page.selectOption("#fieldOutcome","failed");
    await page.fill("#fieldNote","目标仍远");
    await page.fill("#takeovers","1");
    await page.selectOption("#fieldCollision","yes");
    await page.fill("#referenceMeters","4.5");
    await page.selectOption("#correction","stop");
    await page.click("#saveAssessment");
    await page.getByText("已保存到当前场地", {exact:true}).waitFor();
    assert.match(await page.innerText("#fieldResult"), /目标仍远.*原始判定/);
    assert.equal(assessment.interventions,1);
    assert.equal(assessment.collision,true);
    assert.match(await page.innerText("#fieldResult"),/有碰撞，未通过/);
    assert.equal(assessment.reference_m,4.5);
    assert.equal(assessment.outcome,"failed");
    assert.deepEqual(assessment.corrections,[{index:1,action:"stop"}]);
    assert.match(await page.innerText("#fieldEvents"), /本地近场制动.*中断原地转向/);
    assert.match(await page.innerText("#fieldResult"), /本地续跟 1 次.*指令空档 1 次 \/ 40 ms/);
    assert.match(await page.innerText("#fieldEvents"), /离站方向与上一站重叠.*仅记录方位/);
    assert.match(await page.innerText("#fieldEvents"), /改向右侧观察/);
    assert.match(await page.innerText("#fieldEvents"), /剩余角差 78°.*缩小 33°/);
    await page.getByText(/查看制动触发帧/).click();
    await page.waitForFunction(()=>document.querySelector("#fieldEvents img")?.naturalWidth === 40);
    await page.getByText(/预测与底盘请求明细/).click();
    await page.locator("#fieldEvents p").filter({hasText: "记录 d123"}).waitFor();
    assert.match(await page.innerText("#fieldEvents"), /预测 STOP/);
    await page.click("[data-page=live]");
    await page.locator("#linkCamera").waitFor();
    await page.waitForFunction(() =>
      document.querySelector("#siteLabel").textContent.includes("默认场地"),
    );
    await page.click("[data-pane=diagnostics]");
    assert.match(await page.innerText("#inferenceStats"), /LightNav.*0/);
    assert.match(await page.innerText("#routing"), /qwen4-max/);
    await page.click("[data-page=routes]");
    await page.waitForFunction(
      () => document.querySelector("#routePhoto").naturalWidth > 0,
    );
    assert.match(await page.innerText("#routeDetail"), /地点 17/);
    await page.locator("#routeSlider").press("Home");
    assert.match(await page.innerText("#routeDetail"), /地点 15/);
    assert(await page.locator("#reviewStart").isDisabled());
    await page.locator("#routeSlider").press("ArrowRight");
    await page.click("#reviewStart");
    await page.locator("#routePoints .conflict").waitFor();
    assert.match(await page.innerText("#reviewFrame"), /方向冲突/);
    await page.click("#showPoints");
    assert.equal(await page.locator("#routePoints span").count(), 0);
    await page.locator("#routeSlider").press("Home");
    await page.click("#reviewConflict");
    assert.equal(await page.inputValue("#routeSlider"), "2");
    await page.selectOption("#routeSelect", "dead");
    assert(await page.locator("#reviewBox").isHidden());
    await page.locator("#routeDetail").filter({hasText: "地点 8"}).waitFor();
    await page.selectOption("#routeSelect", "");
    await page.locator("#routeDetail").filter({hasText: "地点 17"}).waitFor();
    await page.screenshot({ path: shots+"/rua-field.png", fullPage: true });
    assert(await page.locator("#liveDrive").isDisabled());
    assert(await page.locator("#odoStart").isDisabled());
    await page.click("[data-page=collect]");
    await page.fill("#demoGoal", "前往灭火器");
    assert(await page.locator("#demoStart").isDisabled());
    assert(await page.locator("#demoTrain").isDisabled());
    assert(await page.locator("#demoTags").isHidden());
    await page.selectOption("#demoHistory","绿植 → 灭火器 → 起点");
    assert.equal(await page.inputValue("#demoGoal"),"绿植 → 灭火器 → 起点");
    assert.match(await page.innerText("#demoResult"),/回放测试结果/);
    demoFixture = true;
    await page.locator("#demoTags").waitFor({state:"visible"});
    assert(await page.locator("#demoEnd").isEnabled());
    assert.match(await page.innerText("#demoStage"),/第 2.*灭火器/);
    assert.match(await page.innerText("[data-teach=near]"),/下一站/);
    assert(await page.locator("#chooseSite").isDisabled());
    assert.match(await page.innerText("#demoStatus"),/第 16 帧 目标可见/);
    demoFixture = false;
    await page.locator("#demoTags").waitFor({state:"hidden"});
    await page.click("[data-page=memory]");
    await page.fill("#siteName", "测试区");
    await page.click("#chooseSite");
    await page.locator("#banner").filter({hasText:"已切换场地"}).waitFor();
    await page.click("[data-page=routes]");
    await page.locator("#routeView").waitFor({ state: "hidden" });
    await page.setViewportSize({ width: 390, height: 844 });
    assert(
      await page.evaluate(
        () => document.documentElement.scrollWidth <= innerWidth,
      ),
    );
    for (const name of ["live","history","memory","routes","collect","connect","control"]) {
      await page.click("[data-page="+name+"]");
      assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth), name);
    }
    await page.setViewportSize({ width: 390, height: 844 });
    await page.screenshot({ path: shots+"/rua-mobile.png", fullPage: true });
    assert(
      await page.evaluate(
        () => document.documentElement.scrollWidth <= innerWidth,
      ),
    );
    // Device actions in this scenario are intercepted, including stop.
    const offline = await page.evaluate(() => api("live"));
    mapSite = offline.site;
    let stage = "active", reads = 0;
    const actions = [];
    await page.route("**/api/frame", async route => {
      const response = await route.fetch({url:new URL("/api/photo",page.url()).href});
      await route.fulfill({response});
    });
    await page.route("**/api/live", async route => {
      const r = route.request();
      if (r.method()==="POST") {
        const action = r.postDataJSON().action;
        actions.push(action);
        stage = {pause:"paused", resume:"ready", stop:"done"}[action];
      } else reads++;
      const stopped = stage==="done";
      await route.fulfill({json:{...offline,version:"test-"+stage, connected:true,age:30,
        carrier:true, error:"",enabled:true,active:!stopped && stage!=="paused",
        paused:stage==="paused",driving:stage==="active"||stage==="ready", run_ready:stage==="ready",
        text:"前往蓝色柜台，再到东入口，返回出发点",status:stopped?"已停止":"正在接近东入口",
        steps:[{goal:"前往蓝色柜台"},{goal:"前往东入口"},{goal:"返回起点"}], index:1,
        odom:{...offline.odom,connected:true,fresh:true,hz:20,speed:.32,mode:3,age_ms:16},
        harness:{step:1,goal:"东入口",progress:"approaching",front:"open",distance:3.5}
      }});
    });
    await page.setViewportSize({width:1366,height:768});
    await page.click("[data-page=live]");
    await page.locator("#feed").waitFor();
    await page.locator("#liveSteps .selected").filter({hasText:"东入口"}).waitFor();
    await page.locator("#spaceMap [data-robot]").waitFor();
    assert.equal(await page.locator("#executionBlock h3").textContent(), "执行进度 · 2 / 3");
    assert.ok(await page.locator("#clearGoal").isHidden());
    await page.screenshot({path:shots+"/rua-active.png"});
    await page.click("#swap");
    await page.click("[data-pane=diagnostics]");
    assert.match(await page.innerText("#harnessStatus"),/东入口/);
    await page.click("[data-page=history]");
    assert.ok(await page.locator("#live").isVisible());
    assert.ok(await page.locator("#stop").isEnabled());
    assert.deepEqual(actions,[]);
    await page.click("[data-pane=mission]");
    await page.click("#livePause");
    await page.locator("#livePause").filter({hasText:"继续"}).waitFor();
    await page.click("[data-page=connect]");
    const before = reads;
    await page.waitForTimeout(1500);
    assert.ok(reads>before,"paused owner must retain the live session while in diagnostics");
    await page.click("[data-page=live]");
    await page.click("#livePause");
    await page.locator("#authorize").waitFor();
    assert.deepEqual(actions,["pause","resume"]);
    await page.keyboard.press("Escape");
    await page.locator("#liveStatus").filter({hasText:"已停止"}).waitFor();
    assert.deepEqual(actions,["pause","resume","stop"]);
    assert.deepEqual(errors, []);
    console.log(
      "Web controls, search, redirection, history, diagnostics page, mobile layout PASS",
    );
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e.message);
  process.exitCode = 1;
});
