"""Local console. The optional motor process requires explicit startup and operator input."""

import asyncio
import hashlib
import re
import secrets
import subprocess
import threading
import time
from contextlib import asynccontextmanager, suppress
from importlib.metadata import version
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import adapters
from live import Live
import runtime_build
from mission import ACTIVE, Mission
from route_review import review
from turns import missing_final_heading

STATIC = Path(__file__).resolve().parent / "static"
HOST = "127.0.0.1:8060"


class Control:
    def __init__(self, mission):
        self.m = mission
        self.owner = None
        self.last_seen = 0

    def expire(self):
        if self.m.status not in ACTIVE:
            self.owner = None
        if self.owner and time.monotonic() - self.last_seen > 8:
            if self.m.status in ACTIVE - {"paused"}:
                self.m.command("pause")
            self.owner = None

    def state(self, tab):
        self.expire()
        if self.owner == tab:
            self.last_seen = time.monotonic()
        return dict(
            **self.m.snapshot(),
            readonly=self.owner not in (None, tab),
            toolkit=version("uni-robot-agent"),
            model=adapters.MODEL,
        )


class Command(BaseModel):
    action: str
    version: str
    text: str = Field(default="", max_length=500)


class LiveCommand(BaseModel):
    action: str
    version: str
    text: str = Field(default="", max_length=500)
    site: str = Field(default="", max_length=40)
    pulse: int = 0
    sent_ms: int = 0
    frame_stamp: float | None = None


class Correction(BaseModel):
    index: int = Field(ge=1)
    action: Literal["left", "right", "forward", "stop"]


class Assessment(BaseModel):
    run: str = Field(pattern=r"^[0-9a-f]{32}$")
    task: Literal[
        "straight",
        "turn",
        "three",
        "return_single",
        "return_multi",
        "revisit",
        "tracking",
        "explore",
        "door",
        "unknown",
    ]
    setting: Literal["same", "different", "novel", "unknown"]
    outcome: Literal["unknown", "success", "failed", "aborted"]
    collision: bool | None = None
    exclude_learning: bool = False
    interventions: int | None = Field(default=None, ge=0)
    reference_m: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    note: str = Field(default="", max_length=1000)
    corrections: list[Correction] = Field(default_factory=list)


class MapRequest(BaseModel):
    run: str = Field(pattern=r"^[0-9a-f]{32}$")


class ReviewRequest(BaseModel):
    run: str = Field(pattern=r"^[0-9a-f]{32}$")
    through: int = Field(gt=0)


class FeedbackClock(threading.Thread):
    """Independent of HTTP, UI rendering and cloud requests. No catch-up bursts."""

    def __init__(self, live):
        super().__init__(name="lightRUA-feedback", daemon=True)
        self.live = live
        self.closed = threading.Event()

    def run(self):
        while not self.closed.is_set():
            start = time.monotonic()
            # A tick and its error handler own the same run. A new request
            # cannot take over in the interval between failure and cleanup.
            with self.live.lock:
                try:
                    self.live.tick()
                except Exception as exc:
                    self.live.finish(f"反馈时钟异常 · {type(exc).__name__}，请核实停车")
                period = 0.025 if self.live.active and self.live.driving else 0.08
            self.closed.wait(max(0.0, start + period - time.monotonic()))

    def close(self):
        self.closed.set()
        self.join()


def create_app(path, enable_drive=False, trial_only=False, prewarm=False):
    @asynccontextmanager
    async def lifespan(app):
        live = app.state.live = Live(
            ":memory:" if path == ":memory:" else Path(path).with_name("places.db"),
            enable_drive,
            trial_only,
        )
        m = Mission(path)
        control = app.state.control = Control(m)

        async def advance():
            while True:
                control.expire()
                m.tick()
                await asyncio.sleep(0.08)

        timer = asyncio.create_task(advance())
        clock = FeedbackClock(live)
        clock.start()
        if prewarm:
            warm_version = live.version

            def warming():
                return (
                    live.version == warm_version
                    and not live.active
                    and not timer.done()
                )

            def warm():
                try:
                    nav = live.engines.open("vlnce", warming)
                    nav.close()
                    status = "LightNav 预热完成"
                except Exception as exc:
                    status = "LightNav 预热未完成 · " + type(exc).__name__
                with live.lock:
                    if warming():
                        live.note(status)

            live.note("正在预热 LightNav")
            threading.Thread(target=warm, daemon=True).start()
        try:
            yield
        finally:
            clock.close()
            timer.cancel()
            with suppress(asyncio.CancelledError):
                await timer
            live.close()
            m.close()
            adapters.close_clients()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.token = secrets.token_hex(32)
    busy = threading.Lock()
    reviewing = threading.Lock()

    @app.middleware("http")
    async def local_only(request, call_next):
        host = request.headers.get("host")
        origin = request.headers.get("origin")
        if host not in (HOST, "localhost:8060") or (
            origin and origin != "http://" + host
        ):
            return Response(status_code=403)
        if request.url.path.startswith("/api/"):
            tab = request.headers.get("x-tab", "")
            if (
                not re.fullmatch("[0-9a-f]{32}", tab)
                or not secrets.compare_digest(
                    request.headers.get("x-console", "").encode(),
                    app.state.token.encode(),
                )
                or (request.method == "POST" and not origin)
            ):
                return Response(status_code=403)
            request.state.tab = tab
        r = await call_next(request)
        r.headers["Cache-Control"] = "no-store"
        r.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' blob:; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'"
        )
        return r

    from fastapi import Request

    @app.get("/")
    async def index():
        return HTMLResponse(
            (STATIC / "index.html").read_text().replace("__TOKEN__", app.state.token)
        )

    @app.get("/api/state")
    async def state(request: Request):
        return app.state.control.state(request.state.tab)

    @app.post("/api/command")
    async def command(data: Command, request: Request):
        ctl = app.state.control
        tab = request.state.tab
        ctl.expire()
        if ctl.owner not in (None, tab) and data.action != "stop":
            raise HTTPException(409, "另一个页面正在控制")
        try:
            ctl.m.command(data.action, data.text, data.version)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from None
        ctl.owner = tab if ctl.m.status in ACTIVE else None
        ctl.last_seen = time.monotonic()
        return ctl.state(tab)

    def live_view(request, *, pulse=False):
        live = app.state.live
        compact = request.headers.get("x-live-view") == "monitor"
        if pulse and compact:
            return live.pulse_receipt(request.state.tab)
        return live.snapshot(request.state.tab, memory=not compact)

    @app.get("/api/live")
    async def read_live(request: Request):
        return dict(
            live_view(request),
            outdated=runtime_build.outdated(),
        )

    @app.post("/api/live")
    async def control_live(data: LiveCommand, request: Request):
        live = app.state.live
        try:
            live.command(
                data.action,
                request.state.tab,
                data.text,
                data.site,
                data.version,
                data.pulse,
                data.sent_ms,
                data.frame_stamp,
            )
        except (ValueError, OSError) as exc:
            raise HTTPException(
                409, str(exc) if isinstance(exc, ValueError) else "设备或服务不可用"
            ) from None
        return live_view(request, pulse=data.action in ("heartbeat", "authorize", "hold"))

    @app.get("/api/frame")
    async def frame():
        try:
            stamp, jpeg = app.state.live.camera.latest()
            return Response(
                jpeg,
                media_type="image/jpeg",
                headers={"X-Frame-Stamp": str(stamp), "Cache-Control": "no-store"},
            )
        except RuntimeError:
            raise HTTPException(409, "无实时画面") from None

    @app.get("/api/place/{node}")
    async def photo_place(node: int):
        live = app.state.live
        with live.lock:
            image = live.db.photo(live.site, node)
        if not image:
            raise HTTPException(404, "地点不存在")
        return Response(image, media_type="image/jpeg")

    @app.get("/api/field-runs")
    async def field_runs():
        live = app.state.live
        with live.lock:
            return live.db.runs(live.site)

    @app.get("/api/field-runs/{run}")
    async def field_events(run: str):
        live = app.state.live
        with live.lock:
            if live.active:
                raise HTTPException(409, "任务结束后可回放")
            events = live.db.events(live.site, run)
        if not events:
            raise HTTPException(404, "当前场地没有该任务")
        if missing_final_heading(events):
            events[-1]["missing_final_heading"] = True
        return events

    @app.get("/api/evidence/{run}")
    async def evidence(run: str):
        import experience
        import harness

        live = app.state.live
        with live.lock:
            if live.active:
                raise HTTPException(409, "任务结束后可回放")
            events = live.db.events(live.site, run)
            if not events:
                raise HTTPException(404, "记录不存在")
            return dict(
                **harness.summary(events),
                examples=experience.review(live.db.db, live.site, run),
                routes=experience.route_review(live.db.db, live.site, run),
            )

    @app.get("/api/assess/{run}")
    async def read_result(run: str):
        live = app.state.live
        with live.lock:
            if live.active:
                raise HTTPException(409, "请等待任务结束")
            if not live.db.events(live.site, run):
                raise HTTPException(404, "记录不存在")
            return live.db.assessment(live.site, run)

    @app.post("/api/assess")
    async def assess(data: Assessment, request: Request):
        live = app.state.live
        with live.lock:
            if (
                live.active
                or live.paused
                or live.owner not in (None, request.state.tab)
            ):
                raise HTTPException(409, "请在控制页面等待任务结束后标注")
            try:
                live.db.assess(live.site, data.model_dump())
            except ValueError as exc:
                raise HTTPException(409, str(exc)) from None
            return {"saved": True}

    @app.get("/api/observation/{run}/{index}")
    async def observation(run: str, index: int, source: Literal["prediction", "front_frame"] = "prediction"):
        live = app.state.live
        with live.lock:
            if live.active:
                raise HTTPException(409, "请等待任务结束")
            stamps = [
                e["stamp"]
                for e in live.db.events(live.site, run)
                if e["kind"] == source and "stamp" in e
                and (source == "prediction" or e.get("available"))
            ]
            if not 1 <= index <= len(stamps):
                raise HTTPException(404, "没有对应观测")
            pic = live.db.db.execute(
                "SELECT jpeg FROM run_rgb WHERE site=? AND run=? AND stamp=?",
                (live.site, run, stamps[index - 1]),
            ).fetchone()
            if not pic:
                raise HTTPException(404, "未保存此帧")
            return Response(pic[0], media_type="image/jpeg")

    @app.get("/api/spatial")
    def spatial(run: str | None = None):
        return app.state.live.spatial_view(run)

    @app.post("/api/map-build")
    def build_map(data: MapRequest, request: Request):
        from mapping import process

        live = app.state.live
        if not reviewing.acquire(blocking=False):
            raise HTTPException(409, "已有建图或回放分析正在进行")
        try:
            with live.lock:
                if (
                    live.active
                    or live.motor
                    or live.owner not in (None, request.state.tab)
                ):
                    raise HTTPException(409, "请在任务结束后从控制页建图")
                site, version = live.site, live.version
                db = live.db.db
                path = db.execute("pragma database_list").fetchone()[2]
                if (
                    not path
                    or not db.execute(
                        "select 1 from run_rgb where site=? and run=?", (site, data.run)
                    ).fetchone()
                ):
                    raise HTTPException(404, "当前场地没有此路线的 RGB 记录")
            info, index, ply = process(path, data.run)
            with live.lock:
                if (
                    live.active
                    or live.motor
                    or live.site != site
                    or live.version != version
                ):
                    raise HTTPException(409, "任务或场地已切换，已丢弃本次重建")
                live.db.spatial.save_model(site, data.run, info, index, ply)
            return info
        except subprocess.TimeoutExpired:
            raise HTTPException(409, "本次建图超时，保留原图") from None
        except ValueError as error:
            raise HTTPException(409, str(error)) from None
        finally:
            reviewing.release()

    @app.get("/api/site-scan/{layer}")
    def site_scan(layer: Literal["plan", "room", "observations"], rev: str):
        live = app.state.live
        with live.lock:
            scan = live.scan
            if not scan or scan.info["site"] != live.site or rev != scan.rev:
                raise HTTPException(404, "当前场地无对应底图")
            if layer == "observations":
                return dict(version=scan.changes, points=scan.samples())
            if layer == "plan":
                return FileResponse(scan.root / "plan.png", media_type="image/png")
            return FileResponse(
                scan.root / "room.ply", media_type="application/octet-stream"
            )

    @app.get("/api/map-ply")
    def map_file(run: str):
        live = app.state.live
        with live.lock:
            row = live.db.db.execute(
                "select ply from sfm_maps where site=? and run=?", (live.site, run)
            ).fetchone()
            if not row:
                raise HTTPException(404, "当前场地无对应点云")
            return Response(row[0], media_type="application/octet-stream")

    @app.get("/api/routes")
    async def routes():
        live = app.state.live
        with live.lock:
            return live.db.routes(live.site)

    @app.get("/api/route")
    async def route(run: str | None = None):
        live = app.state.live
        with live.lock:
            return live.db.route(live.site, run)

    @app.post("/api/route-review")
    def review_route(data: ReviewRequest, request: Request):
        live = app.state.live
        if not reviewing.acquire(blocking=False):
            raise HTTPException(409, "已有路线正在分析")
        try:
            with live.lock:
                if (
                    live.active
                    or live.motor
                    or live.owner not in (None, request.state.tab)
                ):
                    raise HTTPException(409, "请在任务结束后从控制页分析")
                site, version = live.site, live.version
                ids = [f["id"] for f in live.db.route(site, data.run)]
                if not ids:
                    raise HTTPException(404, "当前场地没有此路线")
                if data.through not in ids[1:-1]:
                    raise HTTPException(422, "请选择去程最后一帧，并保留返程画面")
            # Run in the FastAPI worker thread without holding the live lock.
            report = review(data.run, data.through)
            with live.lock:
                if (
                    live.active
                    or live.motor
                    or live.site != site
                    or live.version != version
                ):
                    raise HTTPException(409, "任务或场地已切换，本次结果已丢弃")
                live.db.save_review(site, data.run, report)
            return report
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        except (OSError, subprocess.TimeoutExpired):
            raise HTTPException(503, "离线模型不可用或分析超时") from None
        finally:
            reviewing.release()

    @app.get("/api/keyframe/{key}")
    async def keyframe(key: int):
        live = app.state.live
        with live.lock:
            image = live.db.keyframe(live.site, key)
        if not image:
            raise HTTPException(404, "关键帧不存在")
        return Response(image, media_type="image/jpeg")

    @app.get("/api/photo")
    async def photo():
        try:
            data = adapters.sample()
            return Response(
                data,
                media_type="image/jpeg",
                headers={"X-Photo-Digest": hashlib.sha256(data).hexdigest()},
            )
        except (OSError, ValueError):
            raise HTTPException(404, "本地样图不可用") from None

    @app.post("/api/probe/{name}")
    def diagnostic(name: Literal["qwen", "lightnav"], data: dict | None = None):
        if not busy.acquire(blocking=False):
            raise HTTPException(409, "已有联调正在进行")
        try:
            if name == "qwen":
                try:
                    image = adapters.sample()
                except (OSError, ValueError):
                    raise HTTPException(409, "样图不可用，请检查本地文件") from None
                if (data or {}).get("digest") != hashlib.sha256(image).hexdigest():
                    raise HTTPException(409, "样图已变化，请核对新预览后再试")
                return adapters.probe(name, image)
            return adapters.probe(name)
        finally:
            busy.release()

    app.mount("/static", StaticFiles(directory=STATIC))
    return app


if __name__ == "__main__":
    import argparse
    import fcntl

    import uvicorn

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--prewarm-vlnce",
        action="store_true",
        help="启动后预热本机导航模型，不连接相机或底盘",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--trial-only",
        action="store_true",
        help="仅开放点击启动的低速短试，禁用自由任务驾驶",
    )
    mode.add_argument("--read-only", action="store_true", help="只读预览，禁用底盘")
    mode.add_argument(
        "--enable-drive", action="store_true", help="允许网页现场监护控制底盘"
    )
    args = parser.parse_args()
    runtime = STATIC.parent / ".runtime"
    runtime.mkdir(mode=0o700, exist_ok=True)
    lock = (runtime / "console.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("控制台已启动，请访问 http://127.0.0.1:8060/") from None
    uvicorn.run(
        create_app(
            runtime / "missions.db",
            not args.read_only,
            args.trial_only,
            args.prewarm_vlnce,
        ),
        host="127.0.0.1",
        port=8060,
        access_log=False,
        proxy_headers=False,
    )
