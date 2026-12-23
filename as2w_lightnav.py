"""As2-W front camera -> local LightNav. Only --drive enables the sport SDK."""

import argparse
import base64
import json
import math
import os
from pathlib import Path
import sys
import termios
import time

ROOT = Path(__file__).resolve().parent
NAV = ROOT / "LightNav-0.5"
DEFAULT_SPEED_SCALE = 0.3
sys.path[:0] = [str(ROOT / ".as2w-deps"), str(NAV / "src")]
os.environ.setdefault("CYCLONEDDS_HOME", str(ROOT.parent / ".local/cyclonedds"))

from lightRUA.navtrace import Trace, decode
from lightnav.traj_vocab import diff_from_abs
from unitree_sdk2py.core.channel import ChannelFactoryInitialize
from unitree_sdk2py.go2.video.video_client import VideoClient
from websockets.sync.client import connect


def send(ws, action, **data):
    ws.send(json.dumps({"action": action, "data": data}))


def receive(ws, action, timeout=None):
    reply = json.loads(ws.recv(timeout=timeout))
    data = reply["data"]
    if reply["action"] != action or data["rc"] != 0:
        raise RuntimeError(reply)
    return data


def robot_body(task):
    model = NAV / "checkpoints/LightNav-0.5"
    tasks = json.loads((model / "eval_config.json").read_text())["tasks"]
    profile = tasks["trackvla" if task == "tracking" else "vlnce"]
    body = profile["embodiment"].copy()
    # Approximate standing footprint and height.
    body.update(radius_m=math.hypot(0.721, 0.493) / 2, height_m=0.521)
    if task == "tracking":
        # Use the low end of TrackVLA's trained linear prior (1.605 vs default
        # 3.75) to stay close to the navigation setting. Keep tracking's yaw prior.
        manifest = model / profile["action_tokenizer"]["bundle_path"] / "manifest.json"
        stats = json.loads(manifest.read_text())["stats"]
        body["max_lin_vel_mps"] = float(stats["prior_v_max_quantiles"]["1"])
    return body


def start_session(ws, task):
    send(ws, "login", clientId="as2w")
    info = receive(ws, "login")
    if info["task"] != task:
        raise RuntimeError(f"服务端为 {info['task']}，客户端为 {task}，请统一 --task 参数。")
    body = robot_body(task)
    send(ws, "reset", camera="pinhole", embodiment=body)
    receive(ws, "reset")
    return info


def stop_motion(sport):
    if sport is not None:
        rc = sport.StopMove()
        print(f"StopMove rc={rc}", flush=True)
        if rc != 0:
            raise SystemExit("未确认停车，请立即用遥控器接管。")


def run(ws, camera, instruction, info, sport=None, speed_scale=DEFAULT_SPEED_SCALE, *, continuous=False, trace=None):
    dt = info["waypoint_dt_s"]
    task = info["task"]
    mode = "DRIVE" if sport is not None else "PREVIEW"
    print(f"{mode}  task={task}  dt={dt}s  horizon={info['horizon']}  speed_scale={speed_scale:g}", flush=True)
    pending = None
    previous_prediction = None
    steps = iter(())
    following = False
    confirmed_once = False
    seq = replies = predictions = 0
    tick = time.monotonic()
    captured = None
    while True:
        # A single session preserves frame order. Only one prediction is in flight.
        while replies < seq:
            try:
                data = receive(ws, "next", timeout=0)
            except TimeoutError:
                break
            if data["seq"] != replies:
                raise RuntimeError(f"Unexpected seq {data['seq']}, expected {replies}")
            replies += 1
            if data["seq"] != pending:
                continue  # acknowledgement for a history frame
            pending = None
            predictions += 1
            now = time.monotonic()
            gap = "" if previous_prediction is None else f"  gap={(now - previous_prediction)*1000:.0f}ms"
            previous_prediction = now
            if trace and captured is not None:
                trace("prediction", seq=data["seq"], age_ms=round((now-captured)*1000),
                      prediction=dict(ms=data["latency_ms"], stop=data["stop"],
                                      waypoints=(data.get("actions") or {}).get("actions"), **decode(data)))
            visibility = ""
            if task == "tracking":
                visible = data.get("visible")
                visibility = f"  visible={visible if visible is not None else 'unknown'}"
            print(f"seq={data['seq']}  server={data['latency_ms']:.0f}ms{gap}{visibility}  stop={data['stop']}", flush=True)
            if continuous:
                # STOP cancels the entire pending path, but keeps this episode's
                # camera history. Count predictions only, never history ACKs.
                if data["stop"] is not False or data.get("visible") is not True:
                    steps = iter(())
                    confirmed_once = False
                    if following:
                        stop_motion(sport)
                        if trace:
                            trace("brake")
                    if following or predictions == 1:
                        print("WAIT  停车等待，继续观察。", flush=True)
                    following = False
                    continue
                if not following:
                    if not confirmed_once:
                        confirmed_once = True
                        print("WAIT  等待下一次可见且非 STOP 的预测。", flush=True)
                        continue
                    following = True
                    print("FOLLOW  开始跟随。", flush=True)
            elif data["stop"]:
                return
            path = data["actions"]["actions"]
            velocities = (diff_from_abs(path) / dt).tolist()
            if len(velocities) != info["horizon"] or not all(
                math.isfinite(v) for row in velocities for v in row
            ):
                raise ValueError("Invalid LightNav trajectory")
            print("  wp0 =", [round(v, 3) for v in path[0]], flush=True)
            # Each velocity lasts one dt. Don't extend the final row beyond the path.
            steps = iter([*velocities, [0.0, 0.0, 0.0]])

        command = next(steps, None)
        if command is not None:
            # Scale the SDK request only. Keep the model's frame period and path intact.
            command = [v * speed_scale for v in command]
            print(f"  {mode} Move({command[0]:.3f}, {command[1]:.3f}, {command[2]:.3f})",
                  flush=True)
            if sport is not None:
                rc = sport.Move(*command)
                if rc != 0:
                    raise RuntimeError(f"Move rc={rc}")
                if trace:
                    trace("request", speed=command)
        if sport is None and task == "vlnce" and predictions == 5:
            return

        rc, jpeg = camera.GetImageSample()
        if rc != 0 or not jpeg:
            raise RuntimeError(f"GetImageSample rc={rc}, bytes={len(jpeg or [])}")
        received = time.monotonic()
        image = base64.b64encode(bytes(jpeg)).decode("ascii")
        send(ws, "next", seq=seq, image=image, instruction=instruction if pending is None else "")
        if pending is None:
            captured = received
            pending = seq
        seq += 1
        tick = max(tick + dt, time.monotonic())
        time.sleep(max(0, tick - time.monotonic()))


def execute(camera, instruction, sport, speed_scale, task="vlnce", *, continuous=False):
    # A new connection keeps any pending frame replies in the previous session.
    with connect("ws://127.0.0.1:8050", proxy=None, compression=None) as ws:
        info = start_session(ws, task)
        trace = None
        try:
            if sport is not None and sys.stdin.isatty():
                trace = Trace(ROOT / "lightRUA/.runtime/baseline")
                print(f"运行记录 {trace.path}", flush=True)
                trace("segment", task=task, instruction=instruction, scale=speed_scale)
            run(ws, camera, instruction, info, sport, speed_scale, continuous=continuous, trace=trace)
        except KeyboardInterrupt:
            print("\n已中断当前任务。", flush=True)
        finally:
            try:
                stop_motion(sport)
                if trace:
                    trace("brake")
            finally:
                if trace:
                    trace.close()


def interactive(camera, sport, speed_scale, task="vlnce", *, continuous=False):
    mode = "实机" if sport is not None else "预览"
    if continuous:
        mode += " 持续跟随"
    print("每次输入一条指令。执行中按 Ctrl+C 中断，回到提示符后输入 exit 退出。")
    while True:
        # Discard type-ahead during motion so it cannot start another task.
        if sys.stdin.isatty():
            termios.tcflush(sys.stdin, termios.TCIFLUSH)
        try:
            instruction = input(f"LightNav [{task} {mode} ×{speed_scale:g}] > ").strip()
        except EOFError:
            return
        if instruction.lower() in {"exit", "quit", "q", "退出"}:
            return
        if instruction:
            execute(camera, instruction, sport, speed_scale, task, continuous=continuous)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("instruction", nargs="?")
    parser.add_argument("--task", choices=("vlnce", "tracking"), default="vlnce",
                        help="must match the server")
    parser.add_argument("--continuous", action="store_true",
                        help="tracking only: wait on STOP or lost visibility and automatically resume "
                             "after two visible, non-STOP predictions; Ctrl+C ends the task")
    parser.add_argument("-i", "--interactive", action="store_true", help="prompt for one task at a time")
    parser.add_argument("--drive", action="store_true", help="send real As2-W Move commands")
    parser.add_argument("--speed-scale", type=float, default=DEFAULT_SPEED_SCALE,
                        help="multiply Move(vx, vy, vyaw) by this factor (0 < scale <= 1, default %(default)s)")
    args = parser.parse_args()
    if args.continuous and args.task != "tracking":
        parser.error("--continuous requires --task tracking")
    if not 0 < args.speed_scale <= 1:
        parser.error("--speed-scale must be greater than 0 and at most 1")
    if args.interactive:
        if args.instruction is not None:
            parser.error("use --interactive without a positional instruction")
        if args.drive and not sys.stdin.isatty():
            parser.error("interactive drive requires a terminal")
    elif not (args.instruction or "").strip():
        parser.error("provide an instruction or use --interactive")
    interface = os.environ.get("LIGHTRUA_INTERFACE", "enp129s0")
    link = Path("/sys/class/net") / interface / "operstate"
    if not link.exists() or link.read_text().strip() == "down":
        parser.error(f"{interface} 链路未连接，请检查机器狗供电、网线和网口。")
    ChannelFactoryInitialize(0, interface)
    camera = VideoClient()
    camera.Init()
    sport = None
    if args.drive:
        from unitree_sdk2py.as2.sport.sport_client import SportClient

        sport = SportClient()
        sport.Init()
    if args.continuous:
        print("持续跟随遇到 STOP 或目标不可见时暂停，连续两次可见且非 STOP 后自动恢复。"
              "无法核实人物身份，按 Ctrl+C 结束。")
    elif args.task == "tracking":
        print("Tracking 按模型 STOP 结束，visible=False 或 unknown 不代表会停车。按 Ctrl+C 中断。")
    if args.interactive:
        interactive(camera, sport, args.speed_scale, args.task, continuous=args.continuous)
    else:
        execute(camera, args.instruction, sport, args.speed_scale, args.task, continuous=args.continuous)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
