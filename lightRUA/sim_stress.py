"""Offline MuJoCo planar velocity surrogate. No SDK, images or remote calls."""

import json
import math
from functools import lru_cache
from random import Random

from course import ContinuousCourse
from motor_bridge import COMMAND_TIMEOUT_S, Watchdog
from odometry import wrap
from simulator import path_for
from trail import Guide, Pose

SCENARIOS = ("nominal", "blackout", "occlusion", "heading", "offset", "detour")
DT = 0.05


@lru_cache(maxsize=1)
def model():
    import mujoco

    return mujoco.MjModel.from_xml_string("""
    <mujoco>
      <option timestep="0.01" gravity="0 0 0" integrator="implicitfast"/>
      <worldbody><body>
        <joint name="x" type="slide" axis="1 0 0"/>
        <joint name="y" type="slide" axis="0 1 0"/>
        <joint name="yaw" type="hinge" axis="0 0 1"/>
        <geom type="box" size=".35 .17 .18" mass="18"/>
      </body></worldbody>
      <actuator>
        <velocity joint="x" kv="150"/>
        <velocity joint="y" kv="150"/>
        <velocity joint="yaw" kv="8"/>
      </actuator>
    </mujoco>""")


class SimDrive:
    def __init__(self):
        self.cmd = (0, 0, 0)

    def Move(self, *velocity):
        self.cmd = velocity
        return 0

    def StopMove(self):
        return self.Move(0, 0, 0)


def trial(seed, scenario):
    import mujoco

    if scenario not in SCENARIOS:
        raise ValueError(scenario)
    rng = Random(seed)
    m = model()
    d = mujoco.MjData(m)
    marks = path_for(seed, 1 if seed % 2 else -1)
    if scenario == "detour":
        marks = path_for(seed + 35, 1 if seed % 2 else -1)
    guide = Guide(marks[::-1])
    end = marks[-1].pose
    yaw = wrap(end.yaw + math.pi)
    offset = 0.55 if scenario == "offset" else rng.uniform(-0.1, 0.1)
    d.qpos[:] = (
        end.x - offset * math.sin(yaw),
        end.y + offset * math.cos(yaw),
        yaw + (0.65 if scenario == "heading" else 0),
    )
    ctrl = ContinuousCourse()
    active = None
    drive = SimDrive()
    guard = Watchdog(drive)
    stale = drops = 0
    cmd_deadline = 0
    stopped = False
    next_prediction = 0
    halt_ticks = 0
    for k in range(900):
        t = k * DT
        pose = Pose(*map(float, d.qpos))
        guard.expire(t)
        if guide.hint(pose)["near"]:
            guard.stop()
            stopped = True
            break
        if k >= next_prediction:
            next_prediction = k + rng.choice([7, 8, 9, 10])
            if (scenario == "blackout" and 3 <= t < 5.5) or (
                scenario == "occlusion" and 8 <= t < 9.5
            ):
                active = None
                drops += 1
                if scenario == "occlusion":
                    guard.stop()
            else:
                target = guide.lookahead(pose)
                heading = wrap(
                    math.atan2(target.y - pose.y, target.x - pose.x) - pose.yaw
                )
                v = 0.42 if abs(heading) < 0.9 else 0
                rate = max(-0.8, min(0.8, 1.3 * heading + rng.uniform(-0.025, 0.025)))
                pred = dict(
                    stop=False,
                    speed=[v, 0, rate],
                    waypoints=[[i * 0.14, 0.0, 0.0] for i in range(1, 11)],
                )
                cmd = ctrl.command(pred, dict(t=t, **vars(pose)), guide)
                active = pred if ctrl.refresh and cmd else None
                cmd_deadline = t + COMMAND_TIMEOUT_S
                guard.apply(t, cmd or [0, 0, 0], t)
        elif active and t < cmd_deadline:
            cmd = ctrl.command(active, dict(t=t, **vars(pose)), guide)
            guard.apply(t, cmd or [0, 0, 0], t, deadline=cmd_deadline)
            if not cmd:
                active = None
        stale += int(t >= cmd_deadline and any(drive.cmd))
        halt_ticks += int(not any(drive.cmd))
        vx, vy, w = drive.cmd
        c, s = math.cos(pose.yaw), math.sin(pose.yaw)
        d.ctrl[:] = (c * vx - s * vy, s * vx + c * vy, w)
        mujoco.mj_step(m, d, nstep=5)
    guard.stop()
    d.ctrl[:] = 0
    mujoco.mj_step(m, d, nstep=100)
    return dict(
        arrived=stopped,
        error=round(Pose(*map(float, d.qpos)).distance(marks[0].pose), 3),
        expired_commands=stale,
        dropouts=drops,
        seconds=round(k * DT, 2),
        halt_ticks=halt_ticks,
        residual=round(float(max(abs(d.qvel))), 5),
    )


if __name__ == "__main__":
    import argparse
    from statistics import mean

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--count", type=int, default=20)
    args = ap.parse_args()
    for scenario in SCENARIOS:
        trials = [trial(i, scenario) for i in range(args.count)]
        print(
            json.dumps(
                dict(
                    scenario=scenario,
                    trials=len(trials),
                    arrived=sum(r["arrived"] for r in trials),
                    expired_commands=sum(r["expired_commands"] for r in trials),
                    error_m=round(mean(r["error"] for r in trials), 3),
                    max_residual=max(r["residual"] for r in trials),
                    failures=[i for i, r in enumerate(trials) if not r["arrived"]],
                )
            )
        )
