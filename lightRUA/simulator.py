"""Offline planar simulation. No DDS, API, model weights or robot connection."""

import argparse
import json
import math
from pathlib import Path
from random import Random

from course import StraightCourse
from odometry import wrap
from trail import Guide, Mark, Pose
from turns import Turn

LEADS = (0.7, 1.1, 1.5)
DT = 0.08


class Preview:
    def __init__(self, guide, lead):
        self.guide, self.lead = guide, lead

    def lookahead(self, pose):
        return self.guide.lookahead(pose, self.lead)


def path_for(seed, direction):
    rng = Random(seed)
    turn = direction * rng.uniform(0.8, 1.8)
    poses = [Pose(i, 0, 0) for i in range(5)]
    poses.extend(
        Pose(4 + i * math.cos(turn), i * math.sin(turn), turn) for i in range(1, 5)
    )
    return [Mark(i, p, i + 1 if i in (0, 4, 8) else None) for i, p in enumerate(poses)]


def state(guide, pose):
    goal = guide.path[guide.target].pose
    err = abs(wrap(math.atan2(goal.y - pose.y, goal.x - pose.x) - pose.yaw))
    return f"{min(3, int(err / 0.16))}:{min(3, int(pose.distance(goal) / 0.65))}"


def episode(seed, direction=1, *, q=None, learner=None):
    rng = Random(seed + 10000)
    marks = path_for(seed, direction)
    g = Guide(marks[::-1])
    # Start on the far side looking away, with imperfect start pose.
    end = marks[-1].pose
    pose = Pose(end.x + rng.uniform(-0.3, 0.3), end.y + rng.uniform(-0.3, 0.3), end.yaw)
    track = StraightCourse()
    distance = 0
    ticks = updates = predictions = turns = 0
    bias = rng.uniform(-0.04, 0.04)
    goal = marks[0].pose
    arrived = False
    previous = None
    for _ in range(40):
        hint = g.hint(pose)
        if hint["near"]:
            arrived = True
            break
        if abs(hint["turn_deg"]) >= 35:
            turns += 1
            turn = Turn(hint["turn_deg"], pose.yaw, 1)
            for _ in range(90):
                rate = turn.update(pose.yaw)
                if not rate:
                    break
                pose = Pose(pose.x, pose.y, wrap(pose.yaw + rate * DT))
                ticks += 1
            continue
        for _ in range(35):
            if g.reached(pose):
                break
            s = state(g, pose)
            choice = 1
            if q is not None:
                values = q.get(s, [0] * 3)
                if any(values):
                    choice = max(range(3), key=values.__getitem__)
            if learner and learner.random() < 0.2:
                choice = learner.randrange(3)
            preview = Preview(g, LEADS[choice])
            before = pose
            target = g.path[g.target].pose
            # A synthetic noisy forward proposal is held for several separate
            # odometry control updates, as on a slow asynchronous predictor.
            curve = rng.uniform(-0.09, 0.09)
            pred = dict(
                stop=False,
                speed=[0.45, 0, 0],
                waypoints=[[i * 0.15, curve * (i / 10) ** 2, 0] for i in range(1, 11)],
            )
            predictions += 1
            stopped = False
            effort = 0.0
            for _ in range(rng.randint(3, 7)):
                if g.reached(pose):
                    break
                cmd = track.command(pred, vars(pose), preview)
                if not cmd:
                    stopped = True
                    break
                v, _, yaw_rate = cmd
                effort += abs(yaw_rate) * DT
                yaw = wrap(pose.yaw + DT * (yaw_rate + bias + rng.gauss(0, 0.02)))
                ds = v * DT * rng.uniform(0.9, 1.06)
                pose = Pose(
                    pose.x + ds * math.cos(yaw), pose.y + ds * math.sin(yaw), yaw
                )
                distance += ds
                ticks += 1
                updates += 1
            reached = g.reached(pose)
            if learner is not None:
                # Tabular Q-learning over preview distance only. Penalize
                # steering effort, lack of progress and controller vetoes.
                row = q.setdefault(s, [0.0, 0.0, 0.0])
                reward = (
                    before.distance(target)
                    - pose.distance(target)
                    - 0.2 * effort
                    - 0.02
                )
                reward += 0.3 * reached - 1.0 * stopped
                future = (
                    0 if reached or stopped else max(q.get(state(g, pose), [0.0] * 3))
                )
                row[choice] += 0.15 * (reward + 0.9 * future - row[choice])
            if reached or stopped:
                break
        if previous == pose:
            break
        previous = pose
    stop = track.command(dict(stop=True), vars(pose))
    return dict(
        arrived=arrived,
        error=round(goal.distance(pose), 3),
        distance=round(distance, 3),
        turns=turns,
        updates=updates,
        predictions=predictions,
        seconds=round(ticks * DT, 2),
        last_speed=stop,
    )


def learn(count, seed=0):
    rng = Random(seed)
    q = {}
    for i in range(count):
        episode(seed + i, 1 if i % 2 else -1, q=q, learner=rng)
    return q


def evaluate(q, count, seed=100000):
    results = [episode(seed + i, 1 if i % 2 else -1, q=q) for i in range(count)]
    return dict(
        trials=count,
        arrived=sum(r["arrived"] for r in results),
        mean_seconds=round(sum(r["seconds"] for r in results) / count, 3),
        mean_error_m=round(sum(r["error"] for r in results) / count, 3),
    )


def demonstrations(count):
    # Only for checking the learning pipeline. Labels use the latent desired
    # route bearing, not actual field commands or operator corrections.
    for i in range(count):
        rng = Random(i + 80000)
        yaw = rng.uniform(-0.85, 0.85)
        stop = rng.random() < 0.2
        action = (
            "stop"
            if stop
            else "left"
            if yaw > 0.28
            else "right"
            if yaw < -0.28
            else "forward"
        )
        theta = yaw + rng.gauss(0, 0.13)
        reach = 0.07 if stop else 1.5
        pred = dict(
            stop=False,
            speed=[0.3, 0, rng.gauss(0, 0.5)],
            waypoints=[
                [
                    reach * j / 10 * math.cos(theta),
                    reach * j / 10 * math.sin(theta),
                    theta,
                ]
                for j in range(1, 11)
            ],
        )
        yield dict(
            site=f"sim-{i % 5}",
            date="simulation",
            run=f"simulation-{i}",
            action=action,
            prediction=pred,
        )


if __name__ == "__main__":
    from learning import train

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=250)
    args = parser.parse_args()
    if not 1 <= args.episodes <= 10000:
        parser.error("episodes 取值 1 到 10000")
    policy = learn(args.episodes)
    report = dict(
        simulation_only=True,
        model_source="synthetic",
        episodes=args.episodes,
        baseline=evaluate(None, 100),
        learned=evaluate(policy, 100),
        q=policy,
        **train(list(demonstrations(1000))),
    )
    with args.out.open("x") as f:
        json.dump(report, f, allow_nan=False)
    print({k: v for k, v in report.items() if k not in ("q", "model")})
