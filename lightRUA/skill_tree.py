"""Tick only at segment boundaries. Open-RUA owns execution and stop acknowledgements."""

import uuid
import py_trees as bt
from task_graph import solve


class Choose(bt.behaviour.Behaviour):
    def __init__(self, board, name, select):
        super().__init__(name)
        self.board, self.select = board, select

    def update(self):
        selected = self.select(self.board)
        if not selected:
            return bt.common.Status.FAILURE
        self.board.choice = selected
        return bt.common.Status.SUCCESS


class Dispatch(bt.behaviour.Behaviour):
    """Consume a single boundary decision. Never retry a side effect on the same tick."""

    def __init__(self, board):
        super().__init__("Open-RUA")
        self.board = board
        self.call = None

    def update(self):
        b = self.board
        choice, b.choice = b.choice, None
        b.result = self.call(choice)
        if b.result is False or b.result == "recheck_course":
            return bt.common.Status.FAILURE
        return bt.common.Status.SUCCESS


class SkillTree:
    def __init__(self):
        b = self.board = bt.blackboard.Client(
            name="mission", namespace="/mission_" + uuid.uuid4().hex
        )
        for key in (
            "step",
            "choice",
            "route",
            "visible",
            "recovery",
            "allowed",
            "plan",
            "result",
        ):
            b.register_key(key=key, access=bt.common.Access.WRITE)
        self.root = bt.composites.Selector(
            name="Mission",
            memory=False,
            children=[
                Choose(
                    b, "Recover", lambda s: s.plan[0] if s.recovery and s.plan else None
                ),
                Choose(
                    b,
                    "Route",
                    lambda s: "route_follow" if not s.recovery and s.route else None,
                ),
                Choose(
                    b,
                    "Approach",
                    lambda s: "navigate" if not s.recovery and s.visible else None,
                ),
                Choose(b, "Search", lambda s: "explore" if not s.recovery else None),
            ],
        )
        self.dispatch = Dispatch(b)
        b.result = None

    def execute(self, step, call):
        b = self.board
        if b.step != step or not b.choice:
            b.choice = None
            raise RuntimeError("当前步骤无未执行的动作")
        self.dispatch.call = call
        try:
            self.dispatch.tick_once()
            return b.result
        finally:
            self.dispatch.call = None

    def choose(self, step, *, route=False, visible=True, recovery=(), allowed=()):
        b = self.board
        b.step, b.route, b.visible = step, route, visible
        b.recovery, b.allowed = tuple(recovery), tuple(allowed)
        b.choice = None
        b.plan = []
        if route or not visible or recovery:
            facts = (
                {"recoverable"}
                if recovery
                else {"known", "located"}
                if route
                else {"unknown"}
            )
            if recovery:
                # Prefer geometry-ranked skills, excluding failed or unreachable branches.
                for name in recovery:
                    if name not in allowed:
                        continue
                    b.plan = solve(facts, "viewpoint", [name]) or []
                    if b.plan:
                        break
            else:
                b.plan = solve(facts, "visited") or []
            if not b.plan:
                return None
        self.root.tick_once()
        if b.plan and not recovery and b.plan[0] != b.choice:
            raise RuntimeError("技能计划与当前状态冲突")
        return b.choice

    def close(self):
        self.board.unregister_all_keys()
