"""One py_trees sequence per segment. Only the foreground tick can run a skill."""

import uuid
from collections.abc import Mapping

import py_trees as bt
from py_trees.common import Status

from task_graph import solve, valid_proposal, outcome


class Plan(bt.behaviour.Behaviour):
    """Select one admissible plan on current facts; speculative plans have no authority."""

    def __init__(self, board, name, first, facts, applies):
        super().__init__(name)
        self.board, self.first, self.facts, self.applies = board, first, facts, applies

    def update(self):
        b = self.board
        if b.recovery or not self.applies(b):
            return Status.FAILURE
        plan = b.prepared.get(self.first)
        if valid_proposal(plan, self.facts, self.first):
            b.used_plan = True
        else:
            # A single navigation action can be solved without a planner cold start.
            skills = ("navigate",) if self.first == "navigate" else None
            plan = solve(self.facts, "visited", skills)
            if not valid_proposal(plan, self.facts, self.first):
                return Status.FAILURE
        b.plan = list(plan)
        return Status.SUCCESS


class Recover(bt.behaviour.Behaviour):
    """Respect the geometric rank and the available subset, without dispatching here."""

    def __init__(self, board):
        super().__init__("Recover")
        self.board = board

    def update(self):
        b = self.board
        for name in b.recovery:
            if name in b.allowed:
                plan = solve({"recoverable"}, "viewpoint", (name,))
                if plan:
                    b.plan = plan
                    return Status.SUCCESS
        return Status.FAILURE


class Dispatch(bt.behaviour.Behaviour):
    """Wait for the live caller. No fallback movement on a failed action tick."""

    def __init__(self, board):
        super().__init__("Open-RUA")
        self.board = board
        self.ticket = self.call = None

    def initialise(self):
        b = self.board
        self.ticket = (b.step, tuple(b.plan))
        b.choice = b.plan[0]

    def update(self):
        if self.call is None:
            return Status.RUNNING
        b = self.board
        skill, b.choice = b.choice, None
        b.result = self.call(skill)
        return (
            Status.SUCCESS if outcome(skill, b.result) == "complete" else Status.FAILURE
        )

    def terminate(self, new_status):
        self.ticket = self.call = None
        self.board.choice = None


class SkillTree:
    valid_proposal = staticmethod(valid_proposal)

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
            "prepared",
            "used_plan",
        ):
            b.register_key(key=key, access=bt.common.Access.WRITE)
        select = bt.composites.Selector(
            name="Plan",
            memory=False,
            children=[
                Recover(b),
                Plan(
                    b, "Route", "route_follow", {"known", "located"}, lambda s: s.route
                ),
                Plan(
                    b,
                    "Approach",
                    "navigate",
                    {"visible"},
                    lambda s: not s.route and s.visible,
                ),
                Plan(
                    b,
                    "Search",
                    "explore",
                    {"unknown"},
                    lambda s: not s.route and not s.visible,
                ),
            ],
        )
        self.dispatch = Dispatch(b)
        # First tick prepares. The second resumes at Dispatch, preserving the
        # exact plan that was logged, even if the speculative cache changes.
        self.root = bt.composites.Sequence(
            name="Mission", memory=True, children=[select, self.dispatch]
        )
        self.executing = ()
        b.result = b.choice = None
        b.used_plan = False

    @property
    def used_plan(self):
        return self.board.used_plan

    def choose(
        self, step, *, route=False, visible=True, recovery=(), allowed=(), prepared=None
    ):
        if self.executing:
            raise RuntimeError("动作执行中不能覆盖当前计划")
        if self.root.status == Status.RUNNING:
            self.root.stop(Status.INVALID)
        b = self.board
        b.step, b.route, b.visible = step, route, visible
        b.recovery, b.allowed = tuple(recovery), tuple(allowed)
        b.result = b.choice = None
        b.plan, b.used_plan = [], False
        b.prepared = prepared if isinstance(prepared, Mapping) else {}
        try:
            self.root.tick_once()
            return b.choice
        finally:
            b.prepared = {}

    def execute(self, step, call):
        b = self.board
        ticket = self.dispatch.ticket
        if self.executing:
            raise RuntimeError("动作执行中不能重复下发")
        if (
            not ticket
            or step != b.step
            or ticket != (step, tuple(b.plan))
            or b.choice != ticket[1][0]
            or not callable(call)
        ):
            self.root.stop(Status.INVALID)
            raise RuntimeError("当前步骤无未执行的动作")
        self.executing = ticket[1]
        self.dispatch.call = call
        try:
            self.root.tick_once()
            return b.result
        finally:
            self.executing = ()
            if self.root.status == Status.RUNNING:
                self.root.stop(Status.INVALID)

    def close(self):
        if self.root.status == Status.RUNNING:
            self.root.stop(Status.INVALID)
        if self.board.unique_identifier in bt.blackboard.Blackboard.clients:
            self.board.unregister()
