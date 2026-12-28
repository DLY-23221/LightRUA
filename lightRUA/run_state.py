"""Mission values survive a pause. Worker resources and observations do not.

Like agents.run_state.RunState, project an explicit state schema and detach the
result before it can be resumed. No controller, I/O port or thread is copied.
"""

from collections import deque
from copy import deepcopy
from dataclasses import dataclass, field, fields
from threading import Thread

import harness
import instance
import route_memory
from decision_runtime import Session
from exploration import Fork
from location_belief import Belief
from navigation import Executive, Progress
from planner import Journey
from route_grid import Costmap
from spatial import SequenceCache
from trail import Guide, Pose, Trail
from turns import Turn


@dataclass(kw_only=True, eq=False, repr=False)
class MissionState:
    """Allowlist of business state. Extend only for data that can cross workers."""

    j: Journey | None = None
    trail: Trail = field(default_factory=Trail)
    executive: Executive = field(default_factory=Executive)
    candidates: harness.Candidates = field(default_factory=harness.Candidates)
    bound_objects: dict = field(default_factory=dict)
    view_steps: dict = field(default_factory=dict)
    turn: Turn | None = None
    here: int | None = None
    sent: bool = False
    grid: Costmap | None = None
    grid_step: int | None = None
    route_attempts: int = 0

    person: dict | None = None
    tracking_first: bool = False
    search_phase: str | None = None
    sweeps: int = 0

    recovery_history: harness.RecoveryHistory = field(
        default_factory=harness.RecoveryHistory
    )
    replans: list = field(default_factory=list)
    outcomes: list = field(default_factory=list)
    approach_checks: set = field(default_factory=set)
    final_rechecks: dict = field(default_factory=dict)
    reoriented: set = field(default_factory=set)
    failed_exits: list = field(default_factory=list)
    extra_views: dict = field(default_factory=dict)
    park_check: tuple | None = None

    def parked_goal(self):
        return (
            self.j is not None
            and self.park_check is not None
            and self.park_check[0] == self.j.index
        )

    def prepare_resume(self):
        # Confirmation pairs and unfinished outcomes require uninterrupted evidence.
        if self.j:
            self.j.confirmed = None
        if not self.j or self.j.done or self.j.current["kind"] != "turn":
            self.turn = None
        self.executive.pending_aim = None
        self.executive.landmark.independent = False
        self.recovery_history.pending = None
        self.recovery_history.last_scan = None

    def bridge_gap(self, generation):
        """Keep measured HOME and completed visits after a verified short gap."""
        self.trail.generation = generation
        self.trail.active = self.trail.guide_index = None
        self.executive = Executive()
        self.candidates = harness.Candidates()
        self.replans.clear()
        self.failed_exits.clear()
        self.bound_objects.clear()
        self.view_steps.clear()
        self.grid = self.grid_step = None
        self.approach_checks.clear()
        self.sent = False
        self.here = None


@dataclass(frozen=True, slots=True)
class ResumePoint:
    """Value snapshot taken under the live lock at revocation, not at restart."""

    site: str
    text: str
    drive: bool
    mission: MissionState
    first: dict | None
    decisions: Session
    epoch: int
    deadline: float

    @classmethod
    def capture(cls, worker):
        # Preserve internal route references, never share a mutable target with the tab.
        mission = MissionState(
            **{f.name: getattr(worker, f.name) for f in fields(MissionState)}
        )
        mission, first = deepcopy(mission), deepcopy(worker.c.first)
        mission.prepare_resume()
        return cls(
            worker.site,
            worker.text,
            worker.drive,
            mission,
            first,
            Session(worker.decisions),
            worker.handoff.epoch,
            worker.deadline,
        )

    def restore(self, site, drive):
        if site != self.site or drive != self.drive:
            raise ValueError("请在原场地以原任务模式继续")
        return deepcopy((self.mission, self.first))


@dataclass(kw_only=True, slots=True)
class Telemetry:
    """One attempt's outputs. Report readers receive values, never this writer."""

    steps: list = field(default_factory=list)
    index: int = 0
    current: int | None = None
    scene: str = ""
    local: str = ""
    pred: dict | None = None
    guidance: dict | None = None
    retrieval: dict | None = None
    predictions: int = 0
    skipped: int = 0
    calls: int = 0
    cloud: dict = field(
        default_factory=lambda: dict(
            model="", ms=None, background=0, local_checks=0, local_plan=False
        )
    )

    def snapshot(self):
        return deepcopy({f.name: getattr(self, f.name) for f in fields(self)})

    def reconnect(self, mission):
        # Retain budgets within a task, never the previous frame or its commands.
        return Telemetry(
            calls=self.calls,
            cloud=deepcopy(self.cloud),
            predictions=self.predictions,
            skipped=self.skipped,
            steps=deepcopy(mission.j.steps),
            index=mission.j.index,
            current=mission.here,
        )


@dataclass(kw_only=True, eq=False, repr=False)
class AttemptState(MissionState):
    """New for each worker, including after a manual pause or a link gap."""

    telemetry: Telemetry = field(default_factory=Telemetry)
    # Background work and tickets belong to this worker alone.
    review_thread: Thread | None = None
    review_ref: bytes | None = None
    trial_deadline: float | None = None
    handoff: harness.Handoff = field(default_factory=harness.Handoff)
    observation_cache: harness.ObservationCache = field(
        default_factory=harness.ObservationCache
    )
    prefetch: harness.Latest = field(default_factory=harness.Latest)
    prefetch_stamp: float = -1.0
    reflection: dict | None = None
    continuation: object | None = None

    # Current view and local tracking.
    leg_frames: deque = field(default_factory=lambda: deque(maxlen=16))
    approach_frames: deque = field(default_factory=lambda: deque(maxlen=18))
    instance_seed: tuple | None = None
    instance_key: tuple | None = None
    instance_support: set | None = None
    instance_frames: list = field(default_factory=list)
    endpoint_checks: set = field(default_factory=set)
    endpoint_pending: object | None = None
    hint_pose: Pose | None = None
    watch_visual: bool = False
    visual_leg: bool = False
    visual_hint: tuple | None = None
    observation_pose: Pose | None = None
    observation_rgb: bytes | None = None
    location_candidate: tuple | None = None
    near_stamp: float | None = None
    last_sighting: tuple | None = None
    memory: deque = field(default_factory=lambda: deque(maxlen=8))
    reference: bytes | None = None

    # Map projections, evidence and cost estimates are refreshed after a pause.
    pending_rays: list = field(default_factory=list)
    survey_samples: list = field(default_factory=list)
    mapped_frame: tuple | None = None
    sfm_cache: dict = field(default_factory=dict)
    sequence_cache: SequenceCache = field(default_factory=SequenceCache)
    belief: Belief = field(default_factory=Belief)
    sfm_refs: set = field(default_factory=set)
    direct_maps: dict = field(default_factory=dict)
    pivot_maps: dict = field(default_factory=dict)
    track_seed: instance.TrackSeed | None = None
    growth: instance.Growth | None = None
    growth_origin: Pose | None = None
    pending_approach: tuple | None = None
    box_flow: instance.BoxFlow | None = None
    aim_pixel: float | None = None
    entry_probe: tuple | None = None
    edge_watch: instance.EdgeWatch | None = None
    edge_view: tuple | None = None
    park_scale: bool = False
    park_box: bool = False
    park_projection: object | None = None
    park_watch: route_memory.Approach | None = None
    local_range_stamp: float | None = None
    approach_watch: route_memory.Approach | None = None
    approach_due: bool = False
    window: harness.ObservationWindow = field(default_factory=harness.ObservationWindow)
    stop_delays: deque = field(default_factory=lambda: deque(maxlen=5))
    goal_estimate: route_memory.GoalEstimate = field(
        default_factory=route_memory.GoalEstimate
    )
    final_origin: Pose | None = None

    # Control state, including all commands that may still be in flight.
    motion_serial: int = 0
    last_motion_sample: object | None = None
    motion_until: float = 0.0
    monitor: harness.Monitor = field(default_factory=harness.Monitor)
    watch_guide: Guide | None = None
    waiting_fork: Fork | None = None
    last_recovery: tuple | None = None
    exit_conflict: bool = False
    exit_side: str = ""
    shared_heading: bool = False
    observed_path: list = field(default_factory=list)
    disconnected_route: bool = False
    block_candidate: tuple | None = None
    scan_axis: tuple | None = None
    front_hold: str = ""
    front_trip: object | None = None
    front_jpeg: bytes | None = None
    front_level: str | None = None
    front_sectors: tuple | None = None
    flank_origin: tuple | None = None
    last_twist: list | None = None
    plan: dict | None = None
    progress: Progress | None = None
    rotated: bool = False
    route_hit: bool = False
    hint: dict | None = None
    stops: int = 0
    departure_trace: tuple | None = None
    route_exhausted: bool = False
    route_miss: object | None = None
    grid_deviation: bool = False
