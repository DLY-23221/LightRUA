"""Shared values at the boundary of dispatch and observation."""

from enum import Enum, auto
from typing import NamedTuple

from trail import Pose

NEW_VIEW = "视角已更新。重新定位当前目标，不能用旧图证明到达。"


class EndpointReview(NamedTuple):
    step: int
    first_stamp: float
    generation: int
    pose: Pose
    after: float
    location: tuple[int, int] | None = None
    range_source: str = "semantic"
    entry: dict | None = None


class Refresh(Enum):
    RETRY = auto()


class MissionDeferred(RuntimeError):
    """Non-motion resource unavailable. Keep the user's current navigation step."""


class FrontInterrupted(MissionDeferred):
    """The active command was revoked. Only this exact incident can be settled."""

    def __init__(self, message, trip):
        super().__init__(message)
        self.trip = trip


class ReplanRequired(Exception):
    """Unwind the entire old skill, including its parent behaviour and observations."""

    def __init__(self, incident, snapshot):
        super().__init__("前视制动后重新规划")
        self.incident = incident
        self.snapshot = snapshot


class StalePrediction(RuntimeError):
    """The current inference cannot be used for motion."""
