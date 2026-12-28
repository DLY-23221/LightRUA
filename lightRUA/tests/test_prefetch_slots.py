"""Exercise the live capture / next-step handoff without a robot or planner."""

import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import harness
import observation_runtime
from trail import Pose


def key(step, revision=3):
    return "hall", "run", 1, step, 2, f"goal-{step}", revision, (), "go", None


class PreparationSlots(unittest.TestCase):
    def setUp(self):
        self.reader = harness.Latest()
        self.addCleanup(self.reader.close)
        self.pose = Pose(0, 0, 0)

    def test_capture_prepares_current_after_next_and_hands_off(self):
        reader = self.reader
        future = reader.reserve(key(1), 10, self.pose)
        reader.publish(future, {"hint": {"xy": [4, 3]}})
        run = SimpleNamespace(
            c=SimpleNamespace(
                lock=threading.Lock(),
                authorized=True,
                feedback=SimpleNamespace(track=SimpleNamespace(generation=2)),
                db=SimpleNamespace(view=lambda site: {"nodes": []}),
            ),
            register_route=Mock(),
            check=Mock(),
            handoff=SimpleNamespace(report=None),
            continuation=None,
            site="hall",
            picture_ids=[],
            search_phase=None,
            frame=lambda: (11, b"img"),
            prefetch_path="db",
            prefetch=reader,
            preparation_key=lambda index, generation: key(index),
            record=Mock(),
            j=SimpleNamespace(index=0, current={"kind": "go"}),
        )
        view = observation_runtime.Observation(
            None, None, None, None, lambda *_: self.pose
        )
        with (
            patch.object(harness, "skill_proposals", return_value={}),
            patch.object(
                harness, "prepare", return_value={"hint": {"xy": [1, 2]}}
            ) as prepare,
        ):
            observation_runtime.capture(run, view)
            run.record.assert_called_once_with(
                "preparation_requested",
                target_step=0,
                revision=3,
                stamp=11,
                refresh=True,
            )
            self.assertTrue(self.wait_ready(key(0), 11))
            run.j.index = 1
            observation_runtime.capture(run, view)
            self.assertEqual(prepare.call_count, 1)
            self.assertEqual(reader.get(key(0), 11, self.pose)["hint"]["xy"], [1, 2])
            self.assertEqual(reader.get(key(1), 11, self.pose)["hint"]["xy"], [4, 3])

    def wait_ready(self, target, stamp):
        with self.reader.lock:
            return self.reader.lock.wait_for(
                lambda: self.reader.get(target, stamp, self.pose) is not None, timeout=2
            )

    def test_superseded_completion_is_discarded_per_step(self):
        reader = self.reader
        old = reader.reserve(key(0), 1, self.pose)
        new = reader.reserve(key(0, 4), 2, self.pose)
        future = reader.reserve(key(1, 4), 2, self.pose)
        reader.publish(new, {"hint": {"xy": [1, 2]}})
        reader.publish(future, None)
        reader.publish(old, {"hint": {"xy": [8, 9]}, "plans": {"stale": []}})
        k = key(0, 4)
        self.assertIsNone(reader.symbolic(k))
        self.assertEqual(reader.read(key(1, 4), 3, self.pose)[0], "failed")
        self.assertEqual(reader.get(k, 3, self.pose)["hint"]["xy"], [1, 2])
        for pos, replacement in enumerate(
            ("s", "r", 3, 1, 4, "g", 5, (1,), "return", 4)
        ):
            self.assertIsNone(
                reader.get(k[:pos] + (replacement,) + k[pos + 1 :], 3, self.pose)
            )
        for stamp, pose in (
            (1, self.pose),
            (11, self.pose),
            (3, Pose(0.16, 0, 0)),
            (3, Pose(0, 0, 0.12)),
        ):
            self.assertIsNone(reader.get(k, stamp, pose))
        reader.reserve(key(2), 3, self.pose)
        self.assertIsNone(reader.get(k, 3, self.pose))

    def test_one_worker_coalesces_pending_requests_for_both_steps(self):
        reader = self.reader
        started, resume = threading.Event(), threading.Event()
        calls = []

        def prepare(path, k, pose, *, plans):
            calls.append((k[3], k[6], threading.current_thread()))
            started.set()
            resume.wait(2)
            return {"hint": {"xy": [k[3], k[6]]}}

        with (
            patch.object(harness, "skill_proposals", return_value={}),
            patch.object(harness, "prepare", side_effect=prepare),
        ):
            reader.submit(key(1), 1, self.pose, "db")
            try:
                self.assertTrue(started.wait(2))
                for i in (0, 1):
                    for rev in (4, 5):
                        self.assertTrue(reader.submit(key(i, rev), 2, self.pose, "db"))
                    self.assertFalse(reader.submit(key(i, 5), 3, self.pose, "db"))
            finally:
                resume.set()
            for i in (0, 1):
                self.assertTrue(self.wait_ready(key(i, 5), 3))
                self.assertEqual(
                    reader.get(key(i, 5), 3, self.pose)["hint"]["xy"], [i, 5]
                )
        self.assertCountEqual([(s, r) for s, r, _ in calls], [(1, 3), (0, 5), (1, 5)])
        self.assertEqual({thread for _, _, thread in calls}, {reader.worker})
