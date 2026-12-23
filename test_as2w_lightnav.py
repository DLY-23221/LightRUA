"""Offline client regression tests. No DDS initialization or robot connection."""

from collections import deque
from contextlib import nullcontext, redirect_stdout
import io
import json
import unittest
from unittest.mock import Mock, patch

import as2w_lightnav as client


class Session:
    """One prediction every other frame, with interleaved history acknowledgements."""

    def __init__(self, predictions, task):
        self.predictions = iter(predictions)
        self.task = task
        self.replies = deque()
        self.seq = 0
        self.resets = 0

    def send(self, message):
        request = json.loads(message)
        action, data = request["action"], request["data"]
        reply = {"rc": 0}
        if action == "login":
            reply.update(task=self.task, horizon=3, waypoint_dt_s=0.1)
        elif action == "reset":
            self.resets += 1
        else:
            assert data["seq"] == self.seq
            self.seq += 1
            reply.update(seq=data["seq"])
            if data["instruction"]:
                result = next(self.predictions, None)
                if result is None:
                    raise KeyboardInterrupt
                stop, visible = result
                reply.update(stop=stop, visible=visible, latency_ms=120)
                if not stop:
                    reply["actions"] = {"actions": [[.1, 0, 0], [.2, 0, 0], [.3, 0, 0]]}
        self.replies.append(json.dumps({"action": action, "data": reply}))
        self.delay = bool(data.get("instruction"))

    def recv(self, timeout=None):
        if self.delay:
            self.delay = False
            raise TimeoutError
        return self.replies.popleft()


GO = (False, True)
STOP = (True, True)


class FollowTests(unittest.TestCase):
    def simulate(self, predictions, continuous=True, task="tracking", stop_rc=0):
        ws = Session(predictions, task)
        camera, sport = Mock(), Mock()
        camera.GetImageSample.return_value = (0, b"test")
        sport.Move.return_value = 0
        sport.StopMove.return_value = stop_rc
        with patch.object(client, "connect", return_value=nullcontext(ws)) as connect, \
                patch.object(client, "robot_body", return_value={}), \
                patch.object(client.time, "sleep"), redirect_stdout(io.StringIO()):
            client.execute(camera, "Follow.", sport, 0.3, task, continuous=continuous)
        connect.assert_called_once()
        self.assertEqual(ws.resets, 1)
        for call in sport.Move.call_args_list:
            self.assertAlmostEqual(call.args[0], 0.3)
        return [call[0] for call in sport.mock_calls]

    def test_wait_clear_old_path_resume_and_interrupt(self):
        calls = self.simulate([GO, GO, STOP, STOP, GO, GO])
        # The final prediction is interrupted on its first Move by the next send.
        self.assertEqual(calls, ["Move", "Move", "StopMove", "Move", "StopMove"])

    def test_loss_and_unknown_break_confirmation(self):
        for visible in (False, None):
            lost = (False, visible)
            calls = self.simulate([GO, GO, lost, GO, lost, GO, GO])
            self.assertEqual(calls, ["Move", "Move", "StopMove", "Move", "StopMove"])

    def test_wait_from_first_frame_until_interrupt(self):
        calls = self.simulate([STOP, STOP, GO, STOP, GO, (False, None)])
        self.assertEqual(calls, ["StopMove"])

    def test_failed_stop_ends_session(self):
        with self.assertRaises(SystemExit):
            self.simulate([GO, GO, STOP, GO, GO], stop_rc=-1)

    def test_one_shot_still_exits_on_stop(self):
        for task in ("tracking", "vlnce"):
            calls = self.simulate([GO, STOP, GO], continuous=False, task=task)
            self.assertEqual(calls, ["Move", "Move", "StopMove"])

    def test_trace_is_file_only_with_aligned_frames(self):
        import tempfile
        from pathlib import Path
        from lightRUA.navtrace import Trace, read
        with tempfile.TemporaryDirectory() as tmp:
            trace = Trace(Path(tmp))
            with patch.object(client.sys.stdin, "isatty", return_value=True), \
                    patch.object(client, "Trace", return_value=trace):
                self.simulate([GO, STOP], continuous=False, task="vlnce")
            events = list(read(trace.path))
        self.assertEqual(events[0]["kind"], "segment")
        self.assertEqual(events[-1]["kind"], "brake")
        preds = [e for e in events if e["kind"] == "prediction"]
        self.assertEqual(len(preds), 2)
        self.assertTrue(all(e["age_ms"] >= 0 for e in preds))
        self.assertFalse(any("image" in e for e in events))
