"""Real py_trees + Open-RUA executor, simulated actions, no robot or cloud."""

import unittest
from unittest.mock import MagicMock, patch
from py_trees.common import Status
from skill_tree import SkillTree
from rua_runtime import MissionTools


class Boundary(unittest.TestCase):
    def setUp(self):
        self.tree = SkillTree()
        self.addCleanup(self.tree.close)

    def test_close_unregisters_every_client_and_abandons_unissued_plan(self):
        from py_trees.blackboard import Blackboard

        tree = self.tree
        uid = tree.board.unique_identifier
        self.assertIn(uid, Blackboard.clients)
        tree.choose(0, route=True)
        tree.close()
        self.assertFalse(tree.dispatch.ticket)
        self.assertNotIn(uid, Blackboard.clients)

    def test_root_tracks_dispatch_and_cannot_retry_on_same_tick(self):
        tree = self.tree
        self.assertEqual(tree.choose(0, visible=False), "explore")
        self.assertEqual(tree.root.status, Status.RUNNING)
        self.assertEqual(tree.dispatch.status, Status.RUNNING)
        call = MagicMock(return_value="flank_review")
        self.assertEqual(tree.execute(0, call), "flank_review")
        call.assert_called_once_with("explore")
        self.assertEqual(tree.root.status, Status.FAILURE)
        self.assertEqual(tree.choose(0, visible=True), "navigate")
        self.assertIsNone(tree.board.result)
        tree.execute(0, lambda skill: None)  # segment does not return a receipt
        self.assertEqual(tree.root.status, Status.SUCCESS)

    def test_missing_observation_is_not_inspection_success(self):
        tree = self.tree
        tree.choose(1, recovery=["inspect_detail"], allowed=["inspect_detail"])
        self.assertIsNone(tree.execute(1, lambda skill: None))
        self.assertEqual(tree.root.status, Status.FAILURE)

    def test_discard_attempt_after_error(self):
        tree = self.tree
        tree.choose(1)
        tree.execute(1, lambda skill: "earlier-frame")
        tree.choose(1)
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            tree.execute(1, MagicMock(side_effect=RuntimeError("interrupted")))
        self.assertIsNone(tree.board.result)
        self.assertIsNone(tree.board.choice)
        self.assertFalse(tree.executing)
        self.assertNotEqual(tree.root.status, Status.SUCCESS)
        with self.assertRaises(RuntimeError):
            tree.execute(1, self.fail)
        self.assertEqual(tree.choose(1, route=True), "route_follow")

    def test_blackboard_output_is_not_an_authority_to_replace_a_selected_skill(self):
        tree = self.tree
        tree.choose(0)
        tree.board.choice = "retreat"
        tree.board.plan[0] = "retreat"
        with self.assertRaises(RuntimeError):
            tree.execute(0, self.fail)
        self.assertIsNone(tree.board.choice)

    def test_replanning_cancels_unissued_ticket_and_ranked_recovery_does_not_fall_through(
        self,
    ):
        tree = self.tree
        tree.choose(0, route=True)
        self.assertIsNone(tree.choose(0, recovery=["scan_left"], allowed=[]))
        self.assertEqual(tree.root.status, Status.FAILURE)
        with self.assertRaises(RuntimeError):
            tree.execute(0, self.fail)
        self.assertEqual(
            tree.choose(0, recovery=["scan_left", "retreat"], allowed=["retreat"]),
            "retreat",
        )
        call = MagicMock(return_value=False)
        tree.execute(0, call)
        call.assert_called_once_with("retreat")
        self.assertEqual(tree.root.status, Status.FAILURE)

    def test_no_recursive_dispatch_during_running_action(self):
        tree = self.tree

        def segment(skill):
            with self.assertRaises(RuntimeError):
                tree.choose(0, visible=True)
            self.assertEqual(tree.executing, ("navigate",))
            return True

        tree.choose(0)
        self.assertTrue(tree.execute(0, segment))
        with self.assertRaises(RuntimeError):
            tree.execute(0, self.fail)

    def test_bad_cached_plans_never_crash_foreground_solver(self):
        for prepared in (
            ["navigate"],
            {"navigate": {"step": "navigate"}},
            {"navigate": 1},
        ):
            with self.subTest(prepared=prepared):
                self.assertEqual(self.tree.choose(0, prepared=prepared), "navigate")
                self.assertFalse(self.tree.used_plan)

    def test_valid_plan_skips_solver_and_uses_actual_plan_on_dispatch(self):
        proposal = ["explore", "observe_scene", "navigate"]
        with patch("task_graph._solve", side_effect=AssertionError("cold planner")):
            self.tree.choose(1, visible=False, prepared={"explore": proposal})
        self.assertTrue(self.tree.used_plan)
        proposal.clear()
        self.assertEqual(
            self.tree.execute(1, lambda _: self.tree.executing),
            ("explore", "observe_scene", "navigate"),
        )


class BoundCalls(unittest.TestCase):
    def setUp(self):
        self.run = r = MagicMock()
        r.c.motor.moving = False
        r.c.feedback.expected_stop = None
        r.frame.return_value = (7, b"before")
        r.frame_after.return_value = (8, b"after")
        self.tools = MissionTools(r)
        self.addCleanup(self.tools.close)

    def test_serial_tool_binding_lasts_until_result_delivered(self):
        def segment(*_):
            with self.assertRaises(RuntimeError):
                self.tools.call("turn_relative", 15)
            return "flank_review"

        self.run.segment.side_effect = segment
        self.assertEqual(self.tools.call("explore", "goal"), "flank_review")
        self.run.execute_turn.assert_not_called()
        self.assertEqual(self.tools.take_snapshot(), (8, b"after"))

    def test_missing_frame_does_not_produce_successful_inspection_receipt(self):
        self.run.observe.return_value = None
        self.assertIsNone(self.tools.call("inspect_detail", 1, "review", "patch"))
        done = [
            e.kwargs["success"]
            for e in self.run.record.call_args_list
            if e.args[0] == "rua_tool" and e.kwargs["phase"] == "finished"
        ]
        self.assertEqual(done, [False])
        self.run.await_stop.assert_not_called()

    def test_executor_cannot_claim_success_without_consuming_local_arguments(self):
        with patch.object(self.tools.executor, "call") as broken:
            broken.return_value.output.success = True
            with self.assertRaisesRegex(RuntimeError, "回执"):
                self.tools.call("turn_relative", 90)
        self.run.execute_turn.assert_not_called()
        self.run.execute_turn.return_value = True
        self.assertTrue(self.tools.call("turn_relative", 15))
        self.run.execute_turn.assert_called_once_with(15)

    def test_refresh_rejects_nonfinite_timestamp(self):
        self.run.segment.return_value = "flank_review"
        self.run.frame_after.return_value = (float("nan"), b"invalid")
        with self.assertRaises(RuntimeError):
            self.tools.call("explore", "goal")
        self.assertIsNone(self.tools.take_snapshot())
        self.run.segment.assert_called_once()
