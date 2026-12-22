import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import adapters
from live import Live, Run
from planner import Journey, Places
from trail import Mark, Pose


class Geometry(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "test.db"
        self.db = Places(self.path)
        self.addCleanup(self.db.close)
        self.goal = "图书馆南入口"

    def test_one_ray_has_no_range_and_poor_parallax_cannot_create_a_place(self):
        m = self.db.spatial
        p = Pose(1, 2, 0)
        m.note("A", "r", 1, self.goal, 1, p, 650)
        hint = m.hint("A", "r", 1, self.goal, p)
        self.assertEqual(hint["bearing_deg"], -15)
        self.assertNotIn("xy", hint)
        m.note("A", "r", 1, self.goal, 2, Pose(2, 2, 0), 650)
        self.assertNotIn("xy", m.hint("A", "r", 1, self.goal, p))
        self.assertIsNone(m.hint("B", "r", 1, self.goal, p))
        self.assertIsNone(m.hint("A", "other", 1, self.goal, p))
        self.assertIsNone(m.hint("A", "r", 2, self.goal, p))
        self.assertIsNone(m.hint("A", "r", 1, "其他入口", p))

    def test_triangulate_reopen_and_clear_only_one_site(self):
        for site in ["A", "B"]:
            for i, (x, y) in enumerate([(0, 0), (0, 2), (1, 0), (1, 2)]):
                yaw = math.atan2(1 - y, 4 - x)
                self.db.spatial.note(site, "r", 3, self.goal, i, Pose(x, y, yaw), 500)
        self.db.spatial.note("A", "r", 3, self.goal, 5, Pose(-1, 0, 2.2), 500)
        reopened = Places(self.path)
        self.addCleanup(reopened.close)

        def hint(site):
            return reopened.spatial.hint(site, "r", 3, self.goal, Pose(2, 1, 0))

        self.assertEqual(hint("A")["xy"], [4.0, 1.0])
        self.assertEqual(hint("A")["bearing_deg"], 0)
        self.assertEqual(hint("A")["inliers"], 4)
        reopened.clear("A")
        self.assertIsNone(hint("A"))
        self.assertEqual(hint("B")["xy"], [4.0, 1.0])

    def test_no_intersection_behind_camera(self):
        m = self.db.spatial
        for i in [0, 1]:
            m.note("A", "r", 3, self.goal, i, Pose(0, i, -0.4 if i == 0 else 0.4), 500)
        self.assertNotIn("xy", m.hint("A", "r", 3, self.goal, Pose(0, 1, 0)))

    def test_visual_match_requires_a_unique_geometric_anchor(self):
        pic = adapters.sample()
        m = self.db.spatial
        m.index("A", "r", 1, 7, pic)
        self.assertEqual(m.locate("A", pic, [7, 8]), 7)
        self.assertIsNone(m.locate("B", pic, [7]))
        self.assertIsNone(m.locate("A", pic, [8]))
        m.index("A", "other", 2, 8, pic)
        self.assertIsNone(m.locate("A", pic, [7, 8]))
        self.db.clear("A")
        self.assertIsNone(m.locate("A", pic, [7]))

    def test_free_return_uses_measured_edges_and_respects_blocked_and_explicit_reverse(
        self,
    ):
        from types import SimpleNamespace

        m = self.db.spatial
        for i, (a, b, d) in enumerate([(1, 2, 3), (2, 3, 4), (3, 4, 1), (4, 1, 2)]):
            marks = [Mark(2 * i, Pose(0, 0, 0), a), Mark(2 * i + 1, Pose(d, 0, 0), b)]
            self.db.traversed("A", SimpleNamespace(id="r", points=marks))
        self.db.link("A", 3, 1)
        self.assertEqual(m.return_path("A", 3, 1, "返回起点", 7), [4, 1])
        self.assertIsNone(m.return_path("A", 3, 1, "按原路返回起点", 7))
        self.assertEqual(m.return_path("A", 3, 1, "无需原路返回起点", 7), [4, 1])
        self.assertIsNone(m.return_path("A", 3, 1, "返回起点", 2))
        self.db.block("A", 4, 1, "r")
        self.assertIsNone(m.return_path("A", 3, 1, "返回起点", 7))


class Boundary(unittest.TestCase):
    def test_delayed_answer_does_not_lose_exposure_pose(self):
        c = Live(":memory:")
        self.addCleanup(c.close)
        c.active = c.driving = c.authorized = True
        r = c.worker = Run(c)
        r.j = Journey([dict(kind="go", goal="A"), dict(kind="go", goal="B")], None)
        r.j.index = 1
        ex = r.executive
        ex.enter(1, r.j.current)
        pic = adapters.sample()
        ex.note(1, 800, Pose(1, 2, 0), pic, 0)
        rows = c.feedback.track.rows
        rows.append(dict(t=10, x=1, y=2, yaw=0))
        now = 10

        def ask(tool, ctx, images):
            nonlocal now
            self.assertEqual(tool, "observe")
            for i in range(100):
                now += 0.05
                rows.append(dict(t=now, x=1, y=2, yaw=0))
            return dict(
                action="help",
                match=0,
                scene="遮挡",
                instruction="Stop.",
                evidence="?",
                target_visible=False,
                ramp_path="none",
            )

        with (
            patch.object(r, "frame", side_effect=lambda: (now, pic)),
            patch.object(r, "ask", side_effect=ask),
            patch.object(r, "execute_turn", return_value=True) as turn,
        ):
            obs, t, img = r.observe(None)
            self.assertTrue(r.look_from_memory(obs, t, img))
            turn.assert_called_once_with(-30)


class Dispatch(unittest.TestCase):
    def setUp(self):
        self.c = c = Live(":memory:")
        self.addCleanup(c.close)
        c.active = c.driving = c.authorized = True
        self.r = r = Run(c)
        c.worker = r
        self.pic = pic = adapters.sample()
        self.a, self.b, self.d = [
            c.db.save(c.site, name, pic) for name in ["甲", "乙", "站台"]
        ]
        r.j = Journey(
            [dict(kind="go", goal="站台"), dict(kind="return", goal="返回起点")], self.a
        )
        r.j.index = 1
        r.here = self.d
        r.executive.enter(1, r.j.current)
        r.trail.points = [
            Mark(101, Pose(0, 0, 0), self.a),
            Mark(102, Pose(3, 0, 0), self.b),
            Mark(103, Pose(3, 4, 0), self.d),
        ]
        c.feedback.track.rows.append(dict(t=1, x=3, y=4, yaw=0))

    def test_known_closure_preempts_even_a_shorter_reverse_guide(self):
        from types import SimpleNamespace

        c, r = self.c, self.r
        c.db.traversed(
            c.site,
            SimpleNamespace(
                id="detour",
                points=[
                    Mark(17, Pose(0, 0, 0), self.d),
                    Mark(18, Pose(8, 0, 0), self.a),
                ],
            ),
        )
        c.db.block(c.site, self.d, self.b, r.trail.id)
        obs = dict(action="help", match=0, instruction="Stop.", evidence="?", scene="?")
        with (
            patch.object(r, "frame", return_value=(1, self.pic)),
            patch.object(r, "ask", return_value=obs),
        ):
            r.observe(self.a)
        self.assertIsNone(r.trail.active)
        self.assertEqual(r.observed_path, [self.a])

    def test_return_dispatch_chooses_measured_shortcut(self):
        r, c = self.r, self.c
        from types import SimpleNamespace

        c.db.traversed(
            c.site,
            SimpleNamespace(
                id="historical",
                points=[
                    Mark(11, Pose(0, 0, 0), self.d),
                    Mark(12, Pose(5, 0, 0), self.a),
                ],
            ),
        )
        obs = dict(action="help", match=0, instruction="Stop.", evidence="?", scene="?")
        with (
            patch.object(r, "frame", return_value=(1, self.pic)),
            patch.object(r, "ask", return_value=obs),
        ):
            r.observe(self.a)
        self.assertIsNone(r.trail.active)
        self.assertEqual(r.observed_path, [self.a])

    def test_ordinary_step_records_future_target_and_skips_full_gallery(self):
        r, c = self.r, self.c
        r.j = Journey(
            [dict(kind="go", goal="书架"), dict(kind="go", goal="讲台")], self.a
        )
        r.executive.enter(0, r.j.current)
        obs = dict(
            action="navigate",
            match=0,
            instruction="Approach the shelf.",
            evidence="?",
            scene="?",
            target_visible=True,
            aim_x=510,
            target_x=505,
            base_y=550,
            sightings=[dict(step=1, image_x=720)],
        )
        with (
            patch.object(r, "frame", return_value=(1, self.pic)),
            patch.object(r, "ask", return_value=obs),
            patch.object(c.db, "gallery", wraps=c.db.gallery) as gallery,
        ):
            r.observe(None)
        gallery.assert_not_called()
        hint = c.db.spatial.hint(c.site, r.trail.id, 1, "讲台", Pose(3, 4, 0))
        self.assertEqual(hint["bearing_deg"], -22)

    def bridge_case(self, path="clear", yaw=0, reset=False):
        r, c = self.r, self.c
        r.j.steps[1] = dict(kind="go", goal="信息台")
        r.executive.enter(1, r.j.current)
        r.trail.points = [
            Mark(50, Pose(3, 4, 0), self.a),
            Mark(51, Pose(2, 4, 0), None),
            Mark(52, Pose(1, 4, yaw), self.d),
        ]
        r.trail.bind(0)
        c.db.spatial.note(c.site, r.trail.id, 1, "信息台", 0.5, Pose(3, 4, 0), 600)
        for t in (2, 3, 4):
            c.feedback.track.rows.append(dict(t=t, x=1, y=4, yaw=yaw))

        def observations():
            yield (3, self.pic)
            if reset:
                c.feedback.track.rows.append(dict(t=4.1, x=2, y=4, yaw=0))
            yield (4, self.pic)

        def segment(task, instruction):
            self.assertEqual(task, "vlnce")
            active = r.trail.active
            self.assertEqual(active.path[-1].id, 51)
            self.assertFalse(active.reached(Pose(1.3, 4, 0)))
            self.assertTrue(active.reached(Pose(1.8, 4, 0)))
            self.assertTrue(active.reached(Pose(1, 4.6, 0)))

        with (
            patch.object(r, "frame", side_effect=observations()),
            patch.object(r, "ask", side_effect=AssertionError("cloud path vote")),
            patch.object(r, "segment", side_effect=segment) as move,
            patch.object(r, "execute_turn", return_value=True) as turn,
        ):
            result = r.recover_view(
                dict(action="help", target_visible=False, exit_path=path), 2, self.pic
            )
            self.assertEqual(r.j.index, 1)
            self.assertIsNone(r.trail.active)
            return bool(result), move.call_count, turn.call_count

    def test_short_map_approach_releases_guide_before_reobserving(self):
        self.assertEqual(self.bridge_case(), (True, 1, 0))

    def test_vantage_behind_requires_turn_and_new_observation(self):
        self.assertEqual(self.bridge_case(yaw=1.1), (True, 0, 1))

    def test_ambiguous_cloud_view_does_not_veto_a_measured_guide(self):
        self.assertEqual(self.bridge_case("unknown"), (True, 1, 0))

    def test_external_change_during_check_invalidates_step(self):
        self.assertEqual(self.bridge_case(reset=True), (False, 0, 0))

    def test_only_one_sample_from_motion_is_read_at_boundary_using_its_own_pose(self):
        r, c = self.r, self.c
        r.j = Journey(
            [dict(kind="go", goal="前台"), dict(kind="go", goal="阅览室")], self.a
        )
        r.executive.enter(0, r.j.current)
        r.trail.points = []
        r.watch_visual = True
        c.feedback.track.rows.clear()
        obs = dict(
            action="navigate",
            match=0,
            instruction="Walk to reception.",
            evidence="?",
            scene="?",
            target_visible=True,
            aim_x=510,
            target_x=505,
            base_y=550,
            sightings=[],
            past_sightings=[dict(step=1, image_x=300)],
        )
        with (
            patch.object(r, "frame", return_value=(6, self.pic)),
            patch.object(r, "ask", return_value=obs) as ask,
        ):
            for i in range(7):
                c.feedback.track.rows.append(dict(t=i, x=i, y=0, yaw=0))
                r.remember(i, self.pic)
            ask.assert_not_called()
            r.watch_visual = False
            r.observe(None)
            ask.assert_called_once()
            refs = ask.call_args.args[1]["references"]
            self.assertEqual(sum("sample_frame" in f for f in refs), 1)
            hint = c.db.spatial.hint(c.site, r.trail.id, 1, "阅览室", Pose(6, 0, 0))
            self.assertLess(hint["observer"][0], 6)
            self.assertNotIn("bearing_deg", hint)
            r.observe(None)
            self.assertFalse(
                any("sample_frame" in f for f in ask.call_args.args[1]["references"])
            )

    def test_retrace_cannot_choose_historical_shortcut(self):
        from planner import local_plan

        self.assertEqual(
            local_plan("前往资料室，然后原路返回起点")[-1]["kind"], "return"
        )


class Archive(unittest.TestCase):
    def test_replay_keeps_task_and_time_boundaries(self):
        from replay_spatial import analyze

        pose = dict(x=0, y=0, yaw=0)
        es = [
            dict(kind="segment", task="vlnce", step=0),
            dict(kind="prediction"),
            dict(kind="cloud_start", tool="review"),
            dict(kind="segment_end"),
            dict(kind="sighting", target_step=1, image_x=800, pose=pose, stamp=1),
            dict(kind="frame", pose=pose, key=3),
            dict(kind="step", step=1, goal="出口"),
            dict(kind="sighting", target_step=1, image_x=350, pose=pose, stamp=3),
        ]
        report = analyze(es)
        self.assertEqual(report["mid_segment_calls"], 1)
        self.assertEqual(report["hints"][0]["bearing_deg"], -30)
        self.assertNotIn("xy", report["hints"][0])

    def test_weak_or_competing_anchor_does_not_suppress_relocalization(self):
        with tempfile.TemporaryDirectory() as tmp:
            places = Places(Path(tmp) / "anchors.db")
            self.addCleanup(places.close)
            m = places.spatial
            pic = adapters.sample()
            for k in (1, 2):
                m.index("A", "r", k, k, pic)
            for matches in ((24, 0), (108, 65), (90, 42)):
                with (
                    self.subTest(matches=matches),
                    patch("spatial.score", side_effect=matches),
                ):
                    self.assertIsNone(m.locate("A", pic, [1, 2]))
