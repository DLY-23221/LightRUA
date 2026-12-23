"""Regression for approaching a small target near the edge of usable RGB."""

import unittest
import cv2
import numpy as np
import instance


def frame(x, h, weak=False, twin=False):
    im = np.full((216, 384, 3), 145, np.uint8)
    for u in [x, x + 9] if twin else [x]:
        im[100 : 100 + h, u - 2 : u + 3] = (160, 117, 115) if weak else (210, 50, 12)
    return cv2.imencode(".jpg", im)[1].tobytes()


class Edge(unittest.TestCase):
    def test_tiny_desaturated_first_frames_keep_lock(self):
        g = instance.Growth.start(frame(179, 8), 466, 500)
        self.assertFalse(g.update(0.3, frame(179, 8, True)))
        self.assertFalse(g.lost)
        self.assertFalse(g.update(0.6, frame(182, 9)))
        self.assertEqual(g.count, 2)

    def test_increasing_size_and_outward_motion_brake_before_clipping(self):
        for mirror in (False, True):

            def pos(x):
                return 282 - x if mirror else x

            g = instance.Growth.start(frame(pos(230), 9), round(pos(230) / 0.384), 505)
            for i, (x, h) in enumerate(
                [
                    (230, 9),
                    (234, 11),
                    (239, 14),
                    (244, 17),
                    (250, 20),
                    (257, 24),
                    (264, 27),
                ]
            ):
                if g.update(i * 0.4, frame(pos(x), h)):
                    break
            else:
                self.fail("no observation before losing the target behind the mask")
            self.assertTrue(g.edge)
            self.assertGreaterEqual(h, 22)

    def test_ambiguous_weak_observations_are_not_reseeded(self):
        g = instance.Growth.start(frame(180, 8), 469, 500)
        g.update(0.3, frame(176, 8, True, True))
        self.assertTrue(g.lost)
        self.assertFalse(g.update(0.6, frame(180, 9)))

    def test_no_edge_brake_for_distant_or_inward_track(self):
        for positions, heights in [
            ([245, 250, 255, 260, 265], [9] * 5),
            ([267, 265, 262, 260, 257], [9, 13, 18, 22, 26]),
        ]:
            g = instance.Growth.start(
                frame(positions[0], 9), round(positions[0] / 0.384), 505
            )
            for i, (x, h) in enumerate(zip(positions, heights)):
                self.assertFalse(g.update(0.4 * i, frame(x, h)))
            self.assertFalse(g.lost)


class Replay(unittest.TestCase):
    def test_weak_halo_must_not_hide_the_unambiguous_saturated_core(self):
        g = instance.Growth.start(frame(180, 10), 469, 510)
        im = np.full((216, 384, 3), 145, np.uint8)
        im[85:100, 178:183] = (160, 117, 115)
        im[100:111, 178:183] = (210, 50, 12)
        g.update(0.3, cv2.imencode(".jpg", im)[1].tobytes())
        self.assertFalse(g.lost)
        self.assertTrue(g.strong)
        self.assertLess(g.last[2], 17)

    def test_group_requests_separately_from_brakes(self):
        from replay_spatial import analyze

        events = [
            dict(kind="brake", step=0),
            dict(kind="cloud", step=0, ms=230),
            dict(kind="cloud", step=0, ms=170),
            dict(kind="cloud", step=2, ms=110),
            dict(kind="growth_lost", step=2),
            dict(kind="endpoint_check", step=0, local=True),
        ]
        result = analyze(events)
        self.assertEqual(
            result["reviews_by_step"],
            [
                dict(
                    step=1,
                    cloud_calls=2,
                    cloud_ms=400,
                    brakes=1,
                    track_losses=0,
                    local_endpoints=1,
                ),
                dict(
                    step=3,
                    cloud_calls=1,
                    cloud_ms=110,
                    brakes=0,
                    track_losses=1,
                    local_endpoints=0,
                ),
            ],
        )
