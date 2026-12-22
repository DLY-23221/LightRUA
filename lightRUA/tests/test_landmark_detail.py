"""Distant, relative goals and independent visual checks from run 10230df8."""

import base64
import io
import unittest
from unittest.mock import patch

from PIL import Image

from planner import bind_approach, decide

GOAL = dict(kind="go", goal="前往白色大门左侧的红色灭火器跟前")


def photo(color):
    image = Image.new("RGB", (1920, 1080), color)
    image.paste((255, 0, 0), (1070, 475, 1092, 529))
    data = io.BytesIO()
    image.save(data, "JPEG", quality=98)
    return data.getvalue()


def payload(name, ctx, photos):
    with patch("adapters.request_model", side_effect=TimeoutError) as api:
        with unittest.TestCase().assertRaises(TimeoutError):
            decide(name, ctx, photos)
        api.assert_called_once()
    items = api.call_args.args[0]["input"][0]["content"]
    pics = [
        Image.open(io.BytesIO(base64.b64decode(x["image_url"].split(",")[1])))
        for x in items
        if x["type"] == "input_image"
    ]
    return pics, "\n".join(x["text"] for x in items if x["type"] == "input_text")


class DetailTests(unittest.TestCase):
    def test_recalled_target_gets_fresh_native_detail_after_unchanged_references(self):
        current = photo("white")
        old = photo("black")
        ctx = dict(
            current=GOAL,
            visual_leg=True,
            lock_landmark=True,
            references=[dict(sighting=1)],
            prior_sighting=dict(step=1, image_x=235, bearing_deg=-7),
        )
        pics, text = payload("observe", ctx, [current, old])
        self.assertEqual(len(pics), 3)
        self.assertEqual([p.width for p in pics[:2]], [896, 448])
        self.assertLess(pics[1].getpixel((0, 0))[0], 10)
        crop = pics[-1]
        self.assertGreater(crop.getpixel((0, 0))[0], 240)
        self.assertGreaterEqual(crop.width, 600)
        self.assertLess(
            crop.getpixel((crop.width // 2 - 12, crop.height // 2 - 30))[1], 60
        )
        self.assertIn("全图", text)
        self.assertIn("局部", text)
        ctx["prior_sighting"].pop("bearing_deg")
        self.assertEqual(len(payload("observe", ctx, [current, old])[0]), 2)

    def test_independent_view_uses_own_frame_and_no_old_target_or_vote(self):
        ctx = dict(current=GOAL, aim_x=620, detail_x=568)
        for x in [0, 568, 1000]:
            pics, text = payload("inspect_view", dict(ctx, detail_x=x), [photo("blue")])
            self.assertEqual(len(pics), 2)
            self.assertGreater(pics[-1].getpixel((0, 0))[2], 235)
            self.assertNotIn("detail_x", text)
            self.assertNotIn("target_visible", text)
        self.assertEqual(
            len(payload("inspect_arrival", dict(goal="门"), [photo("blue")])[0]), 1
        )

    def test_translation_and_command_are_separate(self):
        obs = dict(
            action="navigate",
            target_visible=True,
            clear_leg=True,
            object_en="red fire extinguisher",
            reference_en="white door",
            instruction="Walk forward along the open corridor toward the white door and stop.",
        )
        self.assertIn(
            "red fire extinguisher to the left of the white door",
            bind_approach(obs, "left")["instruction"],
        )
        for phrase in (
            "Walk forward but do not proceed",
            "Turn right",
            "Stop.",
            "Walk forward and avoid the ramp",
        ):
            blocked = bind_approach(dict(obs, instruction=phrase), "left")
            self.assertEqual(blocked["action"], "ambiguous")
            self.assertNotIn("未分清", blocked["evidence"])
