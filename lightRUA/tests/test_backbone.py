import tempfile
import unittest
from pathlib import Path


class BackboneTest(unittest.TestCase):
    def test_prefer_single_native_checkpoint_and_honor_explicit_path(self):
        from replay_route import choose_weights

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            native = root / "dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth"
            native.touch()
            (root / "final_model.pth").touch()
            self.assertEqual(choose_weights(root, None), native)
            other = root / "dinov3_vitb16_pretrain.pth"
            other.touch()
            with self.assertRaises(ValueError):
                choose_weights(root, None)
            self.assertEqual(choose_weights(root, other), other)

    def test_check_local_hf_snapshot(self):
        from replay_route import backbone_path

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            model = path / "model.safetensors"
            model.touch()
            with self.assertRaisesRegex(ValueError, "config.json"):
                backbone_path(path)
            (path / "config.json").write_text("{}")
            self.assertEqual(backbone_path(model), path)
            self.assertEqual(backbone_path(path), path)
            native = path / "vitb.pth"
            native.touch()
            self.assertEqual(backbone_path(native), native)
            with self.assertRaises(ValueError):
                backbone_path(None)

    def test_patch_tokens_exclude_cls_and_registers(self):
        from replay_route import patch_tokens

        class Hidden:
            shape = (2, 201, 768)

            def __getitem__(self, idx):
                return idx

        self.assertEqual(patch_tokens(Hidden(), 4), (slice(None), slice(5, None)))
        with self.assertRaises(ValueError):
            patch_tokens(Hidden(), 0)
