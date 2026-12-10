"""Run with: python -m unittest discover -s tests   (from backend/)"""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hands import Hand, actual_side, crop_hand, normalize_landmarks, select_hand  # noqa: E402
from landmark_model import LandmarkClassifier, report, train_mlp  # noqa: E402


def make_hand(cx, cy, side="Right", score=0.9, size=0.1, seed=0):
    rng = np.random.default_rng(seed)
    pts = np.zeros((21, 3), dtype=np.float32)
    pts[:, 0] = cx + rng.uniform(-size, size, 21)
    pts[:, 1] = cy + rng.uniform(-size, size, 21)
    return Hand(pts=pts, side=side, score=score)


class SideTests(unittest.TestCase):
    def test_unmirrored_frame_swaps_label(self):
        self.assertEqual(actual_side("Right", frame_is_mirrored=False), "Left")
        self.assertEqual(actual_side("Left", frame_is_mirrored=False), "Right")
        self.assertEqual(actual_side("Right", frame_is_mirrored=True), "Right")


class SelectHandTests(unittest.TestCase):
    def test_no_hands(self):
        self.assertIsNone(select_hand([]))

    def test_single_hand_always_used_even_if_preference_differs(self):
        self.assertEqual(select_hand([make_hand(0.5, 0.5, "Left")], "right"), 0)

    def test_preference_picks_matching_side(self):
        hands = [make_hand(0.3, 0.3, "Left"), make_hand(0.7, 0.6, "Right")]
        self.assertEqual(select_hand(hands, "right"), 1)
        self.assertEqual(select_hand(hands, "left"), 0)

    def test_auto_prefers_raised_hand(self):
        hands = [make_hand(0.3, 0.8, "Left"), make_hand(0.7, 0.3, "Right")]
        self.assertEqual(select_hand(hands, "auto"), 1)

    def test_auto_sticks_to_previous_side(self):
        hands = [make_hand(0.3, 0.8, "Left"), make_hand(0.7, 0.3, "Right")]
        self.assertEqual(select_hand(hands, "auto", sticky="Left"), 0)


class NormalizeTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.pts = rng.uniform(0.2, 0.6, (21, 3)).astype(np.float32)

    def test_translation_and_scale_invariant(self):
        a = normalize_landmarks(self.pts, 640, 480)
        moved = self.pts.copy()
        moved[:, :2] = moved[:, :2] * 0.5 + 0.25  # half size, moved
        moved[:, 2] *= 0.5  # z shrinks with distance, like x/y
        b = normalize_landmarks(moved, 640, 480)
        np.testing.assert_allclose(a[:2], 0, atol=1e-6)  # wrist at origin
        np.testing.assert_allclose(a, b, atol=1e-5)

    def test_mirror_flips_x_only(self):
        a = normalize_landmarks(self.pts, 640, 480).reshape(21, 3)
        b = normalize_landmarks(self.pts, 640, 480, mirror=True).reshape(21, 3)
        np.testing.assert_allclose(a[:, 0], -b[:, 0], atol=1e-6)
        np.testing.assert_allclose(a[:, 1:], b[:, 1:], atol=1e-6)

    def test_mirrored_left_hand_matches_right_hand(self):
        right = self.pts.copy()
        left = self.pts.copy()
        left[:, 0] = 1.0 - left[:, 0]  # the same pose seen on the other hand
        np.testing.assert_allclose(
            normalize_landmarks(right, 100, 100),
            normalize_landmarks(left, 100, 100, mirror=True), atol=1e-5)


class CropTests(unittest.TestCase):
    def test_other_hand_blanked_signing_hand_kept(self):
        img = np.full((200, 400, 3), 50, dtype=np.uint8)
        mine = make_hand(0.4, 0.5, size=0.08)
        other = make_hand(0.55, 0.5, "Left", size=0.05, seed=3)
        crop = crop_hand(img, mine, [other], pad=3.0)
        self.assertTrue((crop == 128).any(), "other hand region should be blanked")
        crop_alone = crop_hand(img, mine, [], pad=3.0)
        self.assertFalse((crop_alone == 128).any())

    def test_left_hand_crop_is_mirrored(self):
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        img[:, :50] = 255
        left = make_hand(0.5, 0.5, "Left", size=0.2)
        right = make_hand(0.5, 0.5, "Right", size=0.2)
        np.testing.assert_array_equal(crop_hand(img, left), crop_hand(img, right)[:, ::-1])

    def test_degenerate_box_falls_back_to_full_frame(self):
        img = np.zeros((60, 80, 3), dtype=np.uint8)
        tiny = Hand(pts=np.full((21, 3), 0.5, dtype=np.float32), side="Right", score=1.0)
        self.assertEqual(crop_hand(img, tiny).shape, img.shape)


class ClassifierTests(unittest.TestCase):
    def synthetic(self, n_classes=6, per=150, seed=0):
        rng = np.random.default_rng(seed)
        protos = rng.normal(0, 1, (n_classes, 63)).astype(np.float32)
        x = np.concatenate([p + rng.normal(0, 0.15, (per, 63)) for p in protos]).astype(np.float32)
        y = np.repeat(np.arange(n_classes), per)
        return x, y

    def test_learns_separable_classes_and_generalises(self):
        classes = list("ABCDEF")
        x, y = self.synthetic()
        xv, yv = self.synthetic(seed=0)  # same prototypes
        rng = np.random.default_rng(9)
        xv = xv + rng.normal(0, 0.1, xv.shape).astype(np.float32)
        model = train_mlp(x, y, classes, epochs=25, seed=0)
        acc = report(model, xv, [classes[i] for i in yv])["accuracy"]
        self.assertGreater(acc, 0.95)

    def test_save_load_roundtrip(self):
        classes = list("ABCDEF")
        x, y = self.synthetic(per=40)
        model = train_mlp(x, y, classes, epochs=3)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "m.npz"
            model.save(path)
            loaded = LandmarkClassifier.load(path)
        np.testing.assert_allclose(model.predict_proba(x[:5]), loaded.predict_proba(x[:5]), atol=1e-6)
        self.assertEqual(loaded.classes, classes)

    def test_missing_model_returns_none(self):
        self.assertIsNone(LandmarkClassifier.load(Path("does-not-exist.npz")))

    def test_probabilities_sum_to_one(self):
        x, y = self.synthetic(per=20)
        p = train_mlp(x, y, list("ABCDEF"), epochs=2).predict_proba(x)
        np.testing.assert_allclose(p.sum(axis=1), 1.0, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
