"""Regression controls for the human-reviewed unbarred seven."""

import unittest
from unittest.mock import patch

import numpy as np
from mnist_synthetic.config import GeneratorConfig
from mnist_synthetic.geometry_v3 import components
from mnist_synthetic.geometry_v8 import GeometryV8
from mnist_synthetic.geometry_v9 import GeometryV9, opening


class SevenOpeningTest(unittest.TestCase):
    def test_human_reviewed_fixture_keeps_joint_and_opens_the_angle(self):
        cfg = GeneratorConfig(68, 68, draw_thickness=2, digit_7_h_line_proba=0)
        old = GeometryV8(2122442466, cfg)
        candidate = GeometryV9(2122442466, cfg)
        before = old.generate_7()
        with patch.object(candidate, "_line", wraps=candidate._line) as draw:
            after = candidate.generate_7()
        first, second = [call.args[1:] for call in draw.call_args_list]
        head, joint = first
        self.assertEqual(first, ((12, 16), (54, 12)))
        self.assertEqual(joint, second[0])
        self.assertGreaterEqual(opening(head, joint, second[1]), 60)
        self.assertLess(opening(head, joint, (18, 47)), 60)
        self.assertEqual(components(after), 1)
        self.assertFalse(np.array_equal(before, after))
        self.assertEqual(
            old.seed_rng.bit_generator.state, candidate.seed_rng.bit_generator.state
        )

    def test_barred_style_repeats_the_original_pixels(self):
        cfg = GeneratorConfig(36, 36, draw_thickness=3, digit_7_h_line_proba=1)
        old, candidate = GeometryV8(902861, cfg), GeometryV9(902861, cfg)
        for _ in range(100):
            np.testing.assert_array_equal(old.generate_7(), candidate.generate_7())
