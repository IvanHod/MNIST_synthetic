"""Regression checks for the gray fringe on thin closed fours."""

import unittest

import numpy as np
from mnist_synthetic.config import GeneratorConfig
from mnist_synthetic.geometry_v2 import hole_areas
from mnist_synthetic.geometry_v3 import components
from mnist_synthetic.geometry_v7 import GeometryV7
from mnist_synthetic.geometry_v8 import GeometryV8


class ClosedFourFringeTest(unittest.TestCase):
    def test_known_thin_cases_keep_their_source_and_their_loop(self):
        cfg = GeneratorConfig(86, 86, draw_thickness=1, digit_4_version=1)
        v7, v8 = GeometryV7(2063153922, cfg), GeometryV8(2063153922, cfg)
        for draw in range(16):
            before, after = v7.generate_4(), v8.generate_4()
            if draw == 1:
                self.assertEqual(v8.closed_four_adjustment, "native_fallback")
                np.testing.assert_array_equal(before, after)
        self.assertEqual(v8.closed_four_adjustment, "wide")
        self.assertTrue((after >= before).all())
        self.assertTrue((after > before).any())
        self.assertEqual(components(after), 1)
        self.assertEqual(len(hole_areas(after)), 1)
        self.assertFalse(after[[0, -1]].any() or after[:, [0, -1]].any())
        self.assertEqual(
            v7.seed_rng.bit_generator.state, v8.seed_rng.bit_generator.state
        )

    def test_open_and_thick_controls_are_pixel_identical(self):
        for t, style in ((1, 0), (2, 1), (3, 1)):
            cfg = GeneratorConfig(86, 86, draw_thickness=t, digit_4_version=style)
            v7, v8 = GeometryV7(6214, cfg), GeometryV8(6214, cfg)
            for _ in range(30):
                np.testing.assert_array_equal(v7.generate_4(), v8.generate_4())
