"""Verify the joined-stem intervention without relying on classifier output."""

import unittest

import numpy as np
from mnist_synthetic.config import GeneratorConfig
from mnist_synthetic.geometry_v2 import hole_areas
from mnist_synthetic.geometry_v3 import components
from mnist_synthetic.geometry_v6 import GeometryV6
from mnist_synthetic.geometry_v7 import GeometryV7


class JoinedFourTest(unittest.TestCase):
    def test_fixture_retains_the_left_stroke_and_shares_an_explicit_vertex(self):
        cfg = GeneratorConfig(28, 28, draw_thickness=3, digit_4_version=0)
        v6, v7 = GeometryV6(1519207900, cfg), GeometryV7(1519207900, cfg)
        for _ in range(9):
            old, new = v6.generate_4(), v7.generate_4()
        self.assertEqual(v7.open_four_adjustment, "changed")
        left, upper_stem, lower_stem, crossbar, *_ = v7.accepted_four_lines
        self.assertEqual(upper_stem[1], lower_stem[0])
        self.assertEqual(crossbar, (left[1], upper_stem[1]))
        self.assertEqual(left, v6.accepted_four_lines[0])
        self.assertFalse(np.array_equal(old, new))
        self.assertEqual(components(new), 1)
        self.assertFalse(hole_areas(new))
        self.assertEqual(
            v6.seed_rng.bit_generator.state, v7.seed_rng.bit_generator.state
        )

    def test_thin_and_closed_four_keep_the_previous_stream(self):
        for thickness, style in ((1, 0), (2, 0), (3, 1)):
            with self.subTest(thickness=thickness, style=style):
                cfg = GeneratorConfig(
                    36, 36, draw_thickness=thickness, digit_4_version=style
                )
                v6, v7 = GeometryV6(6743, cfg), GeometryV7(6743, cfg)
                for _ in range(40):
                    np.testing.assert_array_equal(v6.generate_4(), v7.generate_4())
