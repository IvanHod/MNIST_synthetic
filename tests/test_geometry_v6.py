"""Regression controls for the local opening on class four."""

import unittest

import numpy as np
from mnist_synthetic.config import GeneratorConfig
from mnist_synthetic.geometry_v2 import hole_areas
from mnist_synthetic.geometry_v3 import components
from mnist_synthetic.geometry_v5 import GeometryV5
from mnist_synthetic.geometry_v6 import GeometryV6, stem_clearance


class OpenFourClearanceTest(unittest.TestCase):
    def test_narrow_fixture_keeps_knee_stem_and_crossbar(self) -> None:
        config = GeneratorConfig(28, 28, draw_thickness=1, digit_4_version=0)
        old, new = GeometryV5(940570748, config), GeometryV6(940570748, config)
        for _ in range(110):
            before, after = old.generate_4(), new.generate_4()
        self.assertEqual(new.open_four_adjustment, "changed")
        original, modified = new.original_four_lines, new.accepted_four_lines
        self.assertEqual(original[0][1], modified[0][1])
        self.assertEqual(original[1:], modified[1:])
        self.assertLess(stem_clearance(original[0][0], original[1]), 0.18 * 28)
        self.assertGreaterEqual(stem_clearance(modified[0][0], modified[1]), 0.18 * 28)
        self.assertFalse(np.array_equal(before, after))
        self.assertEqual(components(after), 1)
        self.assertFalse(hole_areas(after))
        self.assertEqual(old.seed_rng.bit_generator.state, new.seed_rng.bit_generator.state)

    def test_closed_and_mixed_style_selection_are_unchanged(self) -> None:
        config = GeneratorConfig(40, 40, draw_thickness=2, digit_4_version=0.5)
        old, new = GeometryV5(414893, config), GeometryV6(414893, config)
        closed = 0
        for _ in range(48):
            before, after = old.generate_4(), new.generate_4()
            self.assertEqual(len(hole_areas(before)), len(hole_areas(after)))
            if hole_areas(before):
                np.testing.assert_array_equal(before, after)
                closed += 1
        self.assertGreater(closed, 0)
        self.assertEqual(old.seed_rng.bit_generator.state, new.seed_rng.bit_generator.state)
