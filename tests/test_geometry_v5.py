"""Regression tests for exact 1/7 source ambiguities."""

import unittest

import numpy as np
from mnist_synthetic.config import GeneratorConfig
from mnist_synthetic.geometry_v3 import components
from mnist_synthetic.geometry_v4 import GeometryV4
from mnist_synthetic.geometry_v5 import GeometryV5


def tight_mask(image: np.ndarray) -> np.ndarray:
    rows, cols = np.nonzero(image)
    return image[rows.min() : rows.max() + 1, cols.min() : cols.max() + 1] != 0


class FlagTest(unittest.TestCase):
    def test_known_identical_upright_masks_are_separated(self) -> None:
        one_cfg = GeneratorConfig(28, 28, draw_thickness=1)
        seven_cfg = GeneratorConfig(32, 32, draw_thickness=1, digit_7_h_line_proba=0)
        historical_one = GeometryV4(85194947, one_cfg)
        corrected_one = GeometryV5(85194947, one_cfg)
        seven = GeometryV4(85795369, seven_cfg)
        for _ in range(106):
            legacy = historical_one.generate_1()
            candidate = corrected_one.generate_1()
        for _ in range(115):
            reference = seven.generate_7()
        np.testing.assert_array_equal(tight_mask(legacy), tight_mask(reference))
        self.assertEqual(components(candidate), 1)
        self.assertFalse(
            any(
                np.array_equal(
                    tight_mask(candidate), np.rot90(tight_mask(reference), k)
                )
                for k in range(4)
            )
        )
        self.assertEqual(
            historical_one.seed_rng.bit_generator.state,
            corrected_one.seed_rng.bit_generator.state,
        )

    def test_other_digit_draws_follow_the_same_stream(self) -> None:
        cfg = GeneratorConfig(36, 36, draw_thickness=2, digit_7_h_line_proba=0.5)
        v4 = GeometryV4(654321, cfg)
        v5 = GeometryV5(654321, cfg)
        for _ in range(20):
            v4.generate_1()
            v5.generate_1()
            np.testing.assert_array_equal(v4.generate_7(), v5.generate_7())
