"""Regression tests for the opt-in closed-four repair."""

import hashlib
import unittest

import numpy as np
from mnist_synthetic.config import GeneratorConfig
from mnist_synthetic.generator import NumbersGenerator
from mnist_synthetic.geometry_v2 import GeometryV2, draw_four, hole_areas


class GeometryV2Test(unittest.TestCase):
    """Check the originating proposal, paired draws, and repaired topology."""

    def test_historical_closed_four(self) -> None:
        """The weak crossbar and fused triangle predate any rotation."""
        cfg = GeneratorConfig(width=36, height=36, draw_thickness=2, digit_4_version=1)
        v1 = NumbersGenerator(seed=745748, config=cfg)
        v2 = GeometryV2(seed=745748, config=cfg)
        for _ in range(141):
            original = v1.generate_4()
            fixed = v2.generate_4()
        plan = v2.last_four
        assert plan is not None
        self.assertEqual(
            plan.original,
            (((26, 4), (26, 31)), ((22, 13), (26, 4)), ((22, 13), (27, 14))),
        )
        np.testing.assert_array_equal(original, draw_four(plan.original, 36, 2))
        self.assertEqual(hole_areas(original), [])
        self.assertGreaterEqual(max(hole_areas(fixed)), 3)
        self.assertNotEqual(
            hashlib.sha256(original).digest(), hashlib.sha256(fixed).digest()
        )

    def test_native_proposals_preserve_rng_and_repair_topology(self) -> None:
        """Compare against v1 and test visual invariants across independent streams."""
        for side in (28, 32, 36, 40, 44, 48):
            for t in (1, 2, 3):
                cfg = GeneratorConfig(
                    width=side, height=side, draw_thickness=t, digit_4_version=1
                )
                v1 = NumbersGenerator(seed=810437 + side + t, config=cfg)
                v2 = GeometryV2(seed=810437 + side + t, config=cfg)
                twin = GeometryV2(seed=810437 + side + t, config=cfg)
                for _ in range(250):
                    original = v1.generate_4()
                    img = v2.generate_4()
                    plan = v2.last_four
                    assert plan is not None
                    np.testing.assert_array_equal(
                        original, draw_four(plan.original, side, t)
                    )
                    np.testing.assert_array_equal(img, twin.generate_4())
                    if plan.reasons:
                        self.assertGreaterEqual(
                            max(hole_areas(img), default=0), max(3, t)
                        )
                        self.assertFalse(
                            img[0].any()
                            or img[-1].any()
                            or img[:, 0].any()
                            or img[:, -1].any()
                        )
                    else:
                        np.testing.assert_array_equal(img, original)
