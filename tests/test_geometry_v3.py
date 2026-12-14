"""Open-four regressions for paired proposals and preserved topology."""

import unittest

import numpy as np
from mnist_synthetic.config import GeneratorConfig
from mnist_synthetic.generator import NumbersGenerator
from mnist_synthetic.geometry_v2 import draw_four, hole_areas
from mnist_synthetic.geometry_v3 import GeometryV3, components, repair_open_four


class OpenFourTest(unittest.TestCase):
    """Check the known disconnection and new deterministic streams."""

    def test_disconnected_shape(self) -> None:
        """Reconnect the legacy lines without altering either of the first two strokes."""
        original = (((5, 3), (1, 13)), ((9, 4), (8, 21)), ((5, 13), (9, 13)))
        self.assertEqual(components(draw_four(original, 28, 2)), 2)
        plan = repair_open_four(original, 28, 2)
        self.assertEqual(plan.status, "joined")
        self.assertEqual(plan.corrected[:2], original[:2])
        repaired = draw_four(plan.corrected, 28, 2)
        self.assertEqual(components(repaired), 1)
        self.assertEqual(hole_areas(repaired), [])

    def test_seed_replay_and_only_disconnected_shapes_change(self) -> None:
        """Reproduce v1 proposals and preserve connected variants across sizes."""
        joined = 0
        for side in (28, 30, 36, 42, 48):
            for t in (1, 2, 3):
                cfg = GeneratorConfig(side, side, draw_thickness=t, digit_4_version=0)
                old, new, twin = (
                    cls(199310 + side + t, cfg)
                    for cls in (NumbersGenerator, GeometryV3, GeometryV3)
                )
                for _ in range(200):
                    a, b = old.generate_4(), new.generate_4()
                    plan = new.last_open_four
                    assert plan is not None
                    np.testing.assert_array_equal(a, draw_four(plan.original, side, t))
                    np.testing.assert_array_equal(b, twin.generate_4())
                    if plan.status == "joined":
                        joined += 1
                        self.assertGreater(components(a), 1)
                        self.assertEqual(components(b), 1)
                        self.assertLessEqual(len(hole_areas(b)), len(hole_areas(a)))
                    else:
                        np.testing.assert_array_equal(a, b)
        self.assertGreater(joined, 0)
