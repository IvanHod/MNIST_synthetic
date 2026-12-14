"""Regression checks for model-independent generator verification."""

import unittest

import numpy as np
from mnist_synthetic.config import GeneratorConfig
from mnist_synthetic.geometry_v2 import hole_areas
from mnist_synthetic.geometry_v3 import components
from mnist_synthetic.geometry_v4 import GeometryV4

DIGITS = (0, 1, 2, 3, 4, 5, 7, 8)


class GeometryVerificationTest(unittest.TestCase):
    """Check labels, protected support and style invariants at several scales."""

    def test_expanded_legacy_one_handles_the_large_canvas(self) -> None:
        """The padded legacy one missed this proposal when its guard was fixed."""
        gen = GeometryV4(5628024, GeneratorConfig(86, 86, draw_thickness=2))
        for _ in range(46):
            image = gen.generate_1()
        self.assertEqual(image.shape, (86, 86))
        self.assertEqual(components(image), 1)
        self.assertFalse(image[[0, -1]].any())

    def test_seeded_labels_are_independent_of_global_numpy(self) -> None:
        """Intermediate style probabilities must be local to each generator."""
        cfg = GeneratorConfig(
            32, 32, draw_thickness=2, digit_4_version=0.5, digit_7_h_line_proba=0.5
        )
        a, b = GeometryV4(610229, cfg), GeometryV4(610229, cfg)
        for _ in range(200):
            np.random.seed(1493)
            x, y = a.generate([str(d) for d in DIGITS])
            np.random.seed(61)
            u, v = b.generate([str(d) for d in DIGITS])
            self.assertEqual(y, v)
            np.testing.assert_array_equal(x, u)

    def test_native_connectivity_and_declared_loop_styles(self) -> None:
        """Verify connected glyphs and required loop styles across seeded proposals."""
        for n in (28, 34, 48, 86):
            for t in (1, 2, 3):
                for style in (0, 1):
                    cfg = GeneratorConfig(
                        n,
                        n,
                        draw_thickness=t,
                        digit_4_version=style,
                        digit_7_h_line_proba=style,
                    )
                    gen = GeometryV4(162301 + n * 13 + t, cfg)
                    for d in DIGITS:
                        fn = getattr(gen, f"generate_{d}")
                        for _ in range(35):
                            im = fn()
                            self.assertEqual(im.shape, (n, n))
                            self.assertEqual(im.dtype, np.uint8)
                            self.assertEqual(components(im), 1, (n, t, style, d))
                            if d in (0, 4, 8):
                                expected = {0: 1, 4: style, 8: 2}[d]
                                self.assertEqual(
                                    len(hole_areas(im)), expected, (n, t, style, d)
                                )
