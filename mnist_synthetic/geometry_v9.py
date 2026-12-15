"""Separate the stroke directions of unbarred sevens from flagged ones."""

import math

from .geometry_v2 import Raster
from .geometry_v8 import GeometryV8


def opening(
    head: tuple[int, int], joint: tuple[int, int], foot: tuple[int, int]
) -> float:
    """Return the smaller centerline opening at the joint in degrees."""
    hx, hy = head[0] - joint[0], head[1] - joint[1]
    fx, fy = foot[0] - joint[0], foot[1] - joint[1]
    return math.degrees(math.atan2(abs(hx * fy - hy * fx), hx * fx + hy * fy))


class GeometryV9(GeometryV8):
    """Bound the acute opening on the unbarred seven while preserving style choice."""

    seven_min_opening = 60

    def generate_7(self) -> Raster:
        img = self._init_image()
        lx = self._sample(0.14, 0.33)
        rx = max(lx + math.ceil(0.17 * self.config.width), self._sample(0.40, 0.81))
        y0, y1 = self._sample(0.17, 0.27), self._sample(0.14, 0.29)
        bx, by = min(rx - 1, self._sample(0.22, 0.68)), self._sample(0.68, 0.85)
        p = self.config.digit_7_h_line_proba
        barred = p >= 1 or (p > 0 and self.seed_rng.random() < p)
        joint = (rx, y1)
        if not barred and opening((lx, y0), joint, (bx, by)) < self.seven_min_opening:
            if opening((lx, y0), joint, (rx, by)) < self.seven_min_opening:
                while opening((lx, y0), joint, (rx, by)) < self.seven_min_opening:
                    y0 += 1 if y0 < y1 else -1
            while opening((lx, y0), joint, (bx, by)) < self.seven_min_opening:
                bx += 1
        self._line(img, (lx, y0), joint)
        self._line(img, joint, (bx, by))
        if barred:
            y = (y1 + by) // 2
            x = round(rx + (bx - rx) * (y - y1) / (by - y1))
            length = max(2, self._sample(0.07, 0.16))
            self._line(
                img,
                (max(3, x - length), y),
                (min(self.config.width - 4, x + length), y),
            )
        return img
