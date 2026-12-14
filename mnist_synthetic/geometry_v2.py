"""Opt-in repair of closed fours on the square research canvas."""

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from .generator import NumbersGenerator
from .location import (
    RangeOnPrevRelatedLocation,
    RangeRelatedLocation,
    RangeRelatedValueLocation,
)

Point = tuple[int, int]
Stroke = tuple[Point, Point]
Raster = NDArray[np.uint8]


@dataclass(frozen=True)
class FourRepair:
    """Retain the original proposal and the decision for a paired audit."""

    original: tuple[Stroke, ...]
    corrected: tuple[Stroke, ...]
    reasons: tuple[str, ...]


def draw_four(strokes: tuple[Stroke, ...], n: int, thickness: int) -> Raster:
    """Draw the three original OpenCV LINE_8 primitives without resampling."""
    img = np.zeros((n, n), dtype=np.uint8)
    for a, b in strokes:
        cv2.line(img, a, b, 255, thickness)
    return img


def hole_areas(img: Raster) -> list[int]:
    """Measure enclosed four-connected background components."""
    _, labels, stats, _ = cv2.connectedComponentsWithStats(
        (img == 0).astype(np.uint8), connectivity=4
    )
    edge = set(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1])))
    return [
        int(row[cv2.CC_STAT_AREA]) for i, row in enumerate(stats) if i and i not in edge
    ]


def repair_closed_four(
    strokes: tuple[Stroke, ...], n: int, thickness: int
) -> FourRepair:
    """Keep valid proposals and repair fused triangles, short bars and unsafe extent."""
    (top, bottom), (left, _), (_, right) = strokes
    radius = (thickness + 1) // 2 if thickness > 1 else 0
    min_overhang = max(2 * radius + 1, round(0.07 * n))
    # Evaluate the same native stroke topology before the source is rotated.
    raster = draw_four(strokes, n, thickness)
    holes = hole_areas(raster)
    reasons = []
    if max(holes, default=0) < max(3, thickness):
        reasons.append("triangle_void")
    fraction = (right[1] - top[1]) / max(1, bottom[1] - top[1])
    at_bar = top[0] + fraction * (bottom[0] - top[0])
    if right[0] - at_bar < min_overhang:
        reasons.append("bar_overhang")
    if any(
        v < radius or v >= n - radius
        for stroke in strokes
        for point in stroke
        for v in point
    ):
        reasons.append("unsafe_extent")
    if not reasons:
        return FourRepair(strokes, strokes, ())

    # Keep the sampled top position, lean and scale where feasible. Reconnect
    # three lines at shared vertices and fit a stroke-safe geometry on the canvas.
    rise = min(
        n - 2 * radius - 9, max(round(n * 0.31), 5 * radius + 5, left[1] - top[1])
    )
    tail = min(
        n - 2 * radius - 3 - rise, max(round(n * 0.21), 3 * radius, bottom[1] - left[1])
    )
    y0 = int(np.clip(top[1], radius + 1, n - radius - 2 - rise - tail))
    width = max(round(n * 0.24), 5 * radius + 5, top[0] - left[0])
    lean = int(np.clip(bottom[0] - top[0], -2, 2))
    width = min(width, n - 2 * radius - min_overhang - abs(lean) - 5)
    x0 = int(
        np.clip(top[0], radius + width + 2, n - radius - min_overhang - abs(lean) - 3)
    )
    by = y0 + rise
    stem = ((x0, y0), (x0 + lean, by + tail))
    bx = round(x0 + lean * rise / (rise + tail))
    corner = (x0 - width, by)
    fixed = (stem, (corner, stem[0]), (corner, (bx + min_overhang + 1, by)))
    return FourRepair(strokes, fixed, tuple(reasons))


class GeometryV2(NumbersGenerator):
    """Keep v1 draw streams and replace only verified closed-four geometry."""

    last_four: FourRepair | None = None

    def generate_4_top_closed(self) -> Raster:
        """Sample exactly the v1 proposal, then enforce the geometry constraints."""
        n, h, t = self.config.width, self.config.height, self.config.draw_thickness
        if self.config.channels != 1 or n != h or n < 28 or not 1 <= t <= 3:
            raise ValueError(
                "GeometryV2 closed four requires square grayscale sides >=28 and thickness 1–3"
            )
        rng = self.seed_rng
        x0 = RangeRelatedLocation(0.6, 0.9, n).generate(rng)
        y0 = RangeRelatedLocation(0.1, 0.3, n).generate(rng)
        x1 = RangeOnPrevRelatedLocation(0.1, 0.1, n).generate(rng, x0)
        y1 = RangeOnPrevRelatedLocation(-0.5, 0.8, h).generate(rng, y0)
        lx = RangeRelatedLocation(0.2, 0.9, x0).generate(rng)
        ly = RangeRelatedValueLocation(0.3, 0.8, y1 - y0, y0).generate(rng)
        # The fixed-coordinate calls consume no RNG, as in Drawing.draw_line.
        x2 = RangeRelatedValueLocation(0.05, 0.2, n, x0).generate(rng)
        y2 = RangeOnPrevRelatedLocation(0.1, 0.1, h).generate(rng, ly)
        proposal = (((x0, y0), (x1, y1)), ((lx, ly), (x0, y0)), ((lx, ly), (x2, y2)))
        self.last_four = repair_closed_four(proposal, n, t)
        if self.config.draw_color == (255, 255, 255):
            return draw_four(self.last_four.corrected, n, t)
        image = self._init_image()
        for a, b in self.last_four.corrected:
            cv2.line(image, a, b, self.config.draw_color, t)
        return image
