"""Opt-in connectivity repair for the open-four stroke proposal."""

from dataclasses import dataclass

import cv2
import numpy as np

from .geometry_v2 import GeometryV2, Raster, Stroke, draw_four, hole_areas
from .location import (
    RangeLocation,
    RangeOnPrevLocation,
    RangeOnPrevRelatedLocation,
    RangeRelatedLocation,
)


@dataclass(frozen=True)
class OpenFour:
    """Expose proposed and accepted strokes for exact seed reconstruction."""

    original: tuple[Stroke, ...]
    corrected: tuple[Stroke, ...]
    status: str


def components(image: Raster) -> int:
    """Count eight-connected foreground components."""
    n, _ = cv2.connectedComponents((image != 0).astype(np.uint8), connectivity=8)
    return n - 1


def repair_open_four(
    strokes: tuple[Stroke, ...], side: int, thickness: int
) -> OpenFour:
    """Join a disconnected diagonal without closing the open top."""
    base = draw_four(strokes, side, thickness)
    if components(base) == 1:
        return OpenFour(strokes, strokes, "connected")
    diagonal, stem, bar = strokes
    fixed = (diagonal, stem, (diagonal[1], bar[1]))
    revised = draw_four(fixed, side, thickness)
    if components(revised) != 1:
        return OpenFour(strokes, strokes, "remaining_gap")
    if len(hole_areas(revised)) > len(hole_areas(base)):
        return OpenFour(strokes, strokes, "new_hole")
    if any(
        np.any((new != 0) & (old == 0))
        for new, old in (
            (revised[0], base[0]),
            (revised[-1], base[-1]),
            (revised[:, 0], base[:, 0]),
            (revised[:, -1], base[:, -1]),
        )
    ):
        return OpenFour(strokes, strokes, "new_border")
    return OpenFour(strokes, fixed, "joined")


class GeometryV3(GeometryV2):
    """Preserve closed-four v2 and optionally repair a disconnected open four."""

    last_open_four: OpenFour | None = None

    def generate_4_top_open(self) -> Raster:
        """Sample the same coordinates as v1, then repair before the final draw."""
        n, h, t = self.config.width, self.config.height, self.config.draw_thickness
        if self.config.channels != 1 or n != h or n < 28 or not 1 <= t <= 3:
            raise ValueError(
                "GeometryV3 open four requires square grayscale sides >=28 and thickness 1–3"
            )
        rng = self.seed_rng
        lx = RangeRelatedLocation(0.1, 0.5, n).generate(rng)
        ty = RangeRelatedLocation(0.1, 0.3, h).generate(rng)
        dx = RangeOnPrevRelatedLocation(0.15, 0.0, n).generate(rng, lx)
        my = RangeOnPrevRelatedLocation(-0.2, 0.5, h).generate(rng, ty)
        sx = RangeLocation(lx + 4, lx + 8).generate(rng)
        sy = RangeLocation(1, 8).generate(rng)
        bx = RangeOnPrevLocation(1, 0, n).generate(rng, sx)
        by = RangeLocation(my + 7, my + 12).generate(rng)
        # Fixed coordinates in the legacy third line consume no random numbers.
        strokes = (((lx, ty), (dx, my)), ((sx, sy), (bx, by)), ((lx, my), (sx, my)))
        self.last_open_four = repair_open_four(strokes, n, t)
        if self.config.draw_color == (255, 255, 255):
            return draw_four(self.last_open_four.corrected, n, t)
        image = self._init_image()
        for a, b in self.last_open_four.corrected:
            cv2.line(image, a, b, self.config.draw_color, t)
        return image
