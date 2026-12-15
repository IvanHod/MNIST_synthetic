"""Opt-in local opening correction for narrow open fours."""

import math

from .geometry_v2 import Raster, Stroke, hole_areas
from .geometry_v3 import components
from .geometry_v5 import GeometryV5


def stem_clearance(tip: tuple[int, int], stem: Stroke) -> float:
    """Distance from a tip to the finite centerline of the opposite stroke."""
    (ax, ay), (bx, by) = stem
    dx, dy = bx - ax, by - ay
    length_sq = dx * dx + dy * dy
    projection = ((tip[0] - ax) * dx + (tip[1] - ay) * dy) / max(1, length_sq)
    u = min(1.0, max(0.0, projection))
    return math.hypot(tip[0] - ax - u * dx, tip[1] - ay - u * dy)


class GeometryV6(GeometryV5):
    """Widen the open-four mouth while preserving the crossbar and knee."""

    clearance_fraction = 0.18

    def _four_canvas(self, lines: tuple[Stroke, ...]) -> Raster:
        self.accepted_four_lines = lines
        return super()._four_canvas(lines)

    def generate_4_top_open(self) -> Raster:
        original = super().generate_4_top_open()
        lines = self.accepted_four_lines
        (tip, knee), stem, crossbar = lines
        side = self.config.width
        target = self.clearance_fraction * side
        self.open_four_adjustment = "wide"
        self.original_four_lines = lines
        if stem_clearance(tip, stem) >= target:
            return original
        self.open_four_adjustment = "insufficient_room"
        min_x = max(1 + self.config.draw_thickness, tip[0] - math.floor(0.20 * side))
        for x in range(tip[0] - 1, min_x - 1, -1):
            if stem_clearance((x, tip[1]), stem) < target:
                continue
            replacement = (((x, tip[1]), knee), stem, crossbar)
            image = super()._four_canvas(replacement)
            if components(image) != 1 or hole_areas(image):
                self.open_four_adjustment = "native_fallback"
                return original
            self.accepted_four_lines = replacement
            self.open_four_adjustment = "changed"
            return image
        return original
