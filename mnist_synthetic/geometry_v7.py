"""Opt-in joined-stem repair for the thick open-four style."""

import math

from .geometry_v2 import Raster, hole_areas
from .geometry_v3 import components
from .geometry_v6 import GeometryV6, stem_clearance


class GeometryV7(GeometryV6):
    """Increase thick-stroke clearance without breaking the crossbar junction."""

    joined_clearance_fraction = 0.22

    def generate_4_top_open(self) -> Raster:
        baseline = super().generate_4_top_open()
        lines = self.accepted_four_lines
        self.open_four_adjustment = "thin_control"
        if self.config.draw_thickness != 3:
            return baseline
        (tip, knee), (upper, lower), bar = lines
        side = self.config.width
        target = self.joined_clearance_fraction * side
        self.open_four_adjustment = "wide"
        if stem_clearance(tip, (upper, lower)) >= target:
            return baseline
        self.open_four_adjustment = "insufficient_room"
        if not upper[1] < knee[1] < lower[1]:
            return baseline
        safe_x = side - 4
        limit = min(math.floor(0.16 * side), safe_x - max(upper[0], lower[0]))
        for step in range(1, limit + 1):
            top = (upper[0] + step, upper[1])
            bottom = (lower[0] + step, lower[1])
            if stem_clearance(tip, (top, bottom)) < target:
                continue
            u = (knee[1] - top[1]) / (bottom[1] - top[1])
            joint = (round(top[0] + u * (bottom[0] - top[0])), knee[1])
            overhang = max(0, bar[1][0] - (joint[0] - step))
            bar_tip = (min(safe_x, joint[0] + overhang), joint[1])
            replacement = ((tip, knee), (top, joint), (joint, bottom), (knee, joint))
            if bar_tip != joint:
                replacement += ((joint, bar_tip),)
            if joint[0] <= knee[0]:
                return baseline
            image = self._four_canvas(replacement)
            if (
                components(image) == 1
                and not hole_areas(image)
                and not image[[0, -1]].any()
                and not image[:, [0, -1]].any()
            ):
                self.open_four_adjustment = "changed"
                return image
            self.accepted_four_lines = lines
            self.open_four_adjustment = "native_fallback"
            return baseline
        return baseline
