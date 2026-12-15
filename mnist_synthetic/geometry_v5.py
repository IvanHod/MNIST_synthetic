"""Opt-in v4 generator with a constrained flag on class one."""

import math

import cv2

from .generator import NumbersGenerator
from .geometry_v2 import Raster
from .geometry_v4 import GeometryV4, PaddedDrawing
from .location import IntLocation, RangeOnPrevRelatedLocation


class OneDrawing(PaddedDrawing):
    """Keep the sampled stroke stream and constrain the optional flag endpoint."""

    def draw_line(
        self, img: Raster, top_location, left_location, bottom_location, right_location
    ) -> tuple[int, int, int, int]:
        if not (
            isinstance(top_location, IntLocation)
            and isinstance(right_location, RangeOnPrevRelatedLocation)
        ):
            return super().draw_line(
                img, top_location, left_location, bottom_location, right_location
            )
        left = left_location.generate(self.seed_rng)
        top = top_location.generate(self.seed_rng)
        right = right_location.generate(self.seed_rng, left)
        bottom = bottom_location.generate(self.seed_rng, top)
        run = max(2, abs(right - left))
        right = left - run
        bottom = max(bottom, top + math.ceil(0.9 * run) + 1)
        cv2.line(
            img,
            (left + self.pad, top + self.pad),
            (right + self.pad, bottom + self.pad),
            self.color,
            self.thickness,
        )
        return left, top, right, bottom


class GeometryV5(GeometryV4):
    """Separate the optional class-one flag from a shallow class-seven head."""

    def generate_1(self) -> Raster:
        old_draw, old_init = self.draw, self._init_image
        self.draw = OneDrawing(
            self.seed_rng, self.config.draw_color, self.config.draw_thickness, self.pad
        )
        self._init_image = self._padded
        try:
            image = NumbersGenerator.generate_1(self)
        finally:
            self.draw, self._init_image = old_draw, old_init
        return self._fit(image)
