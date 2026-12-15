"""Opt-in attenuation-aware contour widening for thin closed fours."""

import cv2
import numpy as np

from .geometry_v2 import Raster, hole_areas
from .geometry_v3 import components
from .geometry_v7 import GeometryV7

CROSS = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))


def support_radius(image: Raster) -> float:
    """Distance from the intensity centroid to the most distant nonzero pixel."""
    yy, xx = np.nonzero(image)
    weights = image[yy, xx]
    cx, cy = np.average(xx, weights=weights), np.average(yy, weights=weights)
    return float(np.hypot(xx - cx, yy - cy).max())


def widen_closed_four(image: Raster, fringe: int) -> tuple[Raster, str]:
    """Add a gray fringe to a one-pixel contour while retaining the native hole."""
    if support_radius(image) < 20:
        return image, "small_support"
    wide = np.maximum(image, np.minimum(cv2.dilate(image, CROSS), fringe))
    if (
        wide[[0, -1]].any()
        or wide[:, [0, -1]].any()
        or components(wide) != 1
        or len(hole_areas(wide)) != 1
    ):
        return image, "native_fallback"
    return wide, "wide"


class GeometryV8(GeometryV7):
    """Keep the closed-four contour connected under spatial downsampling."""

    closed_four_fringe = 64

    def generate_4_top_closed(self) -> Raster:
        image = super().generate_4_top_closed()
        self.closed_four_adjustment = "thick_control"
        if self.config.draw_thickness != 1:
            return image
        result, self.closed_four_adjustment = widen_closed_four(
            image, self.closed_four_fringe
        )
        return result
