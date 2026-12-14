"""Opt-in square grayscale generator with explicit finite stroke geometry."""

import math

import cv2
import numpy as np

from .geometry_v2 import Raster, Stroke, hole_areas
from .geometry_v3 import GeometryV3, components
from .utils.drawing import Drawing

GUARD = 12


class PaddedDrawing(Drawing):
    """Translate coordinates at rasterization while retaining legacy draw results."""

    def __init__(self, seed_rng, color: tuple, thickness: int, pad: int) -> None:
        """Store the guard used by the matching expanded canvas."""
        super().__init__(seed_rng, color, thickness)
        self.pad = pad

    def draw_line(
        self, img: Raster, top_location, left_location, bottom_location, right_location
    ) -> tuple[int, int, int, int]:
        """Sample legacy locations and draw on a padded canvas."""
        left = left_location.generate(self.seed_rng)
        top = top_location.generate(self.seed_rng)
        right = right_location.generate(self.seed_rng, left)
        bottom = bottom_location.generate(self.seed_rng, top)
        cv2.line(
            img,
            (left + self.pad, top + self.pad),
            (right + self.pad, bottom + self.pad),
            self.color,
            self.thickness,
        )
        return left, top, right, bottom

    def draw_ellipse(
        self,
        img: Raster,
        center_x_location,
        center_y_range,
        width_location,
        height_location,
        angle_location,
        start_angle_location,
        end_angle_location,
    ) -> tuple[int, int, int, int, int]:
        """Sample and rasterize the same legacy ellipse on the padded canvas."""
        x = center_x_location.generate(self.seed_rng)
        y = center_y_range.generate(self.seed_rng)
        w = width_location.generate(self.seed_rng)
        h = height_location.generate(self.seed_rng)
        angle = angle_location.generate(self.seed_rng)
        start = start_angle_location.generate(self.seed_rng)
        end = end_angle_location.generate(self.seed_rng)
        cv2.ellipse(
            img,
            (x + self.pad, y + self.pad),
            (w, h),
            angle,
            start,
            end,
            self.color,
            self.thickness,
        )
        return x, y, w, h, angle


class GeometryV4(GeometryV3):
    """Constrain explicit research strokes and preserve published legacy APIs."""

    def __init__(self, seed: int | None = None, config=None) -> None:
        """Keep seeded choices local and validate the supported research domain."""
        super().__init__(seed, config)
        n, t = self.config.width, self.config.draw_thickness
        if (
            self.config.height != n
            or n < 28
            or self.config.channels != 1
            or not 1 <= t <= 3
        ):
            raise ValueError(
                "GeometryV4 requires square grayscale sides >=28 and thickness 1–3"
            )

    @property
    def pad(self) -> int:
        """Cover width-dependent excursions, including legacy bottom offsets."""
        return max(GUARD, math.ceil(0.25 * self.config.width) + 4)

    def _padded(self) -> Raster:
        """Make a canvas with a guard larger than the supported stroke radii."""
        n = self.config.width + 2 * self.pad
        return np.zeros((n, n), np.uint8)

    def _fit(self, image: Raster) -> Raster:
        """Choose a support-preserving crop or isotropically fit oversized ink."""
        n = self.config.width
        y, x = np.nonzero(image)
        if not len(y):
            return image[self.pad : self.pad + n, self.pad : self.pad + n].copy()
        left, right, top, bottom = (
            int(x.min()),
            int(x.max()),
            int(y.min()),
            int(y.max()),
        )
        if right - left + 1 <= n - 2 and bottom - top + 1 <= n - 2:
            ox = int(
                np.clip(
                    self.pad, max(0, right - n + 2), min(image.shape[1] - n, left - 1)
                )
            )
            oy = int(
                np.clip(
                    self.pad, max(0, bottom - n + 2), min(image.shape[0] - n, top - 1)
                )
            )
            return image[oy : oy + n, ox : ox + n].copy()
        crop = image[top : bottom + 1, left : right + 1]
        scale = (n - 2) / max(crop.shape)
        w, h = (
            max(1, round(crop.shape[1] * scale)),
            max(1, round(crop.shape[0] * scale)),
        )
        resized = cv2.resize(crop, (w, h), interpolation=cv2.INTER_AREA)
        out = np.zeros((n, n), np.uint8)
        x0, y0 = (n - w) // 2, (n - h) // 2
        out[y0 : y0 + h, x0 : x0 + w] = resized
        return out

    def _legacy_safe(self, digit: int) -> Raster:
        """Replay primitive choices for 0/1 on an expanded intermediate canvas."""
        # The legacy implementations use the returned canvas only for drawing.
        old_draw, old_init = self.draw, self._init_image
        self.draw = PaddedDrawing(
            self.seed_rng, self.config.draw_color, self.config.draw_thickness, self.pad
        )
        self._init_image = self._padded
        try:
            image = getattr(super(), f"generate_{digit}")()
        finally:
            self.draw, self._init_image = old_draw, old_init
        return self._fit(image)

    def _sample(self, lo: float, hi: float) -> int:
        """Sample an integer coordinate from an interval relative to side length."""
        n = self.config.width
        return int(self.seed_rng.integers(round(lo * n), round(hi * n)))

    def _line(self, img: Raster, a: tuple[int, int], b: tuple[int, int]) -> None:
        """Draw a finite straight segment."""
        cv2.line(img, a, b, self.config.draw_color, self.config.draw_thickness)

    def _arc(
        self,
        img: Raster,
        center: tuple[int, int],
        axes: tuple[int, int],
        start: int,
        end: int,
    ) -> None:
        """Draw an elliptical arc with analytic endpoints."""
        cv2.ellipse(
            img,
            center,
            axes,
            0,
            start,
            end,
            self.config.draw_color,
            self.config.draw_thickness,
        )

    def generate_0(self) -> Raster:
        """Keep the legacy ellipse family with no physical clipping."""
        return self._legacy_safe(0)

    def generate_1(self) -> Raster:
        """Keep the legacy stem, optional flag, and optional foot."""
        return self._legacy_safe(1)

    def generate_2(self) -> Raster:
        """Connect the arc, descent, and lower stroke by explicit endpoints."""
        img = self._init_image()
        n = self.config.width
        cx, cy = self._sample(0.43, 0.57), self._sample(0.26, 0.34)
        rx, ry = self._sample(0.15, 0.24), self._sample(0.14, 0.23)
        a = int(self.seed_rng.integers(380, 415))
        self._arc(img, (cx, cy), (rx, ry), 180, a)
        theta = math.radians(a)
        tip = (round(cx + rx * math.cos(theta)), round(cy + ry * math.sin(theta)))
        foot = (self._sample(0.19, 0.39), self._sample(0.73, 0.85))
        right = (self._sample(0.64, 0.87), foot[1] - int(self.seed_rng.integers(0, 2)))
        assert right[0] - foot[0] >= math.ceil(0.12 * n)
        self._line(img, tip, foot)
        self._line(img, foot, right)
        return img

    def generate_3(self) -> Raster:
        """Build two connected lobes with a shared waist and finite analytic extents."""
        img = self._init_image()
        cx = self._sample(0.42, 0.58)
        middle = self._sample(0.44, 0.52)
        upper = self._sample(0.15, 0.20)
        lower = self._sample(0.15, 0.21)
        rx1, rx2 = self._sample(0.16, 0.25), self._sample(0.17, 0.27)
        top_start = int(self.seed_rng.integers(195, 236))
        end = int(self.seed_rng.integers(471, 511))
        self._arc(img, (cx, middle - upper), (rx1, upper), top_start, 450)
        self._arc(img, (cx, middle + lower), (rx2, lower), 270, end)
        return img

    def _four_canvas(self, lines: tuple[Stroke, ...]) -> Raster:
        """Rasterize accepted legacy-style proposals without native crop."""
        img = self._padded()
        for a, b in lines:
            self._line(
                img, tuple(v + self.pad for v in a), tuple(v + self.pad for v in b)
            )
        return self._fit(img)

    def generate_4(self) -> Raster:
        """Choose the open or closed style from the local seeded generator."""
        p = self.config.digit_4_version
        closed = p >= 1 or (p > 0 and self.seed_rng.random() < p)
        return self.generate_4_top_closed() if closed else self.generate_4_top_open()

    def generate_4_top_open(self) -> Raster:
        """Keep v3 candidates whose visible topology remains open after fitting."""
        super().generate_4_top_open()
        lines = self.last_open_four.corrected
        img = self._four_canvas(lines)
        if components(img) == 1 and not hole_areas(img):
            return img
        # Keep proposal-dependent slopes and limits while guaranteeing an
        # opening wider than two stroke diameters near the top of the glyph.
        n = self.config.width
        (head, knee), (stem_top, stem_bottom), _ = lines
        x = int(np.clip(knee[0], round(0.23 * n), round(0.33 * n)))
        y = int(np.clip(knee[1], round(0.42 * n), round(0.59 * n)))
        sx = int(np.clip(stem_top[0], round(0.64 * n), round(0.73 * n)))
        top_x = x + int(np.clip(head[0] - knee[0], 0, round(0.08 * n)))
        top_y = int(np.clip(head[1], round(0.13 * n), round(0.25 * n)))
        sy = int(np.clip(stem_top[1], round(0.13 * n), round(0.25 * n)))
        end_y = int(np.clip(stem_bottom[1], round(0.76 * n), round(0.87 * n)))
        return self._four_canvas(
            (((top_x, top_y), (x, y)), ((sx, sy), (sx, end_y)), ((x, y), (sx + 2, y)))
        )

    def generate_4_top_closed(self) -> Raster:
        """Retain v2 proposals and preserve an enclosed triangle after fitting."""
        super().generate_4_top_closed()
        img = self._four_canvas(self.last_four.corrected)
        if components(img) == 1 and len(hole_areas(img)) == 1:
            return img
        n = self.config.width
        sx, y0, by = round(0.62 * n), round(0.15 * n), round(0.55 * n)
        corner = (round(0.21 * n), by)
        return self._four_canvas(
            (
                ((sx, y0), (sx, round(0.85 * n))),
                (corner, (sx, y0)),
                (corner, (round(0.80 * n), by)),
            )
        )

    def generate_5(self) -> Raster:
        """Scale legacy-like proportions and join a lower arc without cyclic roll."""
        img = self._init_image()
        x0, x1 = self._sample(0.29, 0.42), self._sample(0.58, 0.74)
        top = self._sample(0.15, 0.24)
        rx, ry = self._sample(0.15, 0.23), self._sample(0.14, 0.21)
        cx, cy = self._sample(0.48, 0.58), self._sample(0.65, 0.73)
        a = int(self.seed_rng.integers(235, 257))
        b = int(self.seed_rng.integers(480, 514))
        theta = math.radians(a)
        plug = (round(cx + rx * math.cos(theta)), round(cy + ry * math.sin(theta)))
        self._line(img, (x0, top), (x1, top - int(self.seed_rng.integers(0, 2))))
        self._line(img, (x0, top), plug)
        self._arc(img, (cx, cy), (rx, ry), a, b)
        return img

    def generate_7(self) -> Raster:
        """Keep a distinguishable head and put the optional bar on the spine."""
        img = self._init_image()
        lx = self._sample(0.14, 0.33)
        rx = max(lx + math.ceil(0.17 * self.config.width), self._sample(0.40, 0.81))
        y0, y1 = self._sample(0.17, 0.27), self._sample(0.14, 0.29)
        bx, by = min(rx - 1, self._sample(0.22, 0.68)), self._sample(0.68, 0.85)
        self._line(img, (lx, y0), (rx, y1))
        self._line(img, (rx, y1), (bx, by))
        p = self.config.digit_7_h_line_proba
        if p >= 1 or (p > 0 and self.seed_rng.random() < p):
            y = (y1 + by) // 2
            x = round(rx + (bx - rx) * (y - y1) / (by - y1))
            length = max(2, self._sample(0.07, 0.16))
            self._line(
                img,
                (max(3, x - length), y),
                (min(self.config.width - 4, x + length), y),
            )
        return img

    def generate_8(self) -> Raster:
        """Join two closed loops whose interiors survive the native stroke width."""
        img = self._init_image()
        n, t = self.config.width, self.config.draw_thickness
        hmax = (n - 2 * ((t + 1) // 2) - 4) // 2
        h1 = min(hmax - 4, max(4, self._sample(0.14, 0.22)))
        h2 = min(hmax - h1, max(4, self._sample(0.15, 0.24)))
        w1, w2 = max(4, self._sample(0.15, 0.23)), max(4, self._sample(0.16, 0.27))
        cx = self._sample(0.44, 0.56)
        top = (n - 2 * (h1 + h2)) // 2
        self._arc(img, (cx, top + h1), (w1, h1), 0, 360)
        self._arc(img, (cx, top + 2 * h1 + h2), (w2, h2), 0, 360)
        return img
