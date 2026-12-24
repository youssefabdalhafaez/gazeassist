"""Coordinate systems and conversions.

There is exactly ONE canonical coordinate system for every computation in the
application: **frame pixels** of the original, unmirrored camera frame
(origin top-left, x to the right, y down, units = pixels of the captured frame).

Everything else is a *view* of that system and must be converted explicitly:

* model-input coordinates (letterboxed / resized square tensors) -> ``Letterbox``
* crop coordinates (face crop, object crop)                       -> ``CropTransform``
* display coordinates (scaled and optionally mirrored preview)   -> ``DisplayTransform``

No module may store or exchange coordinates in any other system.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Box:
    """Axis-aligned box in canonical frame pixels (x1 < x2, y1 < y2)."""

    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def w(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def h(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.w * self.h

    @property
    def center(self) -> tuple[float, float]:
        return (0.5 * (self.x1 + self.x2), 0.5 * (self.y1 + self.y2))

    def clip(self, width: int, height: int) -> "Box":
        return Box(
            float(min(max(self.x1, 0.0), width)),
            float(min(max(self.y1, 0.0), height)),
            float(min(max(self.x2, 0.0), width)),
            float(min(max(self.y2, 0.0), height)),
        )

    def expand(self, frac: float) -> "Box":
        dx, dy = self.w * frac, self.h * frac
        return Box(self.x1 - dx, self.y1 - dy, self.x2 + dx, self.y2 + dy)

    def contains(self, x: float, y: float) -> bool:
        return self.x1 <= x <= self.x2 and self.y1 <= y <= self.y2

    def distance_to_point(self, x: float, y: float) -> float:
        """Euclidean distance from a point to the box (0 when inside)."""
        dx = max(self.x1 - x, 0.0, x - self.x2)
        dy = max(self.y1 - y, 0.0, y - self.y2)
        return float(np.hypot(dx, dy))

    def as_tuple(self) -> tuple[float, float, float, float]:
        return (self.x1, self.y1, self.x2, self.y2)


def iou(a: Box, b: Box) -> float:
    ix1, iy1 = max(a.x1, b.x1), max(a.y1, b.y1)
    ix2, iy2 = min(a.x2, b.x2), min(a.y2, b.y2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = a.area + b.area - inter
    return float(inter / union) if union > 0 else 0.0


@dataclass(frozen=True)
class Letterbox:
    """Aspect-preserving resize + pad of a frame into a square model input.

    ``model = frame * scale + pad``; inverse maps model-input pixels back to frame pixels.
    """

    scale: float
    pad_x: float
    pad_y: float
    size: int
    src_w: int
    src_h: int

    @classmethod
    def fit(cls, src_w: int, src_h: int, size: int) -> "Letterbox":
        scale = min(size / src_w, size / src_h)
        new_w, new_h = round(src_w * scale), round(src_h * scale)
        return cls(scale, (size - new_w) / 2.0, (size - new_h) / 2.0, size, src_w, src_h)

    def apply(self, image: np.ndarray, pad_value: int = 114) -> np.ndarray:
        new_w, new_h = round(self.src_w * self.scale), round(self.src_h * self.scale)
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        out = np.full((self.size, self.size, 3), pad_value, dtype=image.dtype)
        left, top = int(round(self.pad_x - 0.1)), int(round(self.pad_y - 0.1))
        out[top : top + new_h, left : left + new_w] = resized
        return out

    def to_frame(self, x: float, y: float) -> tuple[float, float]:
        return ((x - self.pad_x) / self.scale, (y - self.pad_y) / self.scale)

    def box_to_frame(self, x1: float, y1: float, x2: float, y2: float) -> Box:
        a = self.to_frame(x1, y1)
        b = self.to_frame(x2, y2)
        return Box(a[0], a[1], b[0], b[1]).clip(self.src_w, self.src_h)


@dataclass(frozen=True)
class CropTransform:
    """A crop taken from the canonical frame (integer pixel offsets, optional resize)."""

    x0: int
    y0: int
    w: int
    h: int
    out_w: int
    out_h: int

    def to_frame(self, x: float, y: float) -> tuple[float, float]:
        return (self.x0 + x * self.w / self.out_w, self.y0 + y * self.h / self.out_h)

    def from_frame(self, x: float, y: float) -> tuple[float, float]:
        return ((x - self.x0) * self.out_w / self.w, (y - self.y0) * self.out_h / self.h)


def square_crop(frame: np.ndarray, box: Box, out_size: int, pad_frac: float = 0.0) -> tuple[np.ndarray, CropTransform]:
    """Crop a square region centred on ``box`` (padded with edge replication if outside the frame)."""
    cx, cy = box.center
    side = max(box.w, box.h) * (1.0 + 2.0 * pad_frac)
    side = max(side, 2.0)
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    s = int(round(side))
    h, w = frame.shape[:2]
    pad_l, pad_t = max(0, -x0), max(0, -y0)
    pad_r, pad_b = max(0, x0 + s - w), max(0, y0 + s - h)
    region = frame[max(0, y0) : min(h, y0 + s), max(0, x0) : min(w, x0 + s)]
    if pad_l or pad_t or pad_r or pad_b:
        region = cv2.copyMakeBorder(region, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REPLICATE)
    out = cv2.resize(region, (out_size, out_size), interpolation=cv2.INTER_AREA if s > out_size else cv2.INTER_LINEAR)
    return out, CropTransform(x0, y0, s, s, out_size, out_size)


def padded_crop(frame: np.ndarray, box: Box, pad_frac: float = 0.12, min_side: int = 32) -> np.ndarray:
    """Context-padded rectangular crop at native resolution (no resize) for recognition."""
    b = box.expand(pad_frac)
    if b.w < min_side:
        c = b.center[0]
        b = Box(c - min_side / 2, b.y1, c + min_side / 2, b.y2)
    if b.h < min_side:
        c = b.center[1]
        b = Box(b.x1, c - min_side / 2, b.x2, c + min_side / 2)
    h, w = frame.shape[:2]
    b = b.clip(w, h)
    return frame[int(b.y1) : int(np.ceil(b.y2)), int(b.x1) : int(np.ceil(b.x2))].copy()


@dataclass(frozen=True)
class DisplayTransform:
    """Maps canonical frame pixels to widget pixels (uniform scale, offset, optional mirror)."""

    frame_w: int
    frame_h: int
    scale: float
    off_x: float
    off_y: float
    mirror: bool

    @classmethod
    def fit(cls, frame_w: int, frame_h: int, widget_w: int, widget_h: int, mirror: bool) -> "DisplayTransform":
        scale = min(widget_w / frame_w, widget_h / frame_h)
        return cls(frame_w, frame_h, scale, (widget_w - frame_w * scale) / 2, (widget_h - frame_h * scale) / 2, mirror)

    def to_display(self, x: float, y: float) -> tuple[float, float]:
        fx = (self.frame_w - x) if self.mirror else x
        return (self.off_x + fx * self.scale, self.off_y + y * self.scale)

    def to_frame(self, dx: float, dy: float) -> tuple[float, float]:
        fx = (dx - self.off_x) / self.scale
        fy = (dy - self.off_y) / self.scale
        return ((self.frame_w - fx) if self.mirror else fx, fy)

    def box_to_display(self, box: Box) -> tuple[float, float, float, float]:
        ax, ay = self.to_display(box.x1, box.y1)
        bx, by = self.to_display(box.x2, box.y2)
        return (min(ax, bx), min(ay, by), max(ax, bx), max(ay, by))
