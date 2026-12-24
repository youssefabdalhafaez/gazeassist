import numpy as np
import pytest

from gaze_object_recognition.core.coords import Box, CropTransform, DisplayTransform, Letterbox, iou, padded_crop, square_crop


def test_letterbox_roundtrip_16x9():
    lb = Letterbox.fit(1280, 720, 640)
    assert lb.scale == pytest.approx(0.5)
    assert lb.pad_x == pytest.approx(0) and lb.pad_y == pytest.approx(140)
    # a point in model space maps back to the frame
    x, y = lb.to_frame(320, 140 + 180)
    assert (x, y) == pytest.approx((640, 360))
    img = np.zeros((720, 1280, 3), np.uint8)
    out = lb.apply(img)
    assert out.shape == (640, 640, 3)
    assert out[0, 0, 0] == 114 and out[200, 320, 0] == 0  # padding vs image content


def test_letterbox_box_is_clipped():
    lb = Letterbox.fit(1280, 720, 640)
    b = lb.box_to_frame(-10, 100, 700, 600)
    assert b.x1 == 0 and b.x2 == 1280 and b.y2 == 720


def test_display_transform_mirror_roundtrip():
    xf = DisplayTransform.fit(1280, 720, 1000, 800, mirror=True)
    for pt in [(0, 0), (100, 50), (1279, 719), (640, 360)]:
        d = xf.to_display(*pt)
        assert xf.to_frame(*d) == pytest.approx(pt)
    # mirroring flips x only
    assert xf.to_display(0, 0)[0] > xf.to_display(1000, 0)[0]
    nm = DisplayTransform.fit(1280, 720, 1000, 800, mirror=False)
    assert nm.to_display(0, 0)[0] < nm.to_display(1000, 0)[0]


def test_box_to_display_mirrored_keeps_order():
    xf = DisplayTransform.fit(1280, 720, 1280, 720, mirror=True)
    x1, y1, x2, y2 = xf.box_to_display(Box(100, 100, 200, 300))
    assert x1 < x2 and (x1, x2) == pytest.approx((1080, 1180))


def test_box_ops():
    a, b = Box(0, 0, 10, 10), Box(5, 0, 15, 10)
    assert iou(a, b) == pytest.approx(50 / 150)
    assert a.distance_to_point(13, 14) == pytest.approx(5)
    assert a.distance_to_point(5, 5) == 0
    assert a.expand(0.1).as_tuple() == pytest.approx((-1, -1, 11, 11))


def test_crop_transform_roundtrip():
    ct = CropTransform(100, 50, 200, 200, 448, 448)
    assert ct.from_frame(*ct.to_frame(10, 20)) == pytest.approx((10, 20))


def test_square_crop_pads_outside_frame():
    img = np.arange(100 * 100 * 3, dtype=np.uint8).reshape(100, 100, 3)
    out, ct = square_crop(img, Box(-20, -20, 30, 30), 64)
    assert out.shape == (64, 64, 3)
    assert ct.x0 == -20


def test_padded_crop_native_resolution_and_min_side():
    img = np.zeros((720, 1280, 3), np.uint8)
    c = padded_crop(img, Box(100, 100, 110, 400), pad_frac=0.1, min_side=32)
    assert c.shape[1] >= 32 and c.shape[0] == pytest.approx(360, abs=2)
