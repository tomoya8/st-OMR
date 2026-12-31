import numpy as np

from conftest import YAMABUKI, draw_marker_ids


def test_marker_id_is_drawn_in_yamabuki():
    # マーカー ID のラベルが山吹色で描画され、元画像が変更されないことを検証する。
    image = np.full((100, 100, 3), 255, dtype=np.uint8)
    corners = [np.array([[[10, 10], [90, 10], [90, 90], [10, 90]]], dtype=np.float32)]
    ids = np.array([[2]], dtype=np.int32)

    annotated = draw_marker_ids(image, corners, ids)

    assert np.any(np.all(annotated == YAMABUKI, axis=2))
    assert np.all(image == 255)
