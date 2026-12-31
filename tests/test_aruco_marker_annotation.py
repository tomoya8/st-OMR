import cv2
import numpy as np
import pymupdf

from conftest import YAMABUKI, add_image_page, draw_marker_ids


def test_marker_id_is_drawn_in_yamabuki():
    # マーカー ID のラベルが山吹色で描画され、元画像が変更されないことを検証する。
    image = np.full((100, 100, 3), 255, dtype=np.uint8)
    corners = [np.array([[[10, 10], [90, 10], [90, 90], [10, 90]]], dtype=np.float32)]
    ids = np.array([[2]], dtype=np.int32)

    annotated = draw_marker_ids(image, corners, ids)

    assert np.any(np.all(annotated == YAMABUKI, axis=2))
    assert np.all(image == 255)


def test_result_pdf_preserves_pages_and_colors():
    images = [
        np.full((20, 40, 3), (0, 0, 255), dtype=np.uint8),
        np.full((30, 20, 3), YAMABUKI, dtype=np.uint8),
    ]
    with pymupdf.open() as document:
        for image in images:
            add_image_page(document, image)
        pdf_bytes = document.tobytes()

    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as document:
        assert len(document) == len(images)
        for page, image in zip(document, images):
            pixmap = page.get_pixmap(alpha=False)
            pixels = np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(
                pixmap.height, pixmap.width, 3)
            np.testing.assert_array_equal(pixels, cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
