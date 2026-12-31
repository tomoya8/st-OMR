import cv2
import numpy as np

from omr import my_img


def test_remove_lines_preserves_an_isolated_filled_mark():
    image = np.zeros((100, 100), dtype=np.uint8)
    cv2.circle(image, (50, 50), 10, 255, -1)

    result = my_img.remove_lines(image)

    np.testing.assert_array_equal(result, image)


def test_remove_lines_removes_long_horizontal_and_vertical_lines():
    image = np.zeros((100, 100), dtype=np.uint8)
    cv2.line(image, (0, 20), (99, 20), 255, 2)
    cv2.line(image, (70, 0), (70, 99), 255, 2)

    result = my_img.remove_lines(image)

    assert not np.any(result)
