import numpy as np

from omr import my_img


def test_is_binary_image():
    image = np.array([[[0, 0, 0], [255, 255, 255]]], dtype=np.uint8)

    assert my_img.is_binary_image(image)
