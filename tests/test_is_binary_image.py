import numpy as np

from omr import my_img


def test_is_binary_image():
    # 黒（0）と白（255）の2値しか含まない画像は、2値画像として判定される。
    image = np.array([[[0, 0, 0], [255, 255, 255]]], dtype=np.uint8)

    assert my_img.is_binary_image(image)
