# Copyright (c) 2024 Tomoya Konishi
# SPDX-License-Identifier: MIT
import numpy as np
import cv2

def is_binary_image(image):
    unique_values = np.unique(image)
    return len(unique_values) == 2 and set(unique_values).issubset({0, 255})


def is_gray_image(image):
    img_blue, img_green, img_red = cv2.split(image)
    return (img_blue==img_green).all() & (img_green==img_red).all()


def remove_lines(image):
    """
    画像から線状の領域を削除します。

    Args:
        image (numpy.ndarray): 入力画像。

    Returns:
        numpy.ndarray: 線状の領域が削除された画像。
    """
    img = image.copy()
    height, width = img.shape[:2]
    if height < 3 or width < 3:
        return img

    horizontal_length = min(width, max(3, width // 2))
    vertical_length = min(height, max(3, height // 2))
    horizontal_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (horizontal_length, 1))
    vertical_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (1, vertical_length))
    horizontal_lines = cv2.morphologyEx(img, cv2.MORPH_OPEN, horizontal_kernel)
    vertical_lines = cv2.morphologyEx(img, cv2.MORPH_OPEN, vertical_kernel)
    line_mask = cv2.bitwise_or(horizontal_lines, vertical_lines)
    img[line_mask != 0] = 0
    return img
