import numpy as np
import pytest

from omr import decoder


def test_decode_marks_maps_centroid_to_layout():
    # マークの重心位置が、指定した行・列レイアウトの解答番号へ変換されることを検証する。
    marks = [
        np.array([[[10.0, 10.0]]]),
        np.array([[[30.0, 10.0]]]),
    ]

    result = decoder.decode_marks((20.0, 40.0), marks, (2, 4), True)

    assert result == ["", "24"]


def test_decode_marks_detects_double_mark():
    # ダブルマークが無効な設定の場合、解答を "X" と判定することを検証する。
    marks = [
        np.array([[[5.0, 5.0]]]),
        np.array([[[15.0, 5.0]]]),
    ]

    result = decoder.decode_marks((20.0, 20.0), marks, (1, 4), False)

    assert result == ["X"]


def test_decode_marks_uses_nonuniform_row_centers():
    marks = [np.array([[[5.0, y]]]) for y in (10, 35, 57, 73)]
    result = decoder.decode_marks((100.0, 20.0), marks, (4, 2), True, [10, 35, 57, 78])
    assert result == ["1", "1", "1", "1"]


@pytest.mark.parametrize("centers", [[10, 35], [10, 35, 35, 78], [10, 35, 57, 101]])
def test_decode_marks_rejects_invalid_row_centers(centers):
    with pytest.raises(ValueError):
        decoder.decode_marks((100.0, 20.0), [], (4, 2), True, centers)


def test_decode_marks_rejects_too_many_columns():
    # 許可範囲を超える列数では、設定エラーとして ValueError を発生させることを検証する。
    with pytest.raises(ValueError):
        decoder.decode_marks((20.0, 20.0), [], (1, 11), True)
