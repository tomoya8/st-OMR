import numpy as np

from . import const


def decode_marks(frame_size, mark_list, mark_array_dim, is_double_mark, row_centers=None):
    """
    指定された解答欄の寸法とマークリストに基づいてマークをデコードする。

    Args:
        frame_size (tuple): 解答欄の寸法 (高さ, 幅)。
        mark_list (list): 検出されたマークのリスト、それぞれのマークはその重心で表される。
        mark_array_dim (tuple): マーク配列の寸法 (行, 列)。
        is_double_mark (bool): ダブルマークを許可するかどうかのフラグ。
        row_centers (array | None): 検出された各行の中心位置。

    Returns:
        list: 各行のデコードされたマーク文字列のリスト。ダブルマークが許可されない場合、
              複数のマークがある行は 'X' でマークされます。
    """
    mark_index = {char: index for index, char in enumerate(const.MARK_LAYOUT)}

    frame_height, frame_width = frame_size
    mark_rows, mark_cols = mark_array_dim
    if mark_rows <= 0 or mark_cols <= 0:
        raise ValueError("mark array dimensions must be positive")
    if mark_cols > len(const.MARK_LAYOUT):
        raise ValueError(
            "mark array has more columns than MARK_LAYOUT entries"
        )
    row_boundaries = None
    if row_centers is not None:
        row_centers = np.asarray(row_centers)
        if (row_centers.ndim != 1 or len(row_centers) != mark_rows
                or not np.all(np.isfinite(row_centers))
                or np.any(row_centers < 0) or np.any(row_centers >= frame_height)
                or np.any(np.diff(row_centers) <= 0)):
            raise ValueError("row centers must be ordered within the frame")
        row_boundaries = (row_centers[:-1] + row_centers[1:]) / 2

    data_list = [""] * mark_rows

    mark_centroid_list = [np.mean(mark, axis=0)[0] for mark in mark_list]
    mark_centroid_list = sorted(mark_centroid_list, key=lambda arg: arg[1])
    for mark in mark_centroid_list:
        x, y = mark
        if row_boundaries is None:
            row = min(mark_rows - 1, max(0, int((y/frame_height)*mark_rows)))
        else:
            row = int(np.searchsorted(row_boundaries, y, side="right"))
        col = min(mark_cols - 1, max(0, int((x/frame_width)*mark_cols)))
        if is_double_mark:
            data_list[row] += const.MARK_LAYOUT[col]
        elif data_list[row] == "":
            data_list[row] = const.MARK_LAYOUT[col]
        else:
            data_list[row] = "X"

    return ["X" if "X" in data else ''.join(sorted(data, key=lambda arg: mark_index[arg]))
            for data in data_list]
