import cv2
import imutils
import numpy as np
import streamlit as st
from imutils.perspective import four_point_transform, order_points

from . import const


def correct_tilt(img):
    """最も大きい枠の辺から傾きを推定して補正する。"""
    frame_list = find_frames_orig(img)
    if frame_list:
        max_frame = max(frame_list, key=cv2.contourArea)
        corners = cv2.boxPoints(cv2.minAreaRect(max_frame))
        dx, dy = corners[1] - corners[0]
        angle = (np.degrees(np.arctan2(dy, dx)) + 45) % 90 - 45
        if abs(angle) >= 0.25:
            img = imutils.rotate(img, angle)
    return img


def auto_frame_edges(gray):
    """画像内のエッジ強度からCannyの二つの閾値を推定する。"""
    dx = cv2.Sobel(gray, cv2.CV_16S, 1, 0)
    dy = cv2.Sobel(gray, cv2.CV_16S, 0, 1)
    gradients = cv2.add(cv2.convertScaleAbs(dx), cv2.convertScaleAbs(dy))
    nonzero = gradients[gradients > 0]
    if not nonzero.size:
        return np.zeros_like(gray)
    high, _ = cv2.threshold(nonzero, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    high = max(10, high)
    return cv2.Canny(gray, high * 0.4, high)


def _sort_frames_reading_order(contours):
    rows = []
    for contour in sorted(contours, key=lambda frame: np.min(frame[:, 1])):
        top = float(np.min(contour[:, 1]))
        bottom = float(np.max(contour[:, 1]))
        height = max(1.0, bottom - top)
        matching_rows = []
        for row in rows:
            overlap = min(bottom, row["bottom"]) - max(top, row["top"])
            row_height = max(1.0, row["bottom"] - row["top"])
            overlap_ratio = max(0.0, overlap) / min(height, row_height)
            if overlap_ratio >= 0.5:
                matching_rows.append((overlap_ratio, row))

        if matching_rows:
            row = max(matching_rows, key=lambda match: match[0])[1]
            row["contours"].append(contour)
            row["top"] = float(np.median([np.min(frame[:, 1]) for frame in row["contours"]]))
            row["bottom"] = float(np.median([np.max(frame[:, 1]) for frame in row["contours"]]))
        else:
            rows.append({"top": top, "bottom": bottom, "contours": [contour]})

    rows.sort(key=lambda row: row["top"])
    return [
        frame
        for row in rows
        for frame in sorted(row["contours"], key=lambda item: np.min(item[:, 0]))
    ]


def find_frames_orig(img, include_nested=False):
    """罫線の輪郭から四角形の解答枠候補を検出する。"""
    img = cv2.medianBlur(img, 1)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = cv2.GaussianBlur(img, (5, 5), 5)
    edged = auto_frame_edges(img)

    mode = cv2.RETR_TREE if include_nested else cv2.RETR_EXTERNAL
    cnt_list = []
    for close_gaps in (False, True):
        if close_gaps:
            edged = cv2.morphologyEx(edged, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        frame_contours, hierarchy = cv2.findContours(edged, mode, cv2.CHAIN_APPROX_SIMPLE)
        if hierarchy is None:
            continue
        accepted = set()
        for index, contour in enumerate(frame_contours):
            parent = hierarchy[0, index, 3]
            while parent != -1 and parent not in accepted:
                parent = hierarchy[0, parent, 3]
            if parent != -1:
                continue
            if cv2.contourArea(contour) < img.shape[0] * img.shape[1] * const.IGNORE_FRAMES_SMALLER_THAN:
                continue

            perimeter = cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
            if len(approx) == 4:
                if close_gaps:
                    _, (width, height), _ = cv2.minAreaRect(approx)
                    if (not width or not height
                            or cv2.contourArea(approx) < width * height * 0.95):
                        continue
                accepted.add(index)
                point_sums = [point[0][0] + point[0][1] for point in approx]
                start = point_sums.index(min(point_sums))
                approx = np.roll(approx, -start, axis=0)
                cnt_list.append(approx.reshape(4, 2))
        if cnt_list:
            break

    return _sort_frames_reading_order(cnt_list)


def _markers_overlap(first, second):
    first = first.reshape(4, 2).astype(np.float32)
    second = second.reshape(4, 2).astype(np.float32)
    area = min(cv2.contourArea(first), cv2.contourArea(second))
    if area == 0:
        return False
    intersection, _ = cv2.intersectConvexConvex(first, second)
    return intersection / area > 0.5


def detect_aruco_markers(img):
    """長辺1000px以下でマーカーを検出し、座標を元画像に戻す。"""
    input_image = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    height, width = input_image.shape
    scale = min(1.0, 1000 / max(height, width))
    if scale < 1.0:
        scaled_image = cv2.resize(
            input_image, (max(1, round(width * scale)), max(1, round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        scaled_image = input_image

    detector_params = cv2.aruco.DetectorParameters()
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_250)
    detector = cv2.aruco.ArucoDetector(dictionary, detector_params)
    corners, ids, _ = detector.detectMarkers(scaled_image)
    corners = list(corners)
    marker_ids = [] if ids is None else ids.flatten().tolist()

    if not set(range(1, 7)).issubset(marker_ids):
        blurred = cv2.GaussianBlur(scaled_image, (3, 3), 0)
        extra_corners, extra_ids, _ = detector.detectMarkers(blurred)
        if extra_ids is not None:
            for corner, marker_id in zip(extra_corners, extra_ids.flatten()):
                if any(
                    existing_id == marker_id and _markers_overlap(existing, corner)
                    for existing, existing_id in zip(corners, marker_ids)
                ):
                    continue
                corners.append(corner)
                marker_ids.append(int(marker_id))

    if not marker_ids:
        return [], np.empty((0, 1), dtype=np.int32)

    x_scale = width / scaled_image.shape[1]
    y_scale = height / scaled_image.shape[0]
    for marker in corners:
        marker[:, :, 0] *= x_scale
        marker[:, :, 1] *= y_scale
    return corners, np.array(marker_ids, dtype=np.int32).reshape(-1, 1)


def find_frames(img, filter_non_mark_frames=True):
    """マーカーまたは罫線から解答枠を検出し、読み取り順に返す。"""
    marker_corners, marker_ids = detect_aruco_markers(img)

    cnt_list = []
    if len(marker_ids):
        ids = marker_ids.flatten().tolist()
        if len(set(ids)) != len(ids) or any(
            _markers_overlap(first, second)
            for i, first in enumerate(marker_corners)
            for second in marker_corners[i + 1:]
        ):
            st.error(
                "ArUcoマーカーの検出結果が重複または競合しています。"
                "ページを再スキャンしてください。",
                icon="❌",
            )
            return []

        marker_positions = {}
        for corners, marker_id in zip(marker_corners, marker_ids.flatten()):
            marker_positions[int(marker_id)] = corners[0]

        marker_pairs = ((1, 2), (3, 4), (5, 6))
        incomplete_pairs = [
            (top_left_id, bottom_right_id)
            for top_left_id, bottom_right_id in marker_pairs
            if (top_left_id in marker_positions) != (bottom_right_id in marker_positions)
        ]
        if incomplete_pairs:
            missing_ids = ", ".join(
                str(marker_id)
                for pair in incomplete_pairs
                for marker_id in pair
                if marker_id not in marker_positions
            )
            st.error(
                "ArUcoマーカーのペアが不完全です。マーカーID {} が検出されませんでした。"
                "ページを再スキャンしてください。".format(missing_ids),
                icon="❌",
            )
            return []

        for top_left_id, bottom_right_id in marker_pairs:
            if top_left_id not in marker_positions or bottom_right_id not in marker_positions:
                continue
            top_left_marker = marker_positions[top_left_id]
            bottom_right_marker = marker_positions[bottom_right_id]
            top_left = top_left_marker[np.argmax(top_left_marker.sum(axis=1))]
            bottom_right = bottom_right_marker[np.argmin(bottom_right_marker.sum(axis=1))]
            x1, y1 = top_left
            x2, y2 = bottom_right
            if x2 > x1 and y2 > y1:
                contour = np.array([
                    [x1, y1], [x2, y1], [x2, y2], [x1, y2]
                ], dtype=np.int32)
                cnt_list.append(contour)

    if cnt_list:
        if filter_non_mark_frames:
            cnt_list = [
                frame for frame in cnt_list if contains_mark_symbols(img, frame, allow_faint=True)
            ]
    else:
        candidates = []
        for frame in find_frames_orig(img, include_nested=True):
            has_mark_symbols = contains_mark_symbols(img, frame)
            candidate = (
                trim_question_number_column(img, frame)
                if has_mark_symbols else frame
            )
            if filter_non_mark_frames:
                if candidate is not frame:
                    has_mark_symbols = contains_mark_symbols(img, candidate)
                if not has_mark_symbols:
                    continue
            candidates.append(candidate)
        cnt_list = candidates

    return _sort_frames_reading_order(cnt_list)


def trim_question_number_column(image, frame):
    """長い縦罫線で区切られた問題番号欄を解答枠から除く。"""
    warped = four_point_transform(image, frame)
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    if height < 20 or width < 40:
        return frame

    ink = (gray < 180).astype(np.uint8)
    ink = cv2.dilate(ink, np.ones((1, 5), np.uint8))
    line_scores = ink[int(height * 0.05):int(height * 0.95)].mean(axis=0)
    indices = np.flatnonzero(line_scores >= 0.8)
    if not len(indices):
        return frame

    for group in np.split(indices, np.where(np.diff(indices) > 1)[0] + 1):
        x = int(round(group.mean()))
        if not (width * 0.04 <= x <= width * 0.25
                and len(group) <= max(8, width * 0.03)):
            continue
        left = np.array([[0, 0], [x, 0], [x, height - 1], [0, height - 1]])
        right = np.array([[x, 0], [width - 1, 0],
                          [width - 1, height - 1], [x, height - 1]])
        if contains_mark_symbols(warped, left) or not contains_mark_symbols(warped, right):
            continue

        top_left, top_right, bottom_right, bottom_left = order_points(frame)
        fraction = x / (width - 1)
        top_left = top_left + fraction * (top_right - top_left)
        bottom_left = bottom_left + fraction * (bottom_right - bottom_left)
        return np.rint([top_left, top_right, bottom_right, bottom_left]).astype(np.int32)
    return frame


def contains_mark_symbols(image, frame, allow_faint=False):
    """円形のマーク候補を探し、必要なら薄い印刷も調べる。"""
    warped = four_point_transform(image, frame)
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    if min(height, width) <= 10:
        return False

    thresholds = (175, 205, 230, 240, 250) if allow_faint else (175, 205, 230)
    for threshold in thresholds:
        if threshold == 240:
            gray = cv2.GaussianBlur(gray, (3, 3), 0)
        _, mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY_INV)
        mask[:3, :] = mask[-3:, :] = 0
        mask[:, :3] = mask[:, -3:] = 0
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        candidates = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if not (8 <= w <= 60 and 8 <= h <= 60 and 0.78 <= w / h <= 1.28):
                continue
            perimeter = cv2.arcLength(contour, True)
            if not perimeter or 4 * np.pi * cv2.contourArea(contour) / perimeter ** 2 < 0.7:
                continue
            center = (x + w / 2, y + h / 2)
            size = max(w, h)
            if (abs(center[0] - width / 2) <= width * 0.15
                    and abs(center[1] - height / 2) <= height * 0.15
                    and 0.5 <= width / height <= 2):
                return True
            for other_x, other_y, other_size in candidates:
                if not 0.6 <= size / other_size <= 1.67:
                    continue
                dx, dy = abs(center[0] - other_x), abs(center[1] - other_y)
                tolerance = max(size, other_size) * 0.7
                if ((size <= dx <= max(size, other_size) * 3 and dy <= tolerance + dx * 0.05)
                        or (size <= dy <= max(size, other_size) * 3 and dx <= tolerance + dy * 0.05)):
                    return True
            candidates.append((*center, size))
    return False
