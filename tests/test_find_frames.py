import cv2
import numpy as np
import pymupdf
import pytest

from conftest import (EXPECTED_LAYOUTS, FIXTURES, FIXTURE_FILES, FRAME_RESULTS,
                      add_image_page, fixture_name, load_fixture_images)
from omr import const, frame_detection, layout, processing


def horizontal_line_angle(image, low, high, min_length):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    margin_y, margin_x = round(height * 0.115), round(width * 0.115)
    gray = gray[margin_y:-margin_y, margin_x:-margin_x]
    lines = cv2.HoughLinesP(
        cv2.Canny(gray, low, high), 1, np.pi / 1800, 60,
        minLineLength=min_length, maxLineGap=20)
    assert lines is not None
    angles = []
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        angle = (np.degrees(np.arctan2(y2 - y1, x2 - x1)) + 90) % 180 - 90
        if abs(angle) < 10:
            angles.append(angle)
    assert angles
    return float(np.median(angles))


def draw_frames(image, frames):
    annotated = image.copy()
    cv2.drawContours(annotated, frames, -1, (0, 255, 0), 2)
    return annotated


@pytest.mark.parametrize("path", FIXTURE_FILES, ids=fixture_name)
def test_fixture_frame_detection(path):
    name = fixture_name(path)
    output_path = FRAME_RESULTS / f"{name}.pdf"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    detections = []
    with pymupdf.open() as document:
        for image in load_fixture_images(path):
            height, width = image.shape[:2]
            if height != const.OMR_IMAGE_PROCESSING_WIDTH:
                target_height = const.OMR_IMAGE_PROCESSING_WIDTH
                image = cv2.resize(image, (int(width * target_height / height), target_height))
            image = frame_detection.correct_tilt(image)
            frames = frame_detection.find_frames(image)
            add_image_page(document, draw_frames(image, frames))
            detections.append(frames)
        document.save(output_path, deflate=True)

    for page, frames in enumerate(detections, start=1):
        assert len(frames) == len(EXPECTED_LAYOUTS[name]), f"{name}: page {page}"
        assert all(frame.shape == (4, 2) for frame in frames), f"{name}: page {page}"


def test_draw_frames_does_not_modify_original():
    image = np.full((100, 100, 3), 255, dtype=np.uint8)
    frame = np.array([[10, 10], [90, 10], [90, 90], [10, 90]])

    annotated = draw_frames(image, [frame])

    assert np.all(image == 255)
    assert np.all(annotated[10, 50] == (0, 255, 0))


@pytest.mark.parametrize("background,line", [(255, 0), (255, 220), (190, 150), (245, 235)])
@pytest.mark.parametrize("angle", [-5, 5])
def test_correct_tilt_with_varied_contrast(background, line, angle):
    image = np.full((700, 900, 3), background, dtype=np.uint8)
    cv2.rectangle(image, (150, 100), (750, 600), (line, line, line), 4)
    image = cv2.warpAffine(
        image, cv2.getRotationMatrix2D((450, 350), angle, 1), (900, 700),
        borderValue=(background, background, background))

    assert frame_detection.find_frames_orig(image)
    corrected = frame_detection.correct_tilt(image)
    assert abs(horizontal_line_angle(corrected, 3, 10, 200)) < 0.6


def test_correct_tilt_preserves_blank_image():
    image = np.full((200, 300, 3), 255, dtype=np.uint8)
    assert not frame_detection.find_frames_orig(image)
    np.testing.assert_array_equal(frame_detection.correct_tilt(image), image)


@pytest.mark.parametrize("page", [1, 2, 3])
@pytest.mark.parametrize("reduced_contrast", [False, True])
def test_correct_tilt_for_all_marksheet_pages(page, reduced_contrast):
    with pymupdf.open(FIXTURES / "answer_sheet_scan_skewed.pdf") as document:
        image = processing.get_image_from_pdf(document, page)
    if reduced_contrast:
        image = cv2.convertScaleAbs(image, alpha=0.6, beta=50)

    assert abs(horizontal_line_angle(image, 30, 90, 200)) > 0.7
    corrected = frame_detection.correct_tilt(image)
    assert abs(horizontal_line_angle(corrected, 30, 90, 200)) < 1.0


def test_find_frames_uses_marker_pairs():
    # マーカー ID 1～6 のペアから、解答枠の3つの領域を検出できることを検証する。
    with pymupdf.open(FIXTURES / "answer_sheet_scan_02.pdf") as document:
        image = processing.get_image_from_pdf(document, 1)

    frames = frame_detection.find_frames(image)

    assert len(frames) == 3
    expected_bounds = [
        (165, 222, 620, 423),
        (168, 676, 622, 1638),
        (710, 676, 1167, 1486),
    ]
    for frame, expected in zip(frames, expected_bounds):
        x1, y1 = frame.min(axis=0)
        x2, y2 = frame.max(axis=0)
        np.testing.assert_allclose([x1, y1, x2, y2], expected, atol=8)


def test_find_frames_rejects_incomplete_marker_pair(monkeypatch):
    marker_corners = [
        np.array([[[10, 10], [20, 10], [20, 20], [10, 20]]], dtype=np.float32),
        np.array([[[80, 80], [90, 80], [90, 90], [80, 90]]], dtype=np.float32),
        np.array([[[30, 30], [40, 30], [40, 40], [30, 40]]], dtype=np.float32),
    ]
    marker_ids = np.array([[1], [2], [3]], dtype=np.int32)
    errors = []
    monkeypatch.setattr(frame_detection, "detect_aruco_markers",
                        lambda image: (marker_corners, marker_ids))
    monkeypatch.setattr(frame_detection.st, "error",
                        lambda message, **kwargs: errors.append(message))
    monkeypatch.setattr(
        frame_detection, "find_frames_orig",
        lambda *args, **kwargs: pytest.fail("incomplete marker pairs must stop detection"),
    )

    frames = frame_detection.find_frames(np.full((100, 100, 3), 255, dtype=np.uint8))

    assert frames == []
    assert len(errors) == 1
    assert "マーカーID 4 が検出されませんでした" in errors[0]


@pytest.mark.parametrize("ids,offset", [([1, 1], 40), ([1, 2], 0)])
def test_find_frames_rejects_conflicting_markers(monkeypatch, ids, offset):
    marker = np.array([[[10, 10], [20, 10], [20, 20], [10, 20]]], dtype=np.float32)
    corners = [marker, marker + [offset, 0]]
    errors = []
    monkeypatch.setattr(frame_detection, "detect_aruco_markers",
                        lambda image: (corners, np.array(ids).reshape(-1, 1)))
    monkeypatch.setattr(frame_detection.st, "error",
                        lambda message, **kwargs: errors.append(message))

    assert frame_detection.find_frames(np.full((100, 100, 3), 255, dtype=np.uint8)) == []
    assert len(errors) == 1
    assert "重複または競合" in errors[0]


def test_find_frames_sorts_overlapping_frames_left_to_right(monkeypatch):
    def rectangle(x, y):
        return np.array([[x, y], [x + 40, y], [x + 40, y + 40], [x, y + 40]])

    left = rectangle(10, 10)
    right = rectangle(100, 9)
    lower = rectangle(10, 100)
    monkeypatch.setattr(
        frame_detection, "detect_aruco_markers",
        lambda image: ([], np.empty((0, 1), dtype=np.int32)),
    )
    monkeypatch.setattr(
        frame_detection, "find_frames_orig",
        lambda image, include_nested: [right, lower, left],
    )
    monkeypatch.setattr(frame_detection, "contains_mark_symbols", lambda image, frame: False)

    frames = frame_detection.find_frames(
        np.full((160, 160, 3), 255, dtype=np.uint8), filter_non_mark_frames=False)

    assert [int(frame[:, 0].min()) for frame in frames] == [10, 100, 10]
    assert [int(frame[:, 1].min()) for frame in frames] == [10, 9, 100]


def test_find_frames_reuses_mark_symbol_result_for_untrimmed_frame(monkeypatch):
    frame = np.array([[10, 10], [90, 10], [90, 90], [10, 90]], dtype=np.int32)
    calls = []
    monkeypatch.setattr(
        frame_detection, "detect_aruco_markers",
        lambda image: ([], np.empty((0, 1), dtype=np.int32)),
    )
    monkeypatch.setattr(frame_detection, "find_frames_orig",
                        lambda image, include_nested: [frame])
    monkeypatch.setattr(
        frame_detection, "contains_mark_symbols",
        lambda image, candidate: calls.append(candidate) or True,
    )
    monkeypatch.setattr(frame_detection, "trim_question_number_column",
                        lambda image, candidate: candidate)

    frames = frame_detection.find_frames(np.full((100, 100, 3), 255, dtype=np.uint8))

    assert len(frames) == 1
    assert len(calls) == 1


def test_find_frames_without_markers_excludes_name_box():
    with pymupdf.open(FIXTURES / "answer_sheet_scan_no_aruco.pdf") as document:
        image = frame_detection.correct_tilt(processing.get_image_from_pdf(document, 1))

    candidates = frame_detection.find_frames(image, filter_non_mark_frames=False)
    frames = frame_detection.find_frames(image)
    assert len(candidates) == 4
    assert len(frames) == 3
    assert all(not np.array_equal(frame, candidates[1]) for frame in frames)
    expected_bounds = [
        (166, 204, 622, 367),
        (162, 564, 621, 1743),
        (749, 565, 1207, 1745),
    ]
    for frame, expected in zip(frames, expected_bounds):
        x1, y1 = frame.min(axis=0)
        x2, y2 = frame.max(axis=0)
        np.testing.assert_allclose([x1, y1, x2, y2], expected, atol=8)


def test_trim_number_column_preserves_frames_without_a_label_separator():
    image = np.full((220, 300, 3), 255, dtype=np.uint8)
    frame = np.array([[10, 10], [290, 10], [290, 210], [10, 210]])
    cv2.rectangle(image, (10, 10), (290, 210), (0, 0, 0), 2)
    for y in (50, 100, 150):
        cv2.circle(image, (40, y), 10, (0, 0, 0), 1)
        cv2.circle(image, (100, y), 10, (0, 0, 0), 1)

    np.testing.assert_array_equal(
        frame_detection.trim_question_number_column(image, frame), frame)

    cv2.line(image, (70, 10), (70, 210), (0, 0, 0), 2)
    np.testing.assert_array_equal(
        frame_detection.trim_question_number_column(image, frame), frame)


def test_mark_symbol_detection_keeps_blank_and_filled_marks():
    image = np.full((160, 400, 3), 255, dtype=np.uint8)
    frame = np.array([[0, 0], [399, 0], [399, 159], [0, 159]])
    cv2.putText(image, "Name: Alice", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    assert not frame_detection.contains_mark_symbols(image, frame)
    assert not frame_detection.contains_mark_symbols(image, frame, allow_faint=True)

    image[:] = 255
    cv2.circle(image, (100, 80), 10, (180, 180, 180), 1)
    cv2.circle(image, (150, 80), 10, (0, 0, 0), -1)
    assert frame_detection.contains_mark_symbols(image, frame)

    image[:] = 255
    cv2.circle(image, (200, 80), 10, (180, 180, 180), 1)
    square = np.array([[150, 30], [249, 30], [249, 129], [150, 129]])
    assert frame_detection.contains_mark_symbols(image, square)


def test_faint_mark_symbol_detection():
    image = np.full((160, 400, 3), 255, dtype=np.uint8)
    frame = np.array([[0, 0], [399, 0], [399, 159], [0, 159]])
    for x in (100, 150):
        cv2.circle(image, (x, 80), 10, (240, 240, 240), 2)

    assert not frame_detection.contains_mark_symbols(image, frame)
    assert frame_detection.contains_mark_symbols(image, frame, allow_faint=True)


def test_estimate_grid_count_requires_a_visible_period():
    assert layout.estimate_grid_count(np.zeros(100), 10) is None
    assert layout.estimate_grid_count(np.ones(100), 10) is None
    isolated_mark = np.zeros(100)
    isolated_mark[45:55] = 1
    assert layout.estimate_grid_count(isolated_mark, 10) is None
    assert layout.estimate_projection_centers(np.zeros(100), 10) is None
    assert layout.estimate_projection_centers(isolated_mark, 10) is None


def test_row_estimation_does_not_count_an_empty_ruled_grid():
    ink = np.zeros((160, 400), dtype=np.float32)
    for y in (5, 40, 80, 120, 155):
        cv2.line(ink, (5, y), (395, y), 1, 2)
    for x in range(20, 400, 40):
        cv2.line(ink, (x, 5), (x, 155), 1, 1)

    assert layout.estimate_rows_without_horizontal_lines(ink) is None


def test_estimate_frame_dimensions_rejects_empty_frame(monkeypatch):
    frame = np.array([[0, 0], [99, 0], [99, 99], [0, 99]])
    monkeypatch.setattr(processing, "correct_tilt", lambda image: image)
    monkeypatch.setattr(processing, "find_frames", lambda image, filter_non_mark_frames: [frame])

    image = np.full((100, 100, 3), 255, dtype=np.uint8)
    processing.estimate_frame_dimensions.clear()
    assert processing.estimate_frame_dimensions(image) is None
    processing.estimate_frame_dimensions.clear()


def test_estimate_frame_dimensions_rejects_faint_empty_grid(monkeypatch):
    frame = np.array([[0, 0], [499, 0], [499, 299], [0, 299]])
    monkeypatch.setattr(processing, "correct_tilt", lambda image: image)
    monkeypatch.setattr(processing, "find_frames", lambda image, filter_non_mark_frames: [frame])
    image = np.full((300, 500, 3), 255, dtype=np.uint8)
    for x in range(0, 500, 50):
        cv2.line(image, (x, 0), (x, 299), (245, 245, 245), 2)
    for y in range(0, 300, 75):
        cv2.line(image, (0, y), (499, y), (245, 245, 245), 2)

    processing.estimate_frame_dimensions.clear()
    assert processing.estimate_frame_dimensions(image) is None
    processing.estimate_frame_dimensions.clear()
