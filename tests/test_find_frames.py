import cv2
import numpy as np
import pymupdf

from conftest import FIXTURES
from omr import main


def test_find_frames_uses_marker_pairs():
    # マーカー ID 1～6 のペアから、解答枠の3つの領域を検出できることを検証する。
    with pymupdf.open(FIXTURES / "answer_sheet_scan_02.pdf") as document:
        image = main.get_image_from_pdf(document, 1)

    frames = main.find_frames(image)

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


def test_find_frames_without_markers_excludes_name_box():
    with pymupdf.open(FIXTURES / "answer_sheet_scan_no_aruco.pdf") as document:
        image = main.correct_tilt(main.get_image_from_pdf(document, 1))

    candidates = main.find_frames(image, filter_non_mark_frames=False)
    frames = main.find_frames(image)
    assert len(candidates) == 4
    assert len(frames) == 3
    assert all(not np.array_equal(frame, candidates[1]) for frame in frames)
    expected_bounds = [
        (150, 209, 605, 375),
        (741, 555, 1221, 1742),
        (156, 567, 635, 1754),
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

    np.testing.assert_array_equal(main.trim_question_number_column(image, frame), frame)

    cv2.line(image, (70, 10), (70, 210), (0, 0, 0), 2)
    np.testing.assert_array_equal(main.trim_question_number_column(image, frame), frame)


def test_mark_symbol_detection_keeps_blank_and_filled_marks():
    image = np.full((160, 400, 3), 255, dtype=np.uint8)
    frame = np.array([[0, 0], [399, 0], [399, 159], [0, 159]])
    cv2.putText(image, "Name: Alice", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    assert not main.contains_mark_symbols(image, frame)

    image[:] = 255
    cv2.circle(image, (100, 80), 10, (180, 180, 180), 1)
    cv2.circle(image, (150, 80), 10, (0, 0, 0), -1)
    assert main.contains_mark_symbols(image, frame)

    image[:] = 255
    cv2.circle(image, (200, 80), 10, (180, 180, 180), 1)
    square = np.array([[150, 30], [249, 30], [249, 129], [150, 129]])
    assert main.contains_mark_symbols(image, square)


def test_estimate_grid_count_requires_a_visible_period():
    assert main.estimate_grid_count(np.zeros(100), 10) is None
    assert main.estimate_grid_count(np.ones(100), 10) is None
    isolated_mark = np.zeros(100)
    isolated_mark[45:55] = 1
    assert main.estimate_grid_count(isolated_mark, 10) is None
    assert main.estimate_projection_centers(np.zeros(100), 10) is None
    assert main.estimate_projection_centers(isolated_mark, 10) is None


def test_estimate_frame_dimensions_rejects_empty_frame(monkeypatch):
    frame = np.array([[0, 0], [99, 0], [99, 99], [0, 99]])
    monkeypatch.setattr(main, "correct_tilt", lambda image: image)
    monkeypatch.setattr(main, "find_frames", lambda image, filter_non_mark_frames: [frame])

    image = np.full((100, 100, 3), 255, dtype=np.uint8)
    main.estimate_frame_dimensions.clear()
    assert main.estimate_frame_dimensions(image) is None
    main.estimate_frame_dimensions.clear()
