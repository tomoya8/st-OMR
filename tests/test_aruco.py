from pathlib import Path

import cv2
import numpy as np
import pymupdf
import pytest

from omr import main


FIXTURES = Path(__file__).parent / "fixtures"
RESULTS = Path(__file__).resolve().parent.parent / "test-results" / "aruco"
YAMABUKI = (27, 177, 255)
EXPECTED_MARKERS = {
    "answer_sheet_scan.jpg": {1, 2, 3, 4, 5, 6},
    "answer_sheet_scan.pdf": {1, 2, 3, 4, 5, 6},
    "answer_sheet_scan_02.pdf": {1, 2, 3, 4, 5, 6},
}


def draw_marker_ids(image, corners, ids):
    annotated = image.copy()
    if not len(ids):
        return annotated

    cv2.aruco.drawDetectedMarkers(annotated, corners)
    for marker, marker_id in zip(corners, ids.flatten()):
        points = marker[0]
        center = points.mean(axis=0)
        width = np.linalg.norm(points[1] - points[0])
        scale = max(0.45, min(1.2, width / 120))
        label = f"ID={marker_id}"
        (text_width, text_height), _ = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, scale, 2
        )
        origin = (int(center[0] - text_width / 2), int(center[1] + text_height / 2))
        cv2.putText(annotated, label, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(annotated, label, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, YAMABUKI, 2, cv2.LINE_AA)
    return annotated


def test_all_fixture_files_have_expected_markers():
    assert {path.name for path in FIXTURES.iterdir() if path.is_file()} == set(EXPECTED_MARKERS)


@pytest.mark.parametrize("filename, expected_ids", EXPECTED_MARKERS.items())
def test_aruco_marker_detection(filename, expected_ids):
    path = FIXTURES / filename
    if path.suffix == ".pdf":
        with pymupdf.open(path) as document:
            assert document.page_count == 1
            input_image = main.get_image_from_pdf(document, 1)
    else:
        input_image = cv2.imread(str(path))
        assert input_image is not None

    marker_corners, marker_ids = main.detect_aruco_markers(input_image)

    annotated = draw_marker_ids(input_image, marker_corners, marker_ids)
    RESULTS.mkdir(parents=True, exist_ok=True)
    output_path = RESULTS / f"{filename}.png"
    assert cv2.imwrite(str(output_path), annotated), f"画像を保存できません: {output_path}"

    assert set(marker_ids.flatten().tolist()) == expected_ids
    assert len(marker_ids) == len(expected_ids)
    assert all(corner.shape == (1, 4, 2) for corner in marker_corners)
    if filename == "answer_sheet_scan_02.pdf":
        centers = {
            int(marker_id): corners[0].mean(axis=0)
            for marker_id, corners in zip(marker_ids.flatten(), marker_corners)
        }
        np.testing.assert_allclose(centers[1], [126, 183], atol=4)
        np.testing.assert_allclose(centers[6], [1205, 1524], atol=4)


def test_marker_id_is_drawn_in_yamabuki():
    image = np.full((100, 100, 3), 255, dtype=np.uint8)
    corners = [np.array([[[10, 10], [90, 10], [90, 90], [10, 90]]], dtype=np.float32)]
    ids = np.array([[2]], dtype=np.int32)

    annotated = draw_marker_ids(image, corners, ids)

    assert np.any(np.all(annotated == YAMABUKI, axis=2))
    assert np.all(image == 255)


def test_distinct_markers_with_same_id_are_not_merged():
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_250)
    marker = cv2.aruco.generateImageMarker(dictionary, 1, 80)
    image = np.full((250, 500, 3), 255, dtype=np.uint8)
    image[70:150, 60:140] = cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR)
    image[70:150, 300:380] = cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR)

    corners, ids = main.detect_aruco_markers(image)

    assert ids.flatten().tolist() == [1, 1]
    assert len(corners) == 2


def test_no_markers():
    image = np.full((100, 100, 3), 255, dtype=np.uint8)

    corners, ids = main.detect_aruco_markers(image)

    assert corners == []
    assert ids.shape == (0, 1)


@pytest.mark.parametrize(
    "shape, expected_shape",
    [((1600, 300), (1000, 188)), ((300, 1600), (188, 1000)), ((500, 250), (500, 250))],
)
def test_detection_uses_one_image_with_max_dimension_1000(monkeypatch, shape, expected_shape):
    seen_shapes = []
    detector_class = cv2.aruco.ArucoDetector

    class RecordingDetector:
        def __init__(self, *args):
            self.detector = detector_class(*args)

        def detectMarkers(self, image):
            seen_shapes.append(image.shape)
            return self.detector.detectMarkers(image)

    monkeypatch.setattr(cv2.aruco, "ArucoDetector", RecordingDetector)
    image = np.full((*shape, 3), 255, dtype=np.uint8)

    main.detect_aruco_markers(image)

    assert seen_shapes == [expected_shape]


def test_find_frames_uses_marker_pairs():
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
