import cv2
import numpy as np
import pymupdf
import pytest

from conftest import (EXPECTED_LAYOUTS, EXPECTED_MARKERS, FIXTURE_FILES, RESULTS, add_image_page,
                      draw_marker_ids, find_fixture_files, fixture_name, load_fixture_images)
from omr import frame_detection

def test_fixture_expectations_cover_all_images():
    assert FIXTURE_FILES
    names = {fixture_name(path) for path in FIXTURE_FILES}
    assert names == set(EXPECTED_MARKERS)
    assert names == set(EXPECTED_LAYOUTS)


def test_fixture_discovery_includes_nested_images_and_pdfs(tmp_path):
    nested = tmp_path / "nested"
    nested.mkdir()
    files = [tmp_path / "sheet.JPG", nested / "sheet.png", nested / "sheet.pdf"]
    for path in files:
        path.touch()
    (tmp_path / "notes.txt").touch()

    assert set(find_fixture_files(tmp_path)) == set(files)


def test_fixture_loader_reads_all_pdf_pages(tmp_path):
    path = tmp_path / "sheets.pdf"
    with pymupdf.open() as document:
        document.new_page()
        page = document.new_page()
        page.draw_rect(pymupdf.Rect(100, 100, 300, 300), fill=(0, 0, 0))
        document.save(path)

    images = list(load_fixture_images(path))
    assert len(images) == 2
    assert images[0].shape == images[1].shape
    assert not np.array_equal(images[0], images[1])


@pytest.mark.parametrize("path", FIXTURE_FILES, ids=fixture_name)
def test_aruco_marker_detection(path):
    # 各画像・PDFで想定どおりの ArUco マーカーが検出されることを検証する。
    name = fixture_name(path)
    output_path = RESULTS / f"{name}.pdf"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    detections = []
    with pymupdf.open() as document:
        for input_image in load_fixture_images(path):
            marker_corners, marker_ids = frame_detection.detect_aruco_markers(input_image)
            add_image_page(document, draw_marker_ids(input_image, marker_corners, marker_ids))
            detections.append((marker_corners, marker_ids))
        document.save(output_path, deflate=True)

    for page, (marker_corners, marker_ids) in enumerate(detections, start=1):
        assert name in EXPECTED_MARKERS, f"期待するマーカーを追加してください: {name}"
        expected_ids = EXPECTED_MARKERS[name]
        assert set(marker_ids.flatten().tolist()) == expected_ids, f"{name}: page {page}"
        assert len(marker_ids) == len(expected_ids), f"{name}: page {page}"
        assert all(corner.shape == (1, 4, 2) for corner in marker_corners), f"{name}: page {page}"
        if name == "answer_sheet_scan_02.pdf" and page == 1:
            centers = {
                int(marker_id): corners[0].mean(axis=0)
                for marker_id, corners in zip(marker_ids.flatten(), marker_corners)
            }
            np.testing.assert_allclose(centers[1], [126, 183], atol=4)
            np.testing.assert_allclose(centers[6], [1205, 1524], atol=4)


def test_distinct_markers_with_same_id_are_not_merged():
    # 同じ ID のマーカーが2つある場合も、別々に検出されることを検証する。
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_250)
    marker = cv2.aruco.generateImageMarker(dictionary, 1, 80)
    image = np.full((250, 500, 3), 255, dtype=np.uint8)
    image[70:150, 60:140] = cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR)
    image[70:150, 300:380] = cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR)

    corners, ids = frame_detection.detect_aruco_markers(image)

    assert ids.flatten().tolist() == [1, 1]
    assert len(corners) == 2


def test_retry_adds_missing_markers_without_replacing_originals(monkeypatch):
    def marker(x):
        return np.array([[[x, 10], [x + 10, 10], [x + 10, 20], [x, 20]]],
                        dtype=np.float32)

    original = [marker(10), marker(40)]
    calls = []

    class Detector:
        def __init__(self, *args):
            pass

        def detectMarkers(self, image):
            calls.append(image)
            if len(calls) == 1:
                return original, np.array([[3], [4]]), []
            return [marker(11), marker(41), marker(70), marker(100)], \
                np.array([[3], [4], [5], [6]]), []

    monkeypatch.setattr(cv2.aruco, "ArucoDetector", Detector)
    corners, ids = frame_detection.detect_aruco_markers(
        np.full((150, 150, 3), 255, dtype=np.uint8))

    assert ids.flatten().tolist() == [3, 4, 5, 6]
    np.testing.assert_array_equal(corners[0], original[0])
    assert len(calls) == 2


def test_retry_preserves_conflicting_detections(monkeypatch):
    marker = np.array([[[10, 10], [20, 10], [20, 20], [10, 20]]], dtype=np.float32)
    calls = []

    class Detector:
        def __init__(self, *args):
            pass

        def detectMarkers(self, image):
            calls.append(image)
            marker_id = 1 if len(calls) == 1 else 2
            return [marker.copy()], np.array([[marker_id]]), []

    monkeypatch.setattr(cv2.aruco, "ArucoDetector", Detector)
    corners, ids = frame_detection.detect_aruco_markers(
        np.full((100, 100, 3), 255, dtype=np.uint8))

    assert ids.flatten().tolist() == [1, 2]
    assert len(corners) == 2


def test_complete_detection_does_not_retry(monkeypatch):
    marker = np.array([[[10, 10], [20, 10], [20, 20], [10, 20]]], dtype=np.float32)
    calls = []

    class Detector:
        def __init__(self, *args):
            pass

        def detectMarkers(self, image):
            calls.append(image)
            return [marker.copy() for _ in range(6)], np.arange(1, 7).reshape(-1, 1), []

    monkeypatch.setattr(cv2.aruco, "ArucoDetector", Detector)
    _, ids = frame_detection.detect_aruco_markers(np.full((100, 100, 3), 255, dtype=np.uint8))

    assert ids.flatten().tolist() == [1, 2, 3, 4, 5, 6]
    assert len(calls) == 1


def test_no_markers():
    # マーカーがない白画像では、空のコーナーと形状 (0, 1) の ID 配列を返すことを検証する。
    image = np.full((100, 100, 3), 255, dtype=np.uint8)

    corners, ids = frame_detection.detect_aruco_markers(image)

    assert corners == []
    assert ids.shape == (0, 1)


@pytest.mark.parametrize(
    "shape, expected_shape",
    [((1600, 300), (1000, 188)), ((300, 1600), (188, 1000)), ((500, 250), (500, 250))],
)
def test_detection_uses_images_with_max_dimension_1000(monkeypatch, shape, expected_shape):
    # 検出前に画像が長辺1000px以内へ縮小されることを検証する。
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

    frame_detection.detect_aruco_markers(image)

    assert seen_shapes == [expected_shape, expected_shape]
