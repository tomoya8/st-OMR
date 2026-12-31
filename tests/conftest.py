import mimetypes
from pathlib import Path

import cv2
import numpy as np
import pymupdf


FIXTURES = Path(__file__).parent / "fixtures"


def find_fixture_files(directory):
    return tuple(sorted(
        path for path in directory.rglob("*")
        if path.is_file() and (
            path.suffix.lower() == ".pdf"
            or (mimetypes.guess_type(path.name)[0] or "").startswith("image/")
        )
    ))


FIXTURE_FILES = find_fixture_files(FIXTURES)
RESULTS = Path(__file__).resolve().parent.parent / "test-results" / "aruco"
FRAME_RESULTS = RESULTS.parent / "frames"
OMR_RESULTS = RESULTS.parent / "omr"
YAMABUKI = (27, 177, 255)
EXPECTED_MARKERS = {
    "answer_sheet_scan.jpg": {1, 2, 3, 4, 5, 6},
    "answer_sheet_scan.pdf": {1, 2, 3, 4, 5, 6},
    "answer_sheet_scan_02.pdf": {1, 2, 3, 4, 5, 6},
    "answer_sheet_scan_no_aruco.pdf": set(),
    "answer_sheet_scan_skewed.pdf": {1, 2, 3, 4, 5, 6},
    "answer_sheet_scan_faint_multipage.pdf": {1, 2, 3, 4, 5, 6},
}
EXPECTED_LAYOUTS = {
    "answer_sheet_scan.jpg": [(4, 10), (19, 10), (16, 10)],
    "answer_sheet_scan.pdf": [(4, 10), (30, 10), (30, 10)],
    "answer_sheet_scan_02.pdf": [(4, 10), (19, 10), (16, 10)],
    "answer_sheet_scan_no_aruco.pdf": [(4, 10), (30, 10), (30, 10)],
    "answer_sheet_scan_skewed.pdf": [(4, 10), (30, 10), (30, 10)],
    "answer_sheet_scan_faint_multipage.pdf": [(4, 10), (19, 10), (16, 10)],
}


def fixture_name(path):
    return path.relative_to(FIXTURES).as_posix()


def load_fixture_images(path):
    if path.suffix.lower() == ".pdf":
        from omr import processing

        with pymupdf.open(path) as document:
            assert document.page_count > 0
            for page in range(1, document.page_count + 1):
                yield processing.get_image_from_pdf(document, page)
    else:
        image = cv2.imread(str(path))
        assert image is not None, f"画像を読み込めません: {path}"
        yield image


def add_image_page(document, image):
    encoded, buffer = cv2.imencode(".png", image)
    if not encoded:
        raise RuntimeError("結果画像をエンコードできません")
    height, width = image.shape[:2]
    page = document.new_page(width=width, height=height)
    page.insert_image(page.rect, stream=buffer.tobytes())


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
