from pathlib import Path

import cv2
import numpy as np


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
