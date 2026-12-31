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


def test_estimate_grid_count_requires_a_visible_period():
    assert main.estimate_grid_count(np.zeros(100), 10) is None
    assert main.estimate_grid_count(np.ones(100), 10) is None
    isolated_mark = np.zeros(100)
    isolated_mark[45:55] = 1
    assert main.estimate_grid_count(isolated_mark, 10) is None


def test_estimate_frame_dimensions_rejects_empty_frame(monkeypatch):
    frame = np.array([[0, 0], [99, 0], [99, 99], [0, 99]])
    monkeypatch.setattr(main, "correct_tilt", lambda image: image)
    monkeypatch.setattr(main, "find_frames", lambda image: [frame])

    image = np.full((100, 100, 3), 255, dtype=np.uint8)
    main.estimate_frame_dimensions.clear()
    assert main.estimate_frame_dimensions(image) is None
    main.estimate_frame_dimensions.clear()
