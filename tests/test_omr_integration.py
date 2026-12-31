import io
from pathlib import Path

import cv2
import numpy as np
import pymupdf
import pytest
from streamlit.delta_generator import DeltaGenerator
from streamlit.testing.v1 import AppTest

from conftest import EXPECTED_LAYOUTS, FIXTURES, FIXTURE_FILES, fixture_name, load_fixture_images
from omr import main


@pytest.mark.parametrize("path", FIXTURE_FILES, ids=fixture_name)
def test_all_fixture_images_produce_omr_results(path):
    name = fixture_name(path)
    expected_layout = EXPECTED_LAYOUTS.get(name)
    for image in load_fixture_images(path):
        if image.shape[0] != main.const.OMR_IMAGE_PROCESSING_WIDTH:
            height, width = image.shape[:2]
            target_height = main.const.OMR_IMAGE_PROCESSING_WIDTH
            image = cv2.resize(image, (int(width * target_height / height), target_height))

        estimated = main.estimate_frame_dimensions(image)
        if estimated is not None and expected_layout is not None:
            assert estimated == expected_layout

        config = {"threshold": 0, "mark_small_lim": 0.4,
                  "is_double_mark": True, "dim_list": expected_layout}
        main.do_omr.clear()
        results, preview = main.do_omr(image, config)
        assert preview.shape == image.shape
        assert np.any(np.all(preview == (0, 255, 0), axis=2))
        assert expected_layout is not None, f"期待するマーク数を追加してください: {name}"
        assert results is not None
        assert [len(row) for row in results] == [rows for rows, _ in expected_layout]
        main.do_omr.clear()


def test_layout_defaults_and_manual_correction_in_sidebar(monkeypatch):
    class Upload(io.BytesIO):
        name = "answer_sheet_scan_02.pdf"
        file_id = "first"

    upload = Upload((FIXTURES / "answer_sheet_scan_02.pdf").read_bytes())
    monkeypatch.setattr(DeltaGenerator, "file_uploader", lambda *args, **kwargs: upload)
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "src/app.py"),
                            default_timeout=30).run()
    assert not app.exception
    assert app.text_input[0].value == "(4x10), (19x10), (16x10)"
    assert "初期値は画像から推測されます" in app.text_input[0].proto.help
    sidebar_elements = list(app.sidebar)
    caption = next(element for element in sidebar_elements
                   if element.type == "caption" and "画像から推測した値" in element.value)
    assert sidebar_elements.index(caption) > sidebar_elements.index(app.text_input[0])
    assert caption.value.startswith("ℹ️")

    app.text_input[0].set_value("(4x10), (18x10), (16x10)").run()
    assert not app.exception
    assert app.text_input[0].value == "(4x10), (18x10), (16x10)"

    upload.file_id = "second"
    estimation_flags = []

    def fail_estimation(image, filter_non_mark_frames):
        estimation_flags.append(filter_non_mark_frames)
        return None

    monkeypatch.setattr(main, "estimate_frame_dimensions", fail_estimation)
    app.run()
    assert not app.exception
    assert app.text_input[0].value == ""
    assert any("自動推測できませんでした" in warning.value for warning in app.warning)
    assert len(app.get("image")) == 1
    assert not app.dataframe
    assert app.button[0].disabled

    app.text_input[0].set_value("(0x10)").run()
    assert len(app.get("image")) == 1
    assert not app.dataframe
    assert app.button[0].disabled

    app.text_input[0].set_value("(4x10), (19x10), (16x10)").run()
    assert not app.exception
    assert len(app.dataframe) == 1
    assert not app.button[0].disabled

    app.text_input[0].set_value("(4x10)").run()
    assert len(app.get("image")) == 1
    assert not app.dataframe
    assert any("不足しています" in error.value for error in app.error)

    filter_checkbox = next(checkbox for checkbox in app.checkbox
                           if checkbox.label == "マーク記号のない枠を除外")
    filter_checkbox.uncheck().run()
    assert not app.exception
    assert estimation_flags == [True, False]


def test_preview_is_available_when_no_frames_are_detected(monkeypatch):
    monkeypatch.setattr(main, "correct_tilt", lambda image: image.copy())
    monkeypatch.setattr(main, "find_frames", lambda image, filter_non_mark_frames: [])
    image = np.full((100, 100, 3), 255, dtype=np.uint8)
    config = {"threshold": 0, "mark_small_lim": 0.4,
              "is_double_mark": True, "dim_list": None}

    main.do_omr.clear()
    result, preview = main.do_omr(image, config)
    assert result is None
    assert preview.shape == image.shape
    main.do_omr.clear()


def test_decoding_and_preview_use_perspective_corrected_coordinates(monkeypatch):
    frame = np.array([[30, 20], [130, 20], [190, 120], [90, 120]], dtype=np.int32)
    mark = np.array([[[64, 49]], [[66, 49]], [[66, 51]], [[64, 51]]], dtype=np.int32)
    frame_image = np.full((100, 100, 3), 255, dtype=np.uint8)
    monkeypatch.setattr(main, "correct_tilt", lambda image: image.copy())
    monkeypatch.setattr(main, "find_frames", lambda image, filter_non_mark_frames: [frame])
    monkeypatch.setattr(main, "find_marks", lambda *args: ([mark], frame_image))
    config = {"threshold": 0, "mark_small_lim": 0.4,
              "is_double_mark": True, "dim_list": [(1, 2)]}

    main.do_omr.clear()
    result, preview = main.do_omr(np.full((200, 240, 3), 255, dtype=np.uint8), config)
    assert result == [["2"]]
    transform = cv2.getPerspectiveTransform(
        np.float32([[0, 0], [99, 0], [99, 99], [0, 99]]), frame.astype(np.float32))
    x, y = cv2.perspectiveTransform(np.float32([[[65, 50]]]), transform)[0, 0].round().astype(int)
    assert np.any(np.all(preview[y - 3:y + 4, x - 3:x + 4] == (0, 0, 255), axis=2))
    main.do_omr.clear()


def test_markerless_pdf_decodes_marks_inside_trimmed_frames():
    with pymupdf.open(FIXTURES / "answer_sheet_scan_no_aruco.pdf") as document:
        image = main.get_image_from_pdf(document, 1)

    dimensions = main.estimate_frame_dimensions(image)
    assert dimensions == [(4, 10), (30, 10), (30, 10)]
    config = {"threshold": 0, "mark_small_lim": 0.4,
              "is_double_mark": True, "dim_list": dimensions}
    results, _ = main.do_omr(image, config)

    assert results[0] == ["5", "9", "0", "1"]
    assert results[1] == ["15", "2", "6", "3", "8", "3", "7"] + [""] * 23
    assert results[2] == [
        "1", "2", "3", "4", "5", "6", "7", "8", "9", "0",
        "1", "2", "3", "4", "5", "67", "8", "9", "0", "1",
        "2", "3", "4", "5", "6", "7", "8", "90", "12", "24",
    ]


def test_markerless_pdf_shows_estimated_layout_in_sidebar(monkeypatch):
    class Upload(io.BytesIO):
        name = "answer_sheet_scan_no_aruco.pdf"
        file_id = "markerless"

    upload = Upload((FIXTURES / Upload.name).read_bytes())
    monkeypatch.setattr(DeltaGenerator, "file_uploader", lambda *args, **kwargs: upload)
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "src/app.py"),
                            default_timeout=30).run()

    assert not app.exception
    assert app.text_input[0].value == "(4x10), (30x10), (30x10)"
    assert app.dataframe[0].value.iloc[2, 18] == "0"
    assert app.dataframe[0].value.iloc[2, 19] == "1"


def test_answer_sheet_pdf_is_decoded_to_expected_marks():
    # 実PDFからの画像化、解答枠・マーク検出、読み取り結果の変換を一連で検証する。
    with pymupdf.open(FIXTURES / "answer_sheet_scan_02.pdf") as document:
        image = main.get_image_from_pdf(document, 1)

    assert main.estimate_frame_dimensions(image) == [(4, 10), (19, 10), (16, 10)]

    config = {
        # 0 は大津の方法による自動二値化を指定する。
        "threshold": 0,
        "mark_small_lim": 0.4,
        "dim_list": main.estimate_frame_dimensions(image),
        "is_double_mark": True,
    }

    results, annotated = main.do_omr(image, config)
    preview_config = {**config, "dim_list": None}
    preview_results, preview = main.do_omr(image, preview_config)
    assert preview_results is None
    np.testing.assert_array_equal(preview, annotated)

    assert results == [
        ["5", "9", "0", "1"],
        [
            "4", "4", "4", "4", "5", "5", "3", "2", "3", "2",
            "2", "5", "4", "1", "3", "3", "1", "1", "4",
        ],
        [
            "2", "4", "5", "3", "2", "5", "2", "1",
            "3", "1", "4", "5", "3", "3", "3", "2",
        ],
    ]

    dataframe = main.create_results_dataframe(results)
    assert dataframe.shape == (3, 19)
    assert dataframe.index.tolist() == [1, 2, 3]
    assert dataframe.columns.tolist() == list(range(1, 20))
    assert dataframe.iloc[0, 4:].eq("").all()
    assert dataframe.iloc[2, 16:].eq("").all()
