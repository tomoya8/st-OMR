import io
from pathlib import Path

import cv2
import numpy as np
import pymupdf
import pytest
from streamlit.delta_generator import DeltaGenerator
from streamlit.testing.v1 import AppTest

from conftest import (EXPECTED_LAYOUTS, FIXTURES, FIXTURE_FILES, OMR_RESULTS, add_image_page,
                      fixture_name, load_fixture_images)
from omr import const, frame_detection, main, processing


@pytest.mark.parametrize("path", FIXTURE_FILES, ids=fixture_name)
def test_all_fixture_images_produce_omr_results(path):
    name = fixture_name(path)
    expected_layout = EXPECTED_LAYOUTS.get(name)
    assert expected_layout is not None, f"期待するマーク数を追加してください: {name}"
    output_path = OMR_RESULTS / f"{name}.pdf"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    detections = []
    with pymupdf.open() as document:
        for image in load_fixture_images(path):
            if image.shape[0] != const.OMR_IMAGE_PROCESSING_WIDTH:
                height, width = image.shape[:2]
                target_height = const.OMR_IMAGE_PROCESSING_WIDTH
                image = cv2.resize(image, (int(width * target_height / height), target_height))

            estimated = processing.estimate_frame_dimensions(image)
            config = {"threshold": 0, "mark_small_lim": 0.4,
                      "is_double_mark": True, "dim_list": estimated}
            processing.do_omr.clear()
            results, preview = processing.do_omr(image, config)
            processing.do_omr.clear()
            add_image_page(document, preview)
            detections.append((estimated, results, preview.shape == image.shape,
                               np.any(np.all(preview == (0, 255, 0), axis=2))))
        document.save(output_path, deflate=True)

    for page, (estimated, results, matching_shape, has_frame) in enumerate(detections, start=1):
        assert estimated == expected_layout, f"{name}: page {page}"
        assert matching_shape, f"{name}: page {page}"
        assert has_frame, f"{name}: page {page}"
        assert results is not None
        assert [len(row) for row in results] == [rows for rows, _ in expected_layout], \
            f"{name}: page {page}"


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
    threshold_checkbox = next(checkbox for checkbox in app.checkbox
                             if checkbox.label == "画像2値化閾値の自動設定")
    assert "傾き補正用の閾値は別に自動推定" in threshold_checkbox.proto.help
    size_checkbox = next(checkbox for checkbox in app.checkbox
                         if checkbox.label == "小さいマークを自動で除外")
    assert "最大マーク輪郭の面積" in size_checkbox.proto.help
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
    assert any("一致しません" in error.value for error in app.error)

    filter_checkbox = next(checkbox for checkbox in app.checkbox
                           if checkbox.label == "マーク記号のない枠を除外")
    filter_checkbox.uncheck().run()
    assert not app.exception
    assert estimation_flags == [True, False]


def test_marksheet_layout_is_estimated_for_each_page_in_sidebar(monkeypatch):
    class Upload(io.BytesIO):
        name = "answer_sheet_scan_skewed.pdf"
        file_id = "marksheet"

    upload = Upload((FIXTURES / Upload.name).read_bytes())
    monkeypatch.setattr(DeltaGenerator, "file_uploader", lambda *args, **kwargs: upload)
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "src/app.py"),
                            default_timeout=30).run()

    for page in (1, 2, 3):
        if page > 1:
            page_slider = next(slider for slider in app.slider if slider.label.startswith("ページ選択"))
            page_slider.set_value(page).run()
        assert not app.exception
        assert app.text_input[0].value == "(4x10), (30x10), (30x10)"
        assert len(app.dataframe) == 1
        assert not any("自動推測できませんでした" in warning.value for warning in app.warning)


def test_faint_marksheet_layout_is_estimated_in_sidebar(monkeypatch):
    class Upload(io.BytesIO):
        name = "answer_sheet_scan_faint_multipage.pdf"
        file_id = "faint-marksheet"

    upload = Upload((FIXTURES / Upload.name).read_bytes())
    monkeypatch.setattr(DeltaGenerator, "file_uploader", lambda *args, **kwargs: upload)
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "src/app.py"),
                            default_timeout=30).run()

    for page in (1, 11, 21):
        if page > 1:
            page_slider = next(slider for slider in app.slider if slider.label.startswith("ページ選択"))
            page_slider.set_value(page).run()
        assert not app.exception
        assert app.text_input[0].value == "(4x10), (19x10), (16x10)"
        assert len(app.dataframe) == 1
        assert not any("自動推測できませんでした" in warning.value for warning in app.warning)


@pytest.mark.parametrize(
    "page,small_marks,expected_outputs",
    [
        (1, {6: "6", 7: "4", 8: "0", 9: "1", 10: "5", 13: "8"},
         {0: ({"3"}, {"3"}), 5: ({"2"}, {"2"}), 11: ({"3"}, {"3"}),
          12: ({"9"}, {"9"}), 14: ({"5"}, {"5"})}),
        # A faint mark on page 3 is detected differently across operating systems.
        (3, {9: "5", 13: "6"},
         {0: ({"2"}, {"2"}), 1: ({"12"}, {"12"}), 4: ({"57", "7"}, {"57"})}),
    ],
)
def test_marksheet_small_marks_respect_size_limit(page, small_marks, expected_outputs):
    with pymupdf.open(FIXTURES / "answer_sheet_scan_skewed.pdf") as document:
        image = processing.get_image_from_pdf(document, page)
    config = {"threshold": 0, "mark_small_lim": 0.4,
              "is_double_mark": True, "dim_list": [(4, 10), (30, 10), (30, 10)]}

    processing.do_omr.clear()
    filtered, _ = processing.do_omr(image, config)
    config["mark_small_lim"] = 0.0
    processing.do_omr.clear()
    unfiltered, _ = processing.do_omr(image, config)
    processing.do_omr.clear()

    for row, mark in small_marks.items():
        assert filtered[1][row] == ""
        assert unfiltered[1][row] == mark
    for row, (filtered_expected, unfiltered_expected) in expected_outputs.items():
        assert filtered[1][row] in filtered_expected
        assert unfiltered[1][row] in unfiltered_expected
    if page == 3:
        assert filtered[1][5] == "8"
        assert unfiltered[1][5] == "68"


def test_mark_threshold_does_not_change_tilt_edge_input(monkeypatch):
    with pymupdf.open(FIXTURES / "answer_sheet_scan_skewed.pdf") as document:
        image = processing.get_image_from_pdf(document, 1)
    edge_inputs, mark_thresholds = [], []
    auto_frame_edges = frame_detection.auto_frame_edges
    threshold_image = processing.threshold_image

    def capture_edges(gray):
        edge_inputs.append(gray.copy())
        return auto_frame_edges(gray)

    def capture_threshold(frame, threshold):
        mark_thresholds.append(threshold)
        return threshold_image(frame, threshold)

    monkeypatch.setattr(frame_detection, "auto_frame_edges", capture_edges)
    monkeypatch.setattr(processing, "threshold_image", capture_threshold)
    config = {"mark_small_lim": 0.4, "is_double_mark": True,
              "dim_list": [(4, 10), (30, 10), (30, 10)]}
    for threshold in (0, 150):
        processing.do_omr.clear()
        processing.find_marks.clear()
        processing.do_omr(image, {**config, "threshold": threshold})
    processing.do_omr.clear()
    processing.find_marks.clear()

    assert len(edge_inputs) == 2
    np.testing.assert_array_equal(edge_inputs[0], edge_inputs[1])
    assert mark_thresholds == [0, 0, 0, 150, 150, 150]


def test_preview_is_available_when_no_frames_are_detected(monkeypatch):
    monkeypatch.setattr(processing, "correct_tilt", lambda image: image.copy())
    monkeypatch.setattr(processing, "find_frames", lambda image, filter_non_mark_frames: [])
    image = np.full((100, 100, 3), 255, dtype=np.uint8)
    config = {"threshold": 0, "mark_small_lim": 0.4,
              "is_double_mark": True, "dim_list": None}

    processing.do_omr.clear()
    result, preview = processing.do_omr(image, config)
    assert result is None
    assert preview.shape == image.shape
    processing.do_omr.clear()


def test_do_omr_cache_is_separated_by_image_content(monkeypatch):
    monkeypatch.setattr(processing, "correct_tilt", lambda image: image.copy())
    monkeypatch.setattr(processing, "find_frames",
                        lambda image, filter_non_mark_frames: [])
    config = {"threshold": 0, "mark_small_lim": 0.4,
              "is_double_mark": True, "dim_list": None}

    processing.do_omr.clear()
    _, first_preview = processing.do_omr(
        np.full((100, 100, 3), 255, dtype=np.uint8), config)
    _, second_preview = processing.do_omr(
        np.full((100, 100, 3), 128, dtype=np.uint8), config)
    processing.do_omr.clear()

    assert not np.array_equal(first_preview, second_preview)


def test_pdf_page_image_cache_uses_pdf_contents_and_page(monkeypatch):
    pdf_bytes = (FIXTURES / "answer_sheet_scan_skewed.pdf").read_bytes()
    other_pdf_bytes = (FIXTURES / "answer_sheet_scan_02.pdf").read_bytes()
    rendered_pages = []
    render_pdf_page = processing._render_pdf_page

    def track_render(pdf_document, page):
        rendered_pages.append(page)
        return render_pdf_page(pdf_document, page)

    monkeypatch.setattr(processing, "_render_pdf_page", track_render)
    processing._get_cached_pdf_page.clear()

    first = processing.get_cached_image_from_pdf(pdf_bytes, 1)
    repeated = processing.get_cached_image_from_pdf(pdf_bytes, 1)
    next_page = processing.get_cached_image_from_pdf(pdf_bytes, 2)
    other_pdf_page = processing.get_cached_image_from_pdf(other_pdf_bytes, 1)
    processing._get_cached_pdf_page.clear()

    assert rendered_pages == [1, 2, 1]
    assert first.shape[0] == const.OMR_IMAGE_PROCESSING_WIDTH
    np.testing.assert_array_equal(first, repeated)
    assert not np.array_equal(first, next_page)
    assert not np.array_equal(first, other_pdf_page)


def test_do_pdf_omr_builds_output_pdf_incrementally(monkeypatch):
    class Progress:
        def progress(self, *args):
            pass

        def empty(self):
            pass

    input_pdf = pymupdf.open()
    input_pdf.new_page()
    input_pdf.new_page()
    pdf_bytes = input_pdf.tobytes()
    input_pdf.close()
    monkeypatch.setattr(processing.st, "html", lambda *args: None)
    monkeypatch.setattr(processing.st, "progress", lambda *args: Progress())
    monkeypatch.setattr(
        processing,
        "get_cached_image_from_pdf",
        lambda pdf, page: np.full((40, 60, 3), page * 60, dtype=np.uint8),
    )
    monkeypatch.setattr(
        processing,
        "do_omr",
        lambda image, config: ([[str(int(image[0, 0, 0] // 60))]], image),
    )

    data_list, result_pdf_bytes = processing.do_pdf_omr(
        pymupdf.open(stream=pdf_bytes, filetype="pdf"), {}, pdf_bytes)

    assert data_list == [["1"], ["2"]]
    with pymupdf.open(stream=result_pdf_bytes, filetype="pdf") as result_pdf:
        assert result_pdf.page_count == 2
        first_page = result_pdf[0].get_pixmap().samples
        second_page = result_pdf[1].get_pixmap().samples
        assert first_page != second_page


def test_batch_download_buttons_remain_after_download_click(monkeypatch):
    class Upload(io.BytesIO):
        name = "answer_sheet_scan_02.PDF"
        file_id = "batch-download"

    upload = Upload((FIXTURES / "answer_sheet_scan_02.pdf").read_bytes())
    uploads = [upload]
    batch_calls = []
    monkeypatch.setattr(
        DeltaGenerator, "file_uploader", lambda *args, **kwargs: uploads[0])
    monkeypatch.setattr(main, "estimate_frame_dimensions",
                        lambda image, filter_non_mark_frames=True: [(4, 10), (19, 10), (16, 10)])

    def fake_batch(document, config, pdf_bytes):
        batch_calls.append(True)
        return [["result"]], b"%PDF-1.7 placeholder"

    monkeypatch.setattr(main, "do_pdf_omr", fake_batch)
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "src/app.py"),
                            default_timeout=30).run()
    run_button = next(button for button in app.button if button.label.startswith("全てのシート"))

    run_button.click().run()
    assert len(app.get("download_button")) == 2
    assert app.get("download_button")[0].label == "マーク読取結果CSVダウンロード"
    assert app.get("download_button")[1].label == "マーク検出結果PDFダウンロード"
    app.get("download_button")[0].click().run()
    assert len(app.get("download_button")) == 2
    app.get("download_button")[1].click().run()
    assert len(app.get("download_button")) == 2
    assert len(batch_calls) == 1

    back_button = next(button for button in app.button if button.label == "戻る")
    back_button.click().run()
    assert not app.get("download_button")

    next(button for button in app.button if button.label.startswith("全てのシート")).click().run()
    assert len(app.get("download_button")) == 2
    uploads[0] = None
    app.run()
    assert not app.get("download_button")
    assert "batch_result" not in app.session_state
    assert "batch_result_key" not in app.session_state
    assert "file_path" not in app.session_state


def test_download_file_name_handles_uppercase_pdf_extension():
    assert main.build_download_file_name(
        "answer_sheet_scan_02.PDF", "auto", 0.4, "csv"
    ) == "answer_sheet_scan_02_OMRauto_0.4.csv"


@pytest.mark.parametrize(
    "frame_count,dimension_count",
    [(2, 1), (1, 2)],
)
def test_do_omr_rejects_mismatched_frame_and_layout_counts(
        monkeypatch, frame_count, dimension_count):
    frame = np.array([[10, 10], [90, 10], [90, 90], [10, 90]], dtype=np.int32)
    frames = [frame + [index * 100, 0] for index in range(frame_count)]
    image = np.full((200, 200, 3), 255, dtype=np.uint8)
    errors = []
    monkeypatch.setattr(processing, "correct_tilt", lambda image: image.copy())
    monkeypatch.setattr(processing, "find_frames", lambda image, filter_non_mark_frames: frames)
    monkeypatch.setattr(processing, "find_marks",
                        lambda *args: ([], np.full((80, 80, 3), 255, dtype=np.uint8)))
    monkeypatch.setattr(processing.st, "error", lambda message, **kwargs: errors.append(message))
    config = {
        "threshold": 0,
        "mark_small_lim": 0.4,
        "is_double_mark": True,
        "dim_list": [(1, 2)] * dimension_count,
    }

    processing.do_omr.clear()
    result, _ = processing.do_omr(image, config)
    processing.do_omr.clear()

    assert result is None
    assert errors == ["検出した解答枠の数（{}）とマーク数設定 (nxm) の数（{}）が一致しません"
                      .format(frame_count, dimension_count)]


def test_decoding_and_preview_use_perspective_corrected_coordinates(monkeypatch):
    frame = np.array([[30, 20], [130, 20], [190, 120], [90, 120]], dtype=np.int32)
    mark = np.array([[[64, 49]], [[66, 49]], [[66, 51]], [[64, 51]]], dtype=np.int32)
    frame_image = np.full((100, 100, 3), 255, dtype=np.uint8)
    monkeypatch.setattr(processing, "correct_tilt", lambda image: image.copy())
    monkeypatch.setattr(processing, "find_frames", lambda image, filter_non_mark_frames: [frame])
    monkeypatch.setattr(processing, "find_marks", lambda *args: ([mark], frame_image))
    config = {"threshold": 0, "mark_small_lim": 0.4,
              "is_double_mark": True, "dim_list": [(1, 2)]}

    processing.do_omr.clear()
    result, preview = processing.do_omr(
        np.full((200, 240, 3), 255, dtype=np.uint8), config)
    assert result == [["2"]]
    transform = cv2.getPerspectiveTransform(
        np.float32([[0, 0], [99, 0], [99, 99], [0, 99]]), frame.astype(np.float32))
    x, y = cv2.perspectiveTransform(np.float32([[[65, 50]]]), transform)[0, 0].round().astype(int)
    assert np.any(np.all(preview[y - 3:y + 4, x - 3:x + 4] == (0, 0, 255), axis=2))
    processing.do_omr.clear()


def test_markerless_pdf_decodes_marks_inside_trimmed_frames():
    with pymupdf.open(FIXTURES / "answer_sheet_scan_no_aruco.pdf") as document:
        image = processing.get_image_from_pdf(document, 1)

    dimensions = processing.estimate_frame_dimensions(image)
    assert dimensions == [(4, 10), (30, 10), (30, 10)]
    config = {"threshold": 0, "mark_small_lim": 0.4,
              "is_double_mark": True, "dim_list": dimensions}
    results, _ = processing.do_omr(image, config)

    assert results[0] == ["5", "9", "0", "1"]
    assert results[1] == [
        "1", "2", "3", "4", "5", "6", "7", "8", "9", "0",
        "1", "2", "3", "4", "5", "67", "8", "9", "0", "1",
        "2", "3", "4", "5", "6", "7", "8", "90", "12", "24",
    ]
    assert results[2] == ["15", "2", "6", "3", "8", "3", "7"] + [""] * 23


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
    assert app.dataframe[0].value.iloc[1, 18] == "0"
    assert app.dataframe[0].value.iloc[1, 19] == "1"


def test_answer_sheet_pdf_is_decoded_to_expected_marks():
    # 実PDFからの画像化、解答枠・マーク検出、読み取り結果の変換を一連で検証する。
    with pymupdf.open(FIXTURES / "answer_sheet_scan_02.pdf") as document:
        image = processing.get_image_from_pdf(document, 1)

    assert processing.estimate_frame_dimensions(image) == [(4, 10), (19, 10), (16, 10)]

    config = {
        # 0 は大津の方法による自動二値化を指定する。
        "threshold": 0,
        "mark_small_lim": 0.4,
        "dim_list": processing.estimate_frame_dimensions(image),
        "is_double_mark": True,
    }

    results, annotated = processing.do_omr(image, config)
    preview_config = {**config, "dim_list": None}
    preview_results, preview = processing.do_omr(image, preview_config)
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
