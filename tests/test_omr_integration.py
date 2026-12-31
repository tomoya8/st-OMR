import io
from pathlib import Path

import pymupdf
from streamlit.delta_generator import DeltaGenerator
from streamlit.testing.v1 import AppTest

from conftest import FIXTURES
from omr import main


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
    monkeypatch.setattr(main, "estimate_frame_dimensions", lambda image: None)
    app.run()
    assert not app.exception
    assert app.text_input[0].value == ""
    assert any("自動推測できませんでした" in warning.value for warning in app.warning)

    app.text_input[0].set_value("(4x10), (19x10), (16x10)").run()
    assert not app.exception
    assert len(app.dataframe) == 1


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

    results, _ = main.do_omr(image, config)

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
