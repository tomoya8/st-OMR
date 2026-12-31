import pymupdf

from conftest import FIXTURES
from omr import main


def test_answer_sheet_pdf_is_decoded_to_expected_marks():
    # 実PDFからの画像化、解答枠・マーク検出、読み取り結果の変換を一連で検証する。
    with pymupdf.open(FIXTURES / "answer_sheet_scan_02.pdf") as document:
        image = main.get_image_from_pdf(document, 1)

    config = {
        # 0 は大津の方法による自動二値化を指定する。
        "threshold": 0,
        "mark_small_lim": 0.4,
        "dim_list": [(4, 10), (19, 10), (16, 10)],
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
