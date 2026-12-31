# Copyright (c) 2024 Tomoya Konishi
# SPDX-License-Identifier: MIT
from pathlib import Path
import re

import cv2
import pandas as pd
import pymupdf
import streamlit as st

from . import const
from .processing import (
    do_omr,
    do_pdf_omr,
    estimate_frame_dimensions,
    get_cached_image_from_pdf,
)


def create_results_dataframe(table):
    max_answers = max((len(row) for row in table), default=0)
    padded_table = [
        row + [""] * (max_answers - len(row))
        for row in table
    ]
    return pd.DataFrame(
        padded_table,
        index=range(1, len(table) + 1),
        columns=range(1, max_answers + 1),
    )


def render_download_button(icon_svg, label, data, file_name, mime):
    icon_column, button_column = st.columns([0.08, 0.92])
    with icon_column:
        st.markdown(
            '<div style="display:flex;align-items:center;justify-content:flex-end;height:38px">'
            f'{icon_svg}</div>',
            unsafe_allow_html=True,
        )
    with button_column:
        st.download_button(label, data=data, file_name=file_name, mime=mime)


def main():
    config = {}

    st.set_page_config(page_title="st-OMR - マークシートリーダー", page_icon="📝",
                       layout="wide", initial_sidebar_state="expanded",
                       menu_items={"Get Help": "https://github.com/tomoya8/st-OMR",
                                   "About": """
                                   ### st-OMR - マークシートリーダー

                                   https://github.com/tomoya8/st-OMR

                                   Version 1.0.0

                                   Copyright (c) 2024 Tomoya Konishi. MIT License."""})
    st.title('st-OMR - マークシートリーダー')

    st.sidebar.write("## ● マークシート")
    file_path = st.sidebar.file_uploader(
        "PDFファイル",
        type="pdf",
        help="マークシートをスキャンしたカラーPDFファイルをアップロードしてください。",
    )

    if not file_path:
        for key in ("batch_result", "batch_result_key", "file_path"):
            st.session_state.pop(key, None)
        st.info("マークシートを読み込んでください", icon="ℹ️")
        return

    pdf_bytes = file_path.getvalue()
    pdf_document = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    pdf_max_page = pdf_document.page_count
    if pdf_max_page > 1:
        page = st.sidebar.slider(
            'ページ選択 [←] [→]', 1, pdf_max_page, 1,
            help="""
            プレビューのページを選択します。

            [←] [→] キーでもページ移動可能です。""",
        )
    else:
        page = 1

    img_width = st.sidebar.slider(
        '表示サイズ', 0, 1000, 500, step=10,
        help="プレビュー画像の表示サイズを調整します。",
    )

    st.sidebar.write("## ● マーク検出設定")
    if st.sidebar.checkbox(
        '画像2値化閾値の自動設定', value=True,
        help="マーク検出用の閾値を各枠の画像から自動推定します。"
             "チェックを外すと手動で設定できます。"
             "傾き補正用の閾値は別に自動推定します。",
    ):
        config["threshold"] = 0
    else:
        config["threshold"] = st.sidebar.slider(
            '2値化閾値', 0, 255, 170,
            help="マーク検出用の画像2値化の閾値を設定します。傾き補正には影響しません。"
                 "値が大きいほど、より多くのマークを認識しますが、"
                 "その分ノイズも拾いやすくなります。",
        )

    if st.sidebar.checkbox(
        '小さいマークを自動で除外', value=True,
        help="各枠の最大マーク輪郭の面積に対して40%以下のマークを除外します。"
             "チェックを外すと比率を変更できます。",
    ):
        config["mark_small_lim"] = 0.4
    else:
        config["mark_small_lim"] = st.sidebar.slider(
            '許容するサイズ比（小マーク/大マーク）',
            0.0, 1.0, const.DEFAULT_MARK_SMALL_LIM, step=0.05,
            help="二値化・ノイズ除去後の、各枠の最大マーク輪郭の面積に対する比率です。"
                 "この比率以下のマークを除外します。"
                 "値が大きいほど、より多くの小さいマークが除外されるようになります。",
        )

    config["is_double_mark"] = st.sidebar.checkbox(
        'ダブルマークを許可', value=True,
        help="ダブルマークの取り扱いを設定します。"
             "許可しない場合、ダブルマークは'X'として記録されます。",
    )

    config["filter_non_mark_frames"] = st.sidebar.checkbox(
        "マーク記号のない枠を除外", value=True,
        help="枠内の円形のマーク記号を調べます。必要な枠が除外された場合はチェックを外してください。",
    )

    image = get_cached_image_from_pdf(pdf_bytes, page)
    layout_source = (file_path.file_id, page, config["filter_non_mark_frames"])
    if st.session_state.get("layout_source") != layout_source:
        dimensions = estimate_frame_dimensions(image, config["filter_non_mark_frames"])
        st.session_state["layout_source"] = layout_source
        st.session_state["layout_estimation_failed"] = dimensions is None
        st.session_state["mark_dimensions"] = (
            ", ".join(f"({rows}x{cols})" for rows, cols in dimensions)
            if dimensions is not None else ""
        )

    if st.session_state["layout_estimation_failed"]:
        st.sidebar.warning("マーク数を自動推測できませんでした。各フレームの行数と列数を入力してください。")

    str_dimensions = st.sidebar.text_input(
        '各フレームのマーク数(行x列)', key="mark_dimensions",
        help="各フレーム(解答枠)に含まれるマークの数(行x列)で指定します。"
             "初期値は画像から推測されます。"
             "例: (4x10), (30x10), (30x10) など、"
             "左上の解答枠から右下の解答枠に向かって、"
             "解答枠の数だけカンマ区切りで入力してください。",
    )

    if not st.session_state["layout_estimation_failed"]:
        st.sidebar.caption("ℹ️ 画像から推測した値です。プレビューを確認して必要に応じて修正してください。")

    config["dim_list"] = None
    if not re.fullmatch(r'\s*\(\d+[x,]\d+\)(?:\s*,\s*\(\d+[x,]\d+\))*\s*', str_dimensions):
        st.sidebar.error("マーク数を (行x列), (行x列) の形式で入力してください。")
    else:
        matches = re.findall(r'\((\d+)[x,](\d+)\)', str_dimensions)
        dimensions = [(int(x), int(y)) for x, y in matches]
        if any(rows <= 0 or cols <= 0 or cols > len(const.MARK_LAYOUT)
               for rows, cols in dimensions):
            st.sidebar.error(f"行数は1以上、列数は1〜{len(const.MARK_LAYOUT)}で入力してください。")
        else:
            config["dim_list"] = dimensions

    batch_result_key = (
        file_path.file_id,
        config["threshold"],
        config["mark_small_lim"],
        config["is_double_mark"],
        config["filter_non_mark_frames"],
        tuple(config["dim_list"]) if config["dim_list"] is not None else None,
    )
    if st.session_state.get("batch_result_key") != batch_result_key:
        st.session_state.pop("batch_result", None)
        st.session_state["batch_result_key"] = batch_result_key

    download_button = st.sidebar.button(
        "全てのシートを一括処理 🚀", disabled=config["dim_list"] is None)
    if download_button:
        data_list, result_pdf_bytes = do_pdf_omr(pdf_document, config, pdf_bytes)
        csv_bytes = pd.DataFrame(data_list).to_csv(index=False).encode("utf-8")
        st.session_state["batch_result"] = (csv_bytes, result_pdf_bytes)
        st.balloons()

    batch_result = st.session_state.get("batch_result")
    if batch_result is not None:
        st.success("全てのシートの読み取りが完了しました", icon="✅")
        csv_bytes, result_pdf_bytes = batch_result
        threshold = "auto" if config["threshold"] == 0 else config["threshold"]
        render_download_button(
            const.CSV_FILE_ICON,
            "マーク読取結果CSVダウンロード",
            csv_bytes,
            build_download_file_name(
                file_path.name, threshold, config["mark_small_lim"], "csv"),
            "text/csv",
        )
        render_download_button(
            const.PDF_FILE_ICON,
            "マーク検出結果PDFダウンロード",
            result_pdf_bytes,
            build_download_file_name(
                file_path.name, threshold, config["mark_small_lim"], "pdf"),
            "application/pdf",
        )

        if st.button("戻る"):
            st.session_state.pop("batch_result", None)
            st.rerun()
    else:
        table, img = do_omr(image, config)

        st.write("### マーク検出結果プレビュー")
        st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), width=img_width)

        if table is not None:
            st.write("### マーク読み取り結果")
            df = create_results_dataframe(table)
            st.dataframe(df)


def build_download_file_name(uploaded_name, threshold, mark_small_lim, extension):
    return (
        f"{Path(uploaded_name).stem}_OMR{threshold}_{mark_small_lim}.{extension}"
    )


if __name__ == "__main__":
    main()
