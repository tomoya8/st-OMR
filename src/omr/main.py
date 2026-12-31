# Copyright (c) 2024 Tomoya Konishi
# SPDX-License-Identifier: MIT
import streamlit as st
import numpy as np
import pandas as pd
import pymupdf
import cv2
import imutils
from imutils.perspective import four_point_transform, order_points
import re
from pathlib import Path

from . import const, my_img
from .decoder import decode_marks
from .frame_detection import (
    auto_frame_edges,
    contains_mark_symbols,
    correct_tilt,
    detect_aruco_markers,
    find_frames,
    find_frames_orig,
    trim_question_number_column,
)
from .layout import (
    estimate_grid_count,
    estimate_projection_centers,
    estimate_row_centers,
    estimate_rows_without_horizontal_lines,
    frame_ink,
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
                                   
                                   Copyright (c) 2024 Tomoya Konishi. MIT License."""})
    st.title('st-OMR - マークシートリーダー')

    st.sidebar.write("## ● マークシート")
    file_path = st.sidebar.file_uploader("PDFファイル", type="pdf",
    help = "マークシートをスキャンしたカラーPDFファイルをアップロードしてください。")

    if not file_path:
        for key in ("batch_result", "batch_result_key", "file_path"):
            st.session_state.pop(key, None)
        st.info("マークシートを読み込んでください", icon="ℹ️")
        return
    else:
        pdf_bytes = file_path.getvalue()
        pdf_document = pymupdf.open(stream=pdf_bytes, filetype="pdf")
        pdf_max_page = pdf_document.page_count
        if pdf_max_page > 1:
            page = st.sidebar.slider('ページ選択 [←] [→]', 1, pdf_max_page, 1,
                                     help = """
                                     プレビューのページを選択します。\n                                     
                                     [←] [→] キーでもページ移動可能です。""")
        else:
            page = 1

        img_width = st.sidebar.slider('表示サイズ', 0, 1000, 500, step=10,
                                      help = "プレビュー画像の表示サイズを調整します。")

    st.sidebar.write("## ● マーク検出設定")
    if st.sidebar.checkbox('画像2値化閾値の自動設定', value=True,
                           help="マーク検出用の閾値を各枠の画像から自動推定します。"
                                "チェックを外すと手動で設定できます。"
                                "傾き補正用の閾値は別に自動推定します。"):
        config["threshold"] = 0
    else:
        config["threshold"] = st.sidebar.slider('2値化閾値', 0, 255, 170,
        help = "マーク検出用の画像2値化の閾値を設定します。傾き補正には影響しません。"
               "値が大きいほど、より多くのマークを認識しますが、"
               "その分ノイズも拾いやすくなります。")

    if st.sidebar.checkbox('小さいマークを自動で除外', value=True,
                           help="各枠の最大マーク輪郭の面積に対して40%以下のマークを除外します。"
                                "チェックを外すと比率を変更できます。"):
        config["mark_small_lim"] = 0.4
    else:
        config["mark_small_lim"] = st.sidebar.slider('許容するサイズ比（小マーク/大マーク）', 0.0, 1.0, const.DEFAULT_MARK_SMALL_LIM, step=0.05,
        help = "二値化・ノイズ除去後の、各枠の最大マーク輪郭の面積に対する比率です。"
                "この比率以下のマークを除外します。"
                "値が大きいほど、より多くの小さいマークが除外されるようになります。")

    config["is_double_mark"] = st.sidebar.checkbox('ダブルマークを許可', value=True,
    help = "ダブルマークの取り扱いを設定します。"
           "許可しない場合、ダブルマークは'X'として記録されます。")

    config["filter_non_mark_frames"] = st.sidebar.checkbox(
        "マーク記号のない枠を除外", value=True,
        help="枠内の円形のマーク記号を調べます。必要な枠が除外された場合はチェックを外してください。")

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

    str_dimensions = st.sidebar.text_input('各フレームのマーク数(行x列)', key="mark_dimensions",
    help = "各フレーム(解答枠)に含まれるマークの数(行x列)で指定します。"
           "初期値は画像から推測されます。"
           "例: (4x10), (30x10), (30x10) など、"
           "左上の解答枠から右下の解答枠に向かって、"
           "解答枠の数だけカンマ区切りで入力してください。")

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


def do_pdf_omr(pdf_document, config, pdf_bytes):
    """
    PDFドキュメントの全ページに対してOMR（光学マーク認識）を実行します。

    Args:
        pdf_document (fitz.Document): PDFドキュメントオブジェクト。
        config (dict): OMR処理の設定を含む辞書。
        pdf_bytes (bytes): キャッシュキーに使うPDFデータ。

    Returns:
        tuple: 以下を含むタプル:
            - list: 各ページのデコードされたマークのリスト。
            - bytes: 処理画像をまとめたPDFデータ。
    """
    data_list = []
    result_pdf = pymupdf.open()

    st.html("<br/>")
    my_bar = st.progress(0.0, "Operation in progress...")
    for page in range(1, pdf_document.page_count+1):
        image = get_cached_image_from_pdf(pdf_bytes, page)
        table_list, img = do_omr(image, config)
        if table_list is None:
            st.stop()
        # 1ページ分の全解答枠の結果を1行に連結する。
        table_list = [item for sublist in table_list for item in sublist]
        data_list.append(table_list)
        encoded, jpg_buf = cv2.imencode(
            ".jpg", img, (cv2.IMWRITE_JPEG_QUALITY, const.PDF_JPEG_QUALITY))
        if not encoded:
            raise RuntimeError(f"Failed to encode processed image for page {page}")
        output_page = result_pdf.new_page()
        output_page.insert_image(output_page.rect, stream=jpg_buf.tobytes())
        message = "Operation in progress... (page {}/{})".format(page, pdf_document.page_count)
        my_bar.progress(float(page / pdf_document.page_count), message)

    my_bar.progress(1.0, "Operation in progress...")
    my_bar.empty()
    return data_list, result_pdf.tobytes()


@st.cache_data
def do_omr(image, config):
    """
    画像に対してOMR（光学マーク認識）を実行します。

    Args:
        image (numpy.ndarray): 入力画像。
        config (dict): OMR処理の設定を含む辞書。

    Returns:
        tuple: 以下を含むタプル:
            - list | None: 各フレームのデコード結果。設定が不足している場合はNone。
            - numpy.ndarray: 処理された画像。
    """
    img = correct_tilt(image)
    frame_list = find_frames(img, config.get("filter_non_mark_frames", True))
    dimensions = config["dim_list"]

    if len(frame_list) == 0:
        st.error("解答枠が検出できませんでした", icon="❌")
        dimensions = None
    elif dimensions is not None and len(dimensions) != len(frame_list):
        st.error("検出した解答枠の数（{}）とマーク数設定 (nxm) の数（{}）が一致しません"
                 .format(len(frame_list), len(dimensions)), icon="❌")
        dimensions = None

    table_list = [] if dimensions is not None else None
    for i, frame in enumerate(frame_list):
        mark_list, frame_img = find_marks(img, frame, config["threshold"], config["mark_small_lim"])
        frame_height, frame_width = frame_img.shape[:2]

        if dimensions is not None:
            rows, _ = dimensions[i]
            row_centers = estimate_row_centers(frame_img, rows) if rows >= 6 else None
            if row_centers is not None and len(row_centers) == rows:
                uniform_centers = (np.arange(rows) + 0.5) * frame_height / rows
                if np.max(np.abs(row_centers - uniform_centers)) <= frame_height / rows * 0.3:
                    row_centers = None
            else:
                row_centers = None
            data = decode_marks((frame_height, frame_width), mark_list, dimensions[i],
                                config["is_double_mark"], row_centers)
            table_list.append(data)

        warped_corners = np.float32([[0, 0], [frame_width - 1, 0],
                                     [frame_width - 1, frame_height - 1], [0, frame_height - 1]])
        inverse_transform = cv2.getPerspectiveTransform(warped_corners, order_points(frame))
        for mark in mark_list:
            original_mark = cv2.perspectiveTransform(mark.astype(np.float32), inverse_transform)
            cv2.drawContours(img, [np.rint(original_mark).astype(np.int32)], -1, (0, 0, 255), 2)

    for i,c in enumerate(frame_list):
        cv2.drawContours(img, [c], 0, (0, 255, 0), 2)
        cv2.putText(img, str(i), (np.min(c[:,0]), np.min(c[:,1])-20), cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0, 255, 0), 2)

    threshold = "auto" if config["threshold"] == 0 else config["threshold"]
    mark_small_lim = f"auto({const.DEFAULT_MARK_SMALL_LIM})"\
        if config["mark_small_lim"] == const.DEFAULT_MARK_SMALL_LIM else config["mark_small_lim"]
    is_double_mark = "yes" if config["is_double_mark"] else "no"
    cv2.putText(img, "Threshold: {}, Small mark lim.: {}, Allow double marks: {}"
                .format(threshold, mark_small_lim, is_double_mark),
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

    return table_list, img


def get_image_from_pdf(pdf_document, page):
    """
    PDFドキュメントの指定されたページから画像を読み込みます。

    Args:
        pdf_document (fitz.Document): PDFドキュメントオブジェクト。
        page (int): 読み込むページ番号（1から始まる）。

    Returns:
        numpy.ndarray: 読み込まれた画像。
    """

    image = _render_pdf_page(pdf_document, page)
    _warn_about_image_type(image)
    return image


@st.cache_data(max_entries=8)
def _get_cached_pdf_page(pdf_bytes, page):
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as pdf_document:
        return _render_pdf_page(pdf_document, page)


def get_cached_image_from_pdf(pdf_bytes, page):
    image = _get_cached_pdf_page(pdf_bytes, page)
    _warn_about_image_type(image)
    return image


def _render_pdf_page(pdf_document, page):
    if page < 1 or page > pdf_document.page_count:
        raise ValueError("Page number is outside the PDF page range")

    pdf_page = pdf_document[page-1]
    pixmap = pdf_page.get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False)
    image_np = np.frombuffer(pixmap.samples, np.uint8)
    img = image_np.reshape(pixmap.height, pixmap.width, pixmap.n)
    if pixmap.n == 4:
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
    elif pixmap.n == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    else:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    margin_w, margin_h = img.shape[1]*0.05, img.shape[0]*0.03
    img = img[int(margin_h):int(-margin_h), int(margin_w):int(-margin_w)]

    width = const.OMR_IMAGE_PROCESSING_WIDTH
    img = cv2.resize(img, (int(img.shape[1] * width / img.shape[0]), width))
    return img


def _warn_about_image_type(image):
    if my_img.is_binary_image(image):
        st.warning("2値化された画像です。なるべくカラーで読み込んでください。", icon="⚠️")
    elif my_img.is_gray_image(image):
        st.warning("グレースケール画像です。なるべくカラーで読み込んでください。", icon="⚠️")



def threshold_image(image, threshold):
    """画像を平滑化・グレースケール化し、手動または大津法で二値化する。"""
    img = cv2.GaussianBlur(image, (5, 5), 0)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if threshold == 0:
        threshold_type = cv2.THRESH_OTSU
    else:
        threshold_type = cv2.THRESH_BINARY
    _, img = cv2.threshold(img, threshold, 255, threshold_type)
    return 255 - img


@st.cache_data
def estimate_frame_dimensions(image, filter_non_mark_frames=True):
    """推測できないフレームがある場合はNoneを返す。"""
    image = correct_tilt(image)
    frames = find_frames(image, filter_non_mark_frames)
    if not frames:
        return None

    dimensions = []
    for frame in frames:
        warped = four_point_transform(image, frame)
        ink = frame_ink(warped)
        if ink is None:
            return None

        rows = estimate_grid_count(ink.sum(axis=1), min(100, ink.shape[0] // 10))
        row_centers = estimate_projection_centers(ink.sum(axis=1), min(100, ink.shape[0] // 10))
        edge_peaks = False
        if row_centers is not None:
            spacing = np.median(np.diff(row_centers))
            edge_peaks = (row_centers[0] < spacing * 0.2
                          and ink.shape[0] - 1 - row_centers[-1] < spacing * 0.2)
        if row_centers is None or edge_peaks:
            previous_centers = row_centers
            row_centers = None
            # 濃く塗られたマークが薄い印刷の行ピークを埋もれさせる場合に再推測する。
            light_ink = frame_ink(warped, light_only=True)
            if light_ink is not None:
                light_centers = estimate_projection_centers(
                    light_ink.sum(axis=1), min(100, light_ink.shape[0] // 10))
                if (light_centers is not None
                        and (rows is None or abs(rows - len(light_centers)) <= 1)
                        and (previous_centers is None
                             or abs(len(previous_centers) - len(light_centers)) <= 1)):
                    row_centers = light_centers
        if row_centers is not None and (rows is None or abs(rows - len(row_centers)) <= 1):
            rows = len(row_centers)
        if rows is None:
            rows = estimate_rows_without_horizontal_lines(ink)
        cols = estimate_grid_count(ink.sum(axis=0), len(const.MARK_LAYOUT))
        if rows is None or cols is None:
            return None
        dimensions.append((rows, cols))
    return dimensions


@st.cache_data
def find_marks(image, frame, threshold, mark_small_lim):
    """
    しきい値処理とノイズ除去を行った後、画像の指定されたフレーム内のマークを検出します。

    Args:
        image (numpy.ndarray): 入力画像。
        frame (numpy.ndarray): 画像内のフレームの座標。
        threshold (int): 2値化のためのしきい値。0の場合は大津の方法を使用。
        mark_small_lim (float): マークとして認識する最小のサイズ。

    Returns:
        tuple: 以下を含むタプル:
            - list: 検出されたマークを表す輪郭のリスト。
            - numpy.ndarray: 処理されたフレーム画像。
    """
    warped_img = imutils.perspective.four_point_transform(image, frame)
    bin_img = threshold_image(warped_img, threshold)
    bin_img = my_img.remove_lines(bin_img)

    # 収縮・膨張によりノイズを除去
    kernel = np.ones((3, 3), np.uint8)
    bin_img = cv2.erode(bin_img, kernel, iterations=2)
    bin_img = cv2.dilate(bin_img, kernel, iterations=2)

    mark_contours = cv2.findContours(bin_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mark_contours = imutils.grab_contours(mark_contours)
    if len(mark_contours) == 0:
        return [], warped_img

    # 極端に細長い輪郭を除外する。
    results = []
    for c in mark_contours:
        (x, y, w, h) = cv2.boundingRect(c)
        ar = w / float(h)
        if const.MARK_MIN_AR < ar < const.MARK_MAX_AR:
            results.append(c)
    mark_contours = results

    if not mark_contours:
        return [], warped_img

    # 設定比率以下の小さい輪郭を除外する。
    max_area = np.max([cv2.contourArea(c) for c in mark_contours])
    mark_contours = [c for c in mark_contours
                     if cv2.contourArea(c) > max_area * mark_small_lim]

    # 上から下へ、同じ高さでは左から右へ並べる。
    mark_contours = sorted(mark_contours,
                           key=lambda contour: (
                               np.mean(contour[:, 0, 1]),
                               np.mean(contour[:, 0, 0]),
                           ))
    return mark_contours, warped_img


if __name__ == "__main__":
    main()