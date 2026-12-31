# Copyright (c) 2024 Tomoya Konishi
# SPDX-License-Identifier: MIT
import streamlit as st
import numpy as np
import pandas as pd
import pymupdf
import cv2
import imutils
from imutils.perspective import four_point_transform, order_points
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
import re

# local modules
from . import const, my_img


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


def main():
    config = {}

    # UIの構築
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
        # st.sidebar.write("マークシートを読み込んでください")
        st.info("マークシートを読み込んでください", icon="ℹ️")
        return
    else:
        st.session_state.file_path = file_path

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

    # タプルのリストに変換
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

    # 処理開始
    download_button = st.sidebar.button("全てのシートを一括処理 🚀", disabled=config["dim_list"] is None)

    if download_button:
        data_list, result_pdf_bytes = do_pdf_omr(pdf_document, config, pdf_bytes)

        # CSVファイルの作成
        csv_bytes = pd.DataFrame(data_list).to_csv(index=False).encode("utf-8")

        st.success("全てのシートの読み取りが完了しました", icon="✅")
        st.balloons()

        threshold = "auto" if config["threshold"] == 0 else config["threshold"]
        st.download_button(
            "マーク結果一覧をダウンロード",
            data=csv_bytes,
            file_name=file_path.name.replace(
                ".pdf", f"_OMR{threshold}_{config['mark_small_lim']}.csv"),
            mime="text/csv",
        )
        st.download_button(
            "マーク検出画像をダウンロード",
            data=result_pdf_bytes,
            file_name=file_path.name.replace(
                ".pdf", f"_OMR{threshold}_{config['mark_small_lim']}.pdf"),
            mime="application/pdf",
        )

        st.button('戻る')
    else:
        # プレビュー
        table, img = do_omr(image, config)

        # 加工済み画像の表示
        st.write("### マーク検出結果プレビュー")
        st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), width=img_width)

        # 結果の表示
        if table is not None:
            st.write("### マーク読み取り結果")
            df = create_results_dataframe(table)
            st.dataframe(df)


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
        # 1次元リストに変換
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
    # 処理開始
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

        # 検出したマークの描画
        warped_corners = np.float32([[0, 0], [frame_width - 1, 0],
                                     [frame_width - 1, frame_height - 1], [0, frame_height - 1]])
        inverse_transform = cv2.getPerspectiveTransform(warped_corners, order_points(frame))
        for mark in mark_list:
            original_mark = cv2.perspectiveTransform(mark.astype(np.float32), inverse_transform)
            cv2.drawContours(img, [np.rint(original_mark).astype(np.int32)], -1, (0, 0, 255), 2)

    # 解答枠の描画
    for i,c in enumerate(frame_list):
        cv2.drawContours(img, [c], 0, (0, 255, 0), 2)
        cv2.putText(img, str(i), (np.min(c[:,0]), np.min(c[:,1])-20), cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0, 255, 0), 2)
        # cv2.circle(img, (np.min(c[0,0]), np.min(c[0,1])), 5, (255, 0, 0), -1)
        # cv2.circle(img, (np.min(c[1,0]), np.min(c[1,1])), 5, (0, 255, 0), -1)
        # cv2.circle(img, (np.min(c[2,0]), np.min(c[2,1])), 5, (0, 0, 255), -1)

    # 設定情報の表示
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


def correct_tilt(img):
    ### 画像の傾き補正
    # https://note.com/bibinbeef/n/ne399c766d9d5
    frame_list = find_frames_orig(img)
    if len(frame_list) > 0:
        max_frame = sorted(frame_list, key=cv2.contourArea, reverse=True)[0]
        corners = cv2.boxPoints(cv2.minAreaRect(max_frame))
        dx, dy = corners[1] - corners[0]
        angle = (np.degrees(np.arctan2(dy, dx)) + 45) % 90 - 45
        # ごく小さな傾きでは補間によるマーカーの劣化を避ける。
        if abs(angle) >= 0.25:
            img = imutils.rotate(img, angle)
    return img



def threshold_image(image, threshold):
    """
    画像の2値化
    :param image:
    :param threshold: 自動設定の場合は0
    :return:
    """
    img = cv2.GaussianBlur(image,(5,5),0)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if threshold == 0:
        threshold_type = cv2.THRESH_OTSU
    else:
        threshold_type = cv2.THRESH_BINARY
    _, img = cv2.threshold(img, threshold, 255, threshold_type)
    return 255 - img


def auto_frame_edges(gray):
    """画像内のエッジ強度からCannyの二つの閾値を推定する。"""
    dx = cv2.Sobel(gray, cv2.CV_16S, 1, 0)
    dy = cv2.Sobel(gray, cv2.CV_16S, 0, 1)
    gradients = cv2.add(cv2.convertScaleAbs(dx), cv2.convertScaleAbs(dy))
    nonzero = gradients[gradients > 0]
    if not nonzero.size:
        return np.zeros_like(gray)
    high, _ = cv2.threshold(nonzero, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    high = max(10, high)
    return cv2.Canny(gray, high * 0.4, high)


def _sort_frames_reading_order(contours):
    rows = []
    for contour in sorted(contours, key=lambda frame: np.min(frame[:, 1])):
        top = float(np.min(contour[:, 1]))
        bottom = float(np.max(contour[:, 1]))
        height = max(1.0, bottom - top)
        matching_rows = []
        for row in rows:
            overlap = min(bottom, row["bottom"]) - max(top, row["top"])
            row_height = max(1.0, row["bottom"] - row["top"])
            overlap_ratio = max(0.0, overlap) / min(height, row_height)
            if overlap_ratio >= 0.5:
                matching_rows.append((overlap_ratio, row))

        if matching_rows:
            row = max(matching_rows, key=lambda match: match[0])[1]
            row["contours"].append(contour)
            row["top"] = float(np.median([np.min(frame[:, 1]) for frame in row["contours"]]))
            row["bottom"] = float(np.median([np.max(frame[:, 1]) for frame in row["contours"]]))
        else:
            rows.append({"top": top, "bottom": bottom, "contours": [contour]})

    rows.sort(key=lambda row: row["top"])
    return [
        frame
        for row in rows
        for frame in sorted(row["contours"], key=lambda item: np.min(item[:, 0]))
    ]


def find_frames_orig(img, include_nested=False):
    ### フレーム(マーク領域)の検出

    # img = cv2.blur(img, (5, 5))

    # kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    # img = cv2.morphologyEx(img, cv2.MORPH_CLOSE, kernel, iterations=5)

    ksize = 1
    img = cv2.medianBlur(img, ksize)

    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = cv2.GaussianBlur(img, (5, 5), 5)
    edged = auto_frame_edges(img)

    mode = cv2.RETR_TREE if include_nested else cv2.RETR_EXTERNAL
    cnt_list = []
    for close_gaps in (False, True):
        if close_gaps:
            edged = cv2.morphologyEx(edged, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        frame_contours, hierarchy = cv2.findContours(edged, mode, cv2.CHAIN_APPROX_SIMPLE)
        if hierarchy is None:
            continue
        accepted = set()
        for index, c in enumerate(frame_contours):
            parent = hierarchy[0, index, 3]
            while parent != -1 and parent not in accepted:
                parent = hierarchy[0, parent, 3]
            if parent != -1:
                continue
            # 小さい領域は無視
            if cv2.contourArea(c) < img.shape[0] * img.shape[1] * const.IGNORE_FRAMES_SMALLER_THAN:
                continue

            peri = cv2.arcLength(c, True)
            approx = cv2.approxPolyDP(c, 0.02 * peri, True)
            if len(approx) == 4:
                if close_gaps:
                    # 連結時に複数の罫線がつながった歪んだ領域を除外する。
                    _, (width, height), _ = cv2.minAreaRect(approx)
                    if not width or not height or cv2.contourArea(approx) < width * height * 0.95:
                        continue
                accepted.add(index)
                # sort the approx points starting from the top-left
                # x座標とy座標の和が最小の点を左上にする
                w = [i[0][0]+i[0][1] for i in approx]
                idx = w.index(min(w))
                idx_list = list(range(len(w)))
                idx_list = idx_list[idx:] + idx_list[:idx]
                approx = approx[idx_list]
                cnt_list.append(approx.reshape(4, 2))
        if cnt_list:
            break

    return _sort_frames_reading_order(cnt_list)

def detect_aruco_markers(img):
    """Detect markers at a maximum image dimension of 1000 pixels."""
    input_image = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    height, width = input_image.shape
    scale = min(1.0, 1000 / max(height, width))
    if scale < 1.0:
        scaled_image = cv2.resize(
            input_image, (max(1, round(width * scale)), max(1, round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        scaled_image = input_image

    detector_params = cv2.aruco.DetectorParameters()
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_250)
    detector = cv2.aruco.ArucoDetector(dictionary, detector_params)
    corners, ids, _ = detector.detectMarkers(scaled_image)
    if ids is None or ids.size == 0:
        return [], np.empty((0, 1), dtype=np.int32)

    x_scale = width / scaled_image.shape[1]
    y_scale = height / scaled_image.shape[0]
    for marker in corners:
        marker[:, :, 0] *= x_scale
        marker[:, :, 1] *= y_scale
    return corners, ids


def find_frames(img, filter_non_mark_frames=True):
    ### フレーム(マーク領域)の検出
    marker_corners, marker_ids = detect_aruco_markers(img)

    cnt_list = []
    if len(marker_ids):
        marker_positions = {}
        for corners, marker_id in zip(marker_corners, marker_ids.flatten()):
            marker_positions[int(marker_id)] = corners[0]

        marker_pairs = ((1, 2), (3, 4), (5, 6))
        incomplete_pairs = [
            (top_left_id, bottom_right_id)
            for top_left_id, bottom_right_id in marker_pairs
            if (top_left_id in marker_positions) != (bottom_right_id in marker_positions)
        ]
        if incomplete_pairs:
            missing_ids = ", ".join(
                str(marker_id)
                for pair in incomplete_pairs
                for marker_id in pair
                if marker_id not in marker_positions
            )
            st.error(
                "ArUcoマーカーのペアが不完全です。マーカーID {} が検出されませんでした。"
                "ページを再スキャンしてください。".format(missing_ids),
                icon="❌",
            )
            return []

        for top_left_id, bottom_right_id in marker_pairs:
            if top_left_id not in marker_positions or bottom_right_id not in marker_positions:
                continue
            top_left_marker = marker_positions[top_left_id]
            bottom_right_marker = marker_positions[bottom_right_id]
            top_left = top_left_marker[np.argmax(top_left_marker.sum(axis=1))]
            bottom_right = bottom_right_marker[np.argmin(bottom_right_marker.sum(axis=1))]
            x1, y1 = top_left
            x2, y2 = bottom_right
            if x2 > x1 and y2 > y1:
                contour = np.array([
                    [x1, y1], [x2, y1], [x2, y2], [x1, y2]
                ], dtype=np.int32)
                cnt_list.append(contour)

    if cnt_list:
        if filter_non_mark_frames:
            cnt_list = [frame for frame in cnt_list if contains_mark_symbols(img, frame)]
    else:
        candidates = []
        for frame in find_frames_orig(img, include_nested=True):
            has_mark_symbols = contains_mark_symbols(img, frame)
            candidate = (
                trim_question_number_column(img, frame)
                if has_mark_symbols else frame
            )
            if filter_non_mark_frames:
                if candidate is not frame:
                    has_mark_symbols = contains_mark_symbols(img, candidate)
                if not has_mark_symbols:
                    continue
            candidates.append(candidate)
        cnt_list = candidates

    return _sort_frames_reading_order(cnt_list)


def trim_question_number_column(image, frame):
    """長い縦罫線で区切られた問題番号欄を解答枠から除く。"""
    warped = four_point_transform(image, frame)
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    if height < 20 or width < 40:
        return frame

    ink = (gray < 180).astype(np.uint8)
    ink = cv2.dilate(ink, np.ones((1, 5), np.uint8))
    line_scores = ink[int(height * 0.05):int(height * 0.95)].mean(axis=0)
    indices = np.flatnonzero(line_scores >= 0.8)
    if not len(indices):
        return frame

    for group in np.split(indices, np.where(np.diff(indices) > 1)[0] + 1):
        x = int(round(group.mean()))
        if not (width * 0.04 <= x <= width * 0.25
                and len(group) <= max(8, width * 0.03)):
            continue
        left = np.array([[0, 0], [x, 0], [x, height - 1], [0, height - 1]])
        right = np.array([[x, 0], [width - 1, 0],
                          [width - 1, height - 1], [x, height - 1]])
        if contains_mark_symbols(warped, left) or not contains_mark_symbols(warped, right):
            continue

        top_left, top_right, bottom_right, bottom_left = order_points(frame)
        fraction = x / (width - 1)
        top_left = top_left + fraction * (top_right - top_left)
        bottom_left = bottom_left + fraction * (bottom_right - bottom_left)
        return np.rint([top_left, top_right, bottom_right, bottom_left]).astype(np.int32)
    return frame


def contains_mark_symbols(image, frame):
    """塗りつぶしの有無にかかわらず、円形のマーク候補を探す。"""
    warped = four_point_transform(image, frame)
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    if min(height, width) <= 10:
        return False

    for threshold in (175, 205, 230):
        _, mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY_INV)
        mask[:3, :] = mask[-3:, :] = 0
        mask[:, :3] = mask[:, -3:] = 0
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        candidates = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if not (8 <= w <= 60 and 8 <= h <= 60 and 0.78 <= w / h <= 1.28):
                continue
            perimeter = cv2.arcLength(contour, True)
            if not perimeter or 4 * np.pi * cv2.contourArea(contour) / perimeter ** 2 < 0.7:
                continue
            center = (x + w / 2, y + h / 2)
            size = max(w, h)
            if (abs(center[0] - width / 2) <= width * 0.15
                    and abs(center[1] - height / 2) <= height * 0.15
                    and 0.5 <= width / height <= 2):
                return True
            for other_x, other_y, other_size in candidates:
                if not 0.6 <= size / other_size <= 1.67:
                    continue
                dx, dy = abs(center[0] - other_x), abs(center[1] - other_y)
                tolerance = max(size, other_size) * 0.7
                if ((size <= dx <= max(size, other_size) * 3 and dy <= tolerance + dx * 0.05)
                        or (size <= dy <= max(size, other_size) * 3 and dx <= tolerance + dy * 0.05)):
                    return True
            candidates.append((*center, size))
    return False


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


def frame_ink(image, light_only=False):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    margin = 10 if light_only else 5
    if min(gray.shape) <= margin * 2:
        return None
    ink = ((gray < 225) & (gray >= 120) if light_only else gray < 225).astype(np.float32)
    ink[:margin, :] = ink[-margin:, :] = 0
    ink[:, :margin] = ink[:, -margin:] = 0
    return ink


def estimate_rows_without_horizontal_lines(ink):
    """太い横罫線が行の周期を隠している場合に再推測する。"""
    binary = ink.astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, ink.shape[1] // 8), 1))
    lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    if not np.any(lines):
        return None
    vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(3, ink.shape[0] // 4)))
    vertical_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, vertical_kernel)
    lines = cv2.max(lines, vertical_lines)
    lines = cv2.dilate(lines, np.ones((3, 3), np.uint8))
    projection = cv2.subtract(binary, lines).sum(axis=1)
    max_count = min(100, ink.shape[0] // 10)
    rows = estimate_grid_count(projection, max_count)
    centers = estimate_projection_centers(projection, max_count)
    if rows is None or centers is None or rows != len(centers):
        return None
    return rows


def estimate_row_centers(image, row_count):
    for light_only in (False, True):
        ink = frame_ink(image, light_only=light_only)
        if ink is not None:
            centers = estimate_projection_centers(ink.sum(axis=1), min(100, ink.shape[0] // 10))
            if centers is not None and len(centers) == row_count:
                return centers
    return None


def estimate_projection_centers(projection, max_count):
    """多少不均一でも、安定して検出できる周期的なピークの位置を返す。"""
    spectrum = np.abs(np.fft.rfft(projection))
    upper = min(max_count, len(spectrum) - 1)
    if upper < 3 or spectrum[0] == 0:
        return None
    frequency = int(np.argmax(spectrum[2:upper + 1])) + 2
    if frequency < 3 or spectrum[frequency] < spectrum[0] * 0.1:
        return None

    spacing = len(projection) / frequency
    smoothed = gaussian_filter1d(projection, sigma=max(1, spacing * 0.06))
    prominence = smoothed.max() - smoothed.min()
    peaks, _ = find_peaks(smoothed, distance=max(1, spacing * 0.6), prominence=prominence * 0.1)
    strong_peaks, _ = find_peaks(smoothed, distance=max(1, spacing * 0.6), prominence=prominence * 0.2)
    if (len(peaks) < 3 or len(peaks) > max_count or abs(len(peaks) - frequency) > 1
            or not np.array_equal(peaks, strong_peaks)):
        return None

    gaps = np.diff(peaks)
    median_gap = np.median(gaps)
    if (np.min(gaps) < median_gap * 0.55 or np.max(gaps) > median_gap * 1.5
            or peaks[0] > median_gap or len(projection) - 1 - peaks[-1] > median_gap):
        return None
    return peaks


def estimate_grid_count(projection, max_count):
    """射影の周期が明瞭な場合のみ、行数または列数を返す。"""
    coefficients = np.fft.rfft(projection)
    spectrum = np.abs(coefficients)
    upper = min(max_count, len(spectrum) - 1)
    if upper < 2 or spectrum[0] == 0:
        return None
    candidates = spectrum[2:upper + 1]
    best = int(np.argmax(candidates))
    peak = candidates[best]
    runner_up = np.max(np.delete(candidates, best)) if len(candidates) > 1 else 0
    if peak < spectrum[0] * 0.1 or peak < runner_up * 1.25:
        return None
    count = best + 2
    if coefficients[count].real > -0.35 * peak:
        return None
    cell_ink = np.array([cell.sum() for cell in np.array_split(projection, count)])
    if np.count_nonzero(cell_ink >= cell_ink.mean() * 0.1) < count * 0.75:
        return None
    return count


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

    # マークの検出
    mark_contours = cv2.findContours(bin_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mark_contours = imutils.grab_contours(mark_contours)
    if len(mark_contours) == 0:
        return [], warped_img

    # 線状の領域を削除
    results = []
    for c in mark_contours:
        (x, y, w, h) = cv2.boundingRect(c)
        ar = w / float(h)
        if const.MARK_MIN_AR < ar < const.MARK_MAX_AR:
            results.append(c)
    mark_contours = results

    if not mark_contours:
        return [], warped_img

    # mark_small_limより小さいマークを削除
    max_area = np.max([cv2.contourArea(c) for c in mark_contours])
    mark_contours = [c for c in mark_contours
                     if cv2.contourArea(c) > max_area * mark_small_lim]

    # マークの並び替え（左上から右下へ）
    mark_contours = sorted(mark_contours,
                           key=lambda contour: (
                               np.mean(contour[:, 0, 1]),
                               np.mean(contour[:, 0, 0]),
                           ))
    return mark_contours, warped_img


def decode_marks(frame_size, mark_list, mark_array_dim, is_double_mark, row_centers=None):
    """
    指定された解答欄の寸法とマークリストに基づいてマークをデコードする。

    Args:
        frame_size (tuple): 解答欄の寸法 (高さ, 幅)。
        mark_list (list): 検出されたマークのリスト、それぞれのマークはその重心で表される。
        mark_array_dim (tuple): マーク配列の寸法 (行, 列)。
        is_double_mark (bool): ダブルマークを許可するかどうかのフラグ。
        row_centers (array | None): 検出された各行の中心位置。

    Returns:
        list: 各行のデコードされたマーク文字列のリスト。ダブルマークが許可されていない場合、
              複数のマークがある行は 'X' でマークされます。
    """

    mark_index = {char: index for index, char in enumerate(const.MARK_LAYOUT)}

    frame_height, frame_width = frame_size
    mark_rows, mark_cols = mark_array_dim
    if mark_rows <= 0 or mark_cols <= 0:
        raise ValueError("mark array dimensions must be positive")
    if mark_cols > len(const.MARK_LAYOUT):
        raise ValueError(
            "mark array has more columns than MARK_LAYOUT entries"
        )
    row_boundaries = None
    if row_centers is not None:
        row_centers = np.asarray(row_centers)
        if (row_centers.ndim != 1 or len(row_centers) != mark_rows
                or not np.all(np.isfinite(row_centers))
                or np.any(row_centers < 0) or np.any(row_centers >= frame_height)
                or np.any(np.diff(row_centers) <= 0)):
            raise ValueError("row centers must be ordered within the frame")
        row_boundaries = (row_centers[:-1] + row_centers[1:]) / 2

    data_list = [""] * mark_rows

    mark_centroid_list = [np.mean(mark, axis=0)[0] for mark in mark_list]
    mark_centroid_list = sorted(mark_centroid_list, key=lambda arg: arg[1])
    for mark in mark_centroid_list:
        x, y = mark
        # マークがどのセルに属するか
        if row_boundaries is None:
            row = min(mark_rows - 1, max(0, int((y/frame_height)*mark_rows)))
        else:
            row = int(np.searchsorted(row_boundaries, y, side="right"))
        col = min(mark_cols - 1, max(0, int((x/frame_width)*mark_cols)))
        if is_double_mark:
            # ダブルマークを許可
            data_list[row] += const.MARK_LAYOUT[col]
        else:
            if data_list[row] == "":
                data_list[row] = const.MARK_LAYOUT[col]
            else:
                data_list[row] = "X"

    # マーク番号の並び替え("X"が含まれている場合はそのまま)
    return ["X" if "X" in data else ''.join(sorted(data, key=lambda arg: mark_index[arg]))
            for data in data_list]


if __name__ == "__main__":
    main()