# Copyright (c) 2024 Tomoya Konishi
# SPDX-License-Identifier: MIT
import streamlit as st
import numpy as np
import pandas as pd
import pymupdf
import cv2
from cv2 import aruco
import imutils
from imutils.perspective import four_point_transform
import re
import base64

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
    st.markdown(const.STYLE, unsafe_allow_html=True)
    st.title('st-OMR - マークシートリーダー')

    st.sidebar.write("## ● マークシート")
    file_path = st.sidebar.file_uploader("PDFファイル", type="pdf",
    help = "マークシートをスキャンしたカラーPDFファイルをアップロードしてください。")

    if not file_path:
        # st.sidebar.write("マークシートを読み込んでください")
        st.info("マークシートを読み込んでください", icon="ℹ️")
        return
    else:
        try:
            if st.session_state.file_path != file_path:
                st.cache_data.clear()
        except AttributeError:
            pass

        st.session_state.file_path = file_path

        pdf_document = pymupdf.open(stream=file_path.getvalue(), filetype="pdf")
        pdf_max_page = pdf_document.page_count
        if pdf_max_page > 1:
            page = st.sidebar.slider('ページ選択 [←] [→]', 1, pdf_max_page, 1,
                                     help = """
                                     プレビューのページを選択します。\n                                     
                                     [←] [→] キーでもページ移動可能です。""")
        else:
            page = 1

        # do_omr()の @st.cache_data を正常に動作させるために追加
        config["page"] = page

        img_width = st.sidebar.slider('表示サイズ', 0, 1000, 500, step=10,
                                      help = "プレビュー画像の表示サイズを調整します。")

    st.sidebar.write("## ● マーク検出設定")
    if st.sidebar.checkbox('画像2値化閾値の自動設定', value=True, help = "チェックをはずすとスライダーで設定可能"):
        config["threshold"] = 0
    else:
        config["threshold"] = st.sidebar.slider('2値化閾値', 0, 255, 170,
        help = "画像2値化の閾値を設定します。"
               "値が大きいほど、より多くのマークを認識しますが、"
               "その分ノイズも拾いやすくなります。")

    if st.sidebar.checkbox('小さいマークを自動で除外', value=True, help = "チェックをはずすとスライダーで設定可能"):
        config["mark_small_lim"] = 0.4
    else:
        config["mark_small_lim"] = st.sidebar.slider('許容するサイズ比（小マーク/大マーク）', 0.0, 1.0, const.DEFAULT_MARK_SMALL_LIM, step=0.05,
        help = "小さいマークを除外するための閾値を設定します。"
                "値が大きいほど、より多くの小さいマークが除外されるようになります。")

    config["is_double_mark"] = st.sidebar.checkbox('ダブルマークを許可', value=True,
    help = "ダブルマークの取り扱いを設定します。"
           "許可しない場合、ダブルマークは'X'として記録されます。")

    image = get_image_from_pdf(pdf_document, page)
    layout_source = (file_path.file_id, page)
    if st.session_state.get("layout_source") != layout_source:
        dimensions = estimate_frame_dimensions(image)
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
    if not re.fullmatch(r'\s*\(\d+[x,]\d+\)(?:\s*,\s*\(\d+[x,]\d+\))*\s*', str_dimensions):
        st.sidebar.error("マーク数を (行x列), (行x列) の形式で入力してください。")
        st.stop()
    matches = re.findall(r'\((\d+)[x,](\d+)\)', str_dimensions)
    config["dim_list"] = [(int(x), int(y)) for x, y in matches]
    if any(rows <= 0 or cols <= 0 or cols > len(const.MARK_LAYOUT)
           for rows, cols in config["dim_list"]):
        st.sidebar.error(f"行数は1以上、列数は1〜{len(const.MARK_LAYOUT)}で入力してください。")
        st.stop()

    # 処理開始
    download_button = st.sidebar.button("全てのシートを一括処理 🚀")

    if download_button:
        data_list, image_list = do_pdf_omr(pdf_document, config)

        # CSVファイルの作成
        csv = pd.DataFrame(data_list).to_csv(index=False)
        csv_b64 = base64.b64encode(csv.encode()).decode()

        # PDFファイルの作成
        pdf_doc = pymupdf.open()
        for image in image_list:
            _, jpg_buf = cv2.imencode(".jpg", image, (cv2.IMWRITE_JPEG_QUALITY, const.PDF_JPEG_QUALITY))
            page = pdf_doc.new_page()
            page.insert_image(page.rect, stream=jpg_buf.tobytes())
        pdf_b64 = base64.b64encode(pdf_doc.tobytes()).decode()

        st.success("全てのシートの読み取りが完了しました", icon="✅")
        st.balloons()

        # ダウンロードリンクの表示
        threshold = "auto" if config["threshold"] == 0 else config["threshold"]
        st.markdown(const.RESULTS
                    .format(csv_b64=csv_b64,
                            csv_name=file_path.name.replace(".pdf", f"_OMR{threshold}_{config['mark_small_lim']}.csv"),
                            pdf_b64=pdf_b64,
                            pdf_name=file_path.name.replace(".pdf", f"_OMR{threshold}_{config['mark_small_lim']}.pdf")),
                    unsafe_allow_html=True)

        st.button('戻る')
    else:
        # プレビュー
        table, img = do_omr(image, config)

        # 加工済み画像の表示
        st.write("### マーク検出結果プレビュー")
        st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), width=img_width)

        # 結果の表示
        st.write("### マーク読み取り結果")
        df = create_results_dataframe(table)
        st.dataframe(df)


@st.cache_data
def do_pdf_omr(_pdf_document, config):
    """
    PDFドキュメントの全ページに対してOMR（光学マーク認識）を実行します。

    Args:
        _pdf_document (fitz.Document): PDFドキュメントオブジェクト。
        config (dict): OMR処理の設定を含む辞書。

    Returns:
        tuple: 以下を含むタプル:
            - list: 各ページのデコードされたマークのリスト。
            - list: 各ページの処理された画像のリスト。
    """
    data_list = []
    image_list = []

    st.html("<br/>")
    my_bar = st.progress(0.0, "Operation in progress...")
    for page in range(1, _pdf_document.page_count+1):
        image = get_image_from_pdf(_pdf_document, page)
        config["page"] = page
        table_list, img = do_omr(image, config)
        # 1次元リストに変換
        table_list = [item for sublist in table_list for item in sublist]
        data_list.append(table_list)
        image_list.append(img)
        message = "Operation in progress... (page {}/{})".format(page, _pdf_document.page_count)
        my_bar.progress(float(page / _pdf_document.page_count), message)

    my_bar.progress(1.0, "Operation in progress...")
    my_bar.empty()
    return data_list, image_list


@st.cache_data
def do_omr(_image, config):
    """
    画像に対してOMR（光学マーク認識）を実行します。

    Args:
        _image (numpy.ndarray): 入力画像。
        config (dict): OMR処理の設定を含む辞書。

    Returns:
        tuple: 以下を含むタプル:
            - list: 各フレームのデコードされたマークのリスト。
            - numpy.ndarray: 処理された画像。
    """
    # 処理開始
    table_list = []
    img = correct_tilt(_image)
    frame_list = find_frames(img)

    if len(frame_list) == 0:
        st.error("解答枠が検出できませんでした", icon="❌")
        st.stop()

    for i, frame in enumerate(frame_list):
        mark_list, frame_img = find_marks(img, frame, config["threshold"], config["mark_small_lim"])

        try:
            _ = config["dim_list"][i]
        except IndexError:
            st.error("検出した解答枠の数（{}）に対してマーク数設定 (nxm) の数（{}）が不足しています"
                       .format(len(frame_list), len(config["dim_list"])), icon="❌")
            st.stop()

        frame_width  = np.max(frame[:,0]) - np.min(frame[:,0])
        frame_height = np.max(frame[:,1]) - np.min(frame[:,1])
        data = decode_marks((frame_height, frame_width), mark_list, config["dim_list"][i], config["is_double_mark"])
        table_list.append(data)

        # 検出したマークの描画
        frame_origin = (np.min(frame[:,0]), np.min(frame[:,1]))
        for mark in mark_list:
            for pt in mark:
                pt[0] += frame_origin

            cv2.drawContours(img, [mark], -1, (0, 0, 255), 2)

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

    # https://note.com/jolly_ixia1223/n/n499b3480fedc
    # https://qiita.com/inoshun/items/ded26487bf0065794d2c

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

    if my_img.is_binary_image(img):
        st.warning("2値化された画像です。なるべくカラーで読み込んでください。", icon="⚠️")

    elif my_img.is_gray_image(img):
        st.warning("グレースケール画像です。なるべくカラーで読み込んでください。", icon="⚠️")
        # st.warning("グレースケール画像です。なるべくカラーで読み込んでください。", icon=":material/warning:")

    # elif my_img.is_color_image(img):
    #    st.write("カラー画像です。")

    width = const.OMR_IMAGE_PROCESSING_WIDTH
    img = cv2.resize(img, (int(img.shape[1]*width/img.shape[0]), width))

    return img


def correct_tilt(img):
    ### 画像の傾き補正
    # https://note.com/bibinbeef/n/ne399c766d9d5
    frame_list = find_frames_orig(img)
    if len(frame_list) > 0:
        max_frame = sorted(frame_list, key=cv2.contourArea, reverse=True)[0]
        rect = cv2.minAreaRect(max_frame)
        rot_theta = rect[-1]
        if rot_theta < -45:
            rot_theta = 90 + rot_theta
        img = imutils.rotate(img, -rot_theta)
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


def find_frames_orig(img):
    ### フレーム(マーク領域)の検出

    # img = cv2.blur(img, (5, 5))

    # kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    # img = cv2.morphologyEx(img, cv2.MORPH_CLOSE, kernel, iterations=5)

    ksize = 1
    img = cv2.medianBlur(img, ksize)

    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = cv2.GaussianBlur(img, (5, 5), 5)
    edged = imutils.auto_canny(img)

    frame_contours = cv2.findContours(edged.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    frame_contours = imutils.grab_contours(frame_contours)
    cnt_list = []

    if len(frame_contours) > 0:
        for c in frame_contours:
            # 小さい領域は無視
            if cv2.contourArea(c) < img.shape[0] * img.shape[1] * const.IGNORE_FRAMES_SMALLER_THAN:
                continue

            peri = cv2.arcLength(c, True)
            approx = cv2.approxPolyDP(c, 0.02 * peri, True)
            if len(approx) == 4:
                # sort the approx points starting from the top-left
                # x座標とy座標の和が最小の点を左上にする
                w = [i[0][0]+i[0][1] for i in approx]
                idx = w.index(min(w))
                idx_list = list(range(len(w)))
                idx_list = idx_list[idx:] + idx_list[:idx]
                approx = approx[idx_list]
                cnt_list.append(approx.reshape(4, 2))

    cnt_list = sorted(cnt_list,
                      key=lambda contour: (
                          np.min(contour[:, 1]),
                          np.min(contour[:, 0]),
                      ))
    return cnt_list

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


def find_frames(img):
    ### フレーム(マーク領域)の検出
    marker_corners, marker_ids = detect_aruco_markers(img)

    cnt_list = []
    if len(marker_ids):
        marker_positions = {}
        for corners, marker_id in zip(marker_corners, marker_ids.flatten()):
            marker_positions[int(marker_id)] = corners[0]

        marker_pairs = ((1, 2), (3, 4), (5, 6))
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

    if not cnt_list:
        cnt_list = find_frames_orig(img)

    return cnt_list


@st.cache_data
def estimate_frame_dimensions(image):
    """推測できないフレームがある場合はNoneを返す。"""
    image = correct_tilt(image)
    frames = find_frames(image)
    if not frames:
        return None

    dimensions = []
    for frame in frames:
        warped = four_point_transform(image, frame)
        gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
        if min(gray.shape) <= 10:
            return None
        ink = (gray < 225).astype(np.float32)
        ink[:5, :] = ink[-5:, :] = 0
        ink[:, :5] = ink[:, -5:] = 0

        rows = estimate_grid_count(ink.sum(axis=1), min(100, gray.shape[0] // 10))
        cols = estimate_grid_count(ink.sum(axis=0), len(const.MARK_LAYOUT))
        if rows is None or cols is None:
            return None
        dimensions.append((rows, cols))
    return dimensions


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


def decode_marks(frame_size, mark_list, mark_array_dim, is_double_mark):
    """
    指定された解答欄の寸法とマークリストに基づいてマークをデコードする。

    Args:
        frame_size (tuple): 解答欄の寸法 (高さ, 幅)。
        mark_list (list): 検出されたマークのリスト、それぞれのマークはその重心で表される。
        mark_array_dim (tuple): マーク配列の寸法 (行, 列)。
        is_double_mark (bool): ダブルマークを許可するかどうかのフラグ。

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

    data_list = [""] * mark_rows

    mark_centroid_list = [np.mean(mark, axis=0)[0] for mark in mark_list]
    mark_centroid_list = sorted(mark_centroid_list, key=lambda arg: arg[1])
    for mark in mark_centroid_list:
        x, y = mark
        # マークがどのセルに属するか
        row = min(mark_rows - 1, max(0, int((y/frame_height)*mark_rows)))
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