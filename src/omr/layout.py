import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from . import const


def frame_ink(image, light_only=False, threshold=225):
    """枠端を除いたインクマスクを返す。"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    margin = 10 if light_only else 5
    if min(gray.shape) <= margin * 2:
        return None
    ink = ((gray < threshold) & (gray >= 120)
           if light_only else gray < threshold).astype(np.float32)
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
