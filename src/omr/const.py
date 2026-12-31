# Copyright (c) 2024 Tomoya Konishi
# SPDX-License-Identifier: MIT
PDF_JPEG_QUALITY = 85

OMR_IMAGE_PROCESSING_WIDTH = 2000
IGNORE_FRAMES_SMALLER_THAN = 0.02

DEFAULT_MARK_SMALL_LIM = 0.4
# Mark aspect ratio limits.
MARK_MIN_AR = 0.5
MARK_MAX_AR = 2.0

MARK_LAYOUT = ("1", "2", "3", "4", "5", "6", "7", "8", "9", "0")

CSV_FILE_ICON = """
<svg xmlns="http://www.w3.org/2000/svg" width="30" height="36" viewBox="0 0 30 36"
     role="img" aria-label="CSV spreadsheet file">
  <path d="M5 1h13l7 7v27H5z" fill="#e8f5e9" stroke="#188038" stroke-width="2"/>
  <path d="M18 1v7h7" fill="#c8e6c9" stroke="#188038" stroke-width="2"/>
  <rect x="8" y="13" width="14" height="17" rx="1" fill="#188038"/>
  <path d="M8 18.5h14M8 24h14M15 13v17" fill="none" stroke="#fff" stroke-width="1"/>
</svg>
"""

PDF_FILE_ICON = """
<svg xmlns="http://www.w3.org/2000/svg" width="30" height="36" viewBox="0 0 30 36"
     role="img" aria-label="PDF file">
  <path d="M5 1h13l7 7v27H5z" fill="#fce8e6" stroke="#d93025" stroke-width="2"/>
  <path d="M18 1v7h7" fill="#f4c7c3" stroke="#d93025" stroke-width="2"/>
  <rect x="7" y="15" width="16" height="11" rx="2" fill="#d93025"/>
  <text x="15" y="23" text-anchor="middle" fill="#fff"
        font-family="Arial, sans-serif" font-size="7" font-weight="bold">PDF</text>
</svg>
"""
