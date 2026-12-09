# Exercises reading order on controlled pages and checks the rotation retry without loading TrOCR.

import numpy as np
import pymupdf
from PIL import Image

from lecturelens.services import handwriting
from lecturelens.services.handwriting_layout import ordered_regions


# Check where each marked source position appears in the returned reading sequence.
def order_at(regions, positions):
    return [
        next(
            index
            for index, region in enumerate(regions)
            if region.left <= x < region.right and region.top <= y < region.bottom
        )
        for x, y in positions
    ]


def test_orders_columns_under_a_page_wide_heading():
    ink = np.zeros((500, 800), dtype=bool)
    ink[38:55, 148:650] = True
    for y in (140, 182, 224, 266):
        ink[y : y + 12, 64:335] = True
        ink[y : y + 12, 468:740] = True
    ink[391:403, 184:618] = True
    blank = np.zeros_like(ink)

    regions, uncertain, split_labels = ordered_regions(ink, blank, blank, 14)

    assert order_at(
        regions, [(410, 46), (180, 144), (180, 270), (540, 144), (540, 270), (410, 396)]
    ) == [0, 1, 1, 2, 2, 3]
    assert uncertain
    assert not split_labels


def test_reads_table_cells_row_by_row_between_heading_and_footer():
    ink = np.zeros((420, 580), dtype=bool)
    horizontal, vertical = np.zeros_like(ink), np.zeros_like(ink)
    for y in (100, 178, 256, 332):
        horizontal[y, 60:505] = True
    for x in (60, 210, 355, 504):
        vertical[100:333, x] = True
    ink[30:43, 110:460] = True
    ink[371:381, 65:470] = True
    centers = []
    for y in (140, 218, 295):
        for x in (125, 275, 400):
            ink[y : y + 10, x : x + 25] = True
            centers.append((x + 2, y + 2))

    regions, uncertain, split_labels = ordered_regions(ink, horizontal, vertical, 13)

    assert order_at(regions, [(115, 36), *centers, (69, 376)]) == list(range(11))
    assert not any(region.irregular_cell for region in regions)
    assert uncertain
    assert not split_labels


def test_disconnected_boxes_are_diagram_labels_not_table_cells():
    ink = np.zeros((480, 580), dtype=bool)
    horizontal, vertical = np.zeros_like(ink), np.zeros_like(ink)
    positions = [(48, 88), (335, 88), (48, 270), (335, 270)]
    for x, y in positions:
        horizontal[y, x : x + 181] = True
        horizontal[y + 90, x : x + 181] = True
        vertical[y : y + 91, x] = True
        vertical[y : y + 91, x + 180] = True
        ink[y + 22 : y + 35, x + 22 : x + 120] = True
    horizontal[134, 228:336] = True
    ink[395:410, 80:490] = True

    regions, uncertain, split_labels = ordered_regions(ink, horizontal, vertical, 14)

    assert order_at(
        regions, [(x + 28, y + 25) for x, y in positions] + [(110, 405)]
    ) == list(range(5))
    assert uncertain
    assert not split_labels


def test_sideways_ocr_reuses_the_winning_decoded_lines(monkeypatch):
    first = [Image.new("RGB", (width, 5)) for width in range(20, 26)]
    flipped = [Image.new("RGB", (width, 5)) for width in range(40, 46)]
    layout = iter(((first, False), (flipped, False)))
    monkeypatch.setattr(handwriting, "deskew_angle", lambda strength: (90, True))
    monkeypatch.setattr(handwriting, "line_images", lambda strength: next(layout))
    batches = []

    def recognize(crops):
        widths = [crop.width for crop in crops]
        batches.append(widths)
        return [
            (f"Recognized line {width}", 0.98 if width >= 40 else 0.1)
            for width in widths
        ]

    monkeypatch.setattr(handwriting, "read_lines", recognize)
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=80, height=60)
        result = handwriting.recognize_page(page)

    # Confirm the chosen orientation’s first four lines are kept without decoding them again.
    assert batches == [[20, 21, 22, 23], [40, 41, 42, 43], [44, 45]]
    assert result.text.splitlines() == [
        f"Recognized line {width}" for width in range(40, 46)
    ]
    assert not result.needs_review


def test_merges_table_cells_only_in_a_row_without_a_divider():
    ink = np.zeros((430, 600), dtype=bool)
    horizontal, vertical = np.zeros_like(ink), np.zeros_like(ink)
    for y in (48, 115, 225, 295):
        horizontal[y, 45:546] = True
    vertical[48:296, (45, 545)] = True
    vertical[115:208, 240] = True
    vertical[225:296, 240] = True
    ink[72:89, 115:472] = True
    for y in (146, 252):
        ink[y : y + 13, 68:210] = True
        ink[y : y + 13, 264:485] = True

    regions, uncertain, split_labels = ordered_regions(ink, horizontal, vertical, 16)

    assert order_at(
        regions, [(125, 78), (360, 78), (86, 150), (280, 150), (86, 258), (280, 258)]
    ) == [0, 0, 1, 2, 3, 4]
    assert all(region.irregular_cell for region in regions)
    assert uncertain
    assert not split_labels


def test_isolates_open_diagram_labels_and_retains_spatial_order():
    ink = np.zeros((450, 610), dtype=bool)
    horizontal, vertical = np.zeros_like(ink), np.zeros_like(ink)
    for left, right in ((50, 230), (330, 545)):
        horizontal[80, left : right + 1] = True
        horizontal[205, left : right + 1] = True
        vertical[80:206, left] = True
        ink[109:123, left + 30 : right - 18] = True
        ink[151:163, left + 30 : right - 33] = True
    horizontal[141, 231:330] = True
    ink[310:326, 120:490] = True

    regions, uncertain, split_labels = ordered_regions(ink, horizontal, vertical, 14)

    assert order_at(
        regions, [(89, 112), (89, 155), (375, 112), (375, 155), (155, 315)]
    ) == [0, 0, 1, 1, 2]
    assert uncertain
    assert not split_labels


def test_recovers_close_lines_with_distinct_component_centers():
    votes = np.zeros(160, dtype=float)
    votes[[44, 45, 46, 59, 60, 61, 105, 106, 107]] = (8, 19, 8, 7, 18, 8, 9, 22, 7)

    peaks, close_lines = handwriting.line_peaks(votes, 21)

    assert peaks.tolist() == [45, 60, 106]
    assert close_lines == {45, 60}


def test_flags_lost_text_when_too_many_lines_are_discarded(monkeypatch):
    lines = [Image.new("RGB", (48, 15))] * 9
    monkeypatch.setattr(handwriting, "deskew_angle", lambda strength: (0, False))
    monkeypatch.setattr(handwriting, "line_images", lambda strength: (lines, False))
    monkeypatch.setattr(
        handwriting,
        "read_lines",
        lambda crops: [("Recognized text", 0.98)] * 7 + [("Unreliable text", 0.55)] * 2,
    )
    with pymupdf.open() as pdf:
        result = handwriting.recognize_page(pdf.new_page(width=80, height=60))

    assert len(result.text.splitlines()) == 7
    assert result.needs_review


def test_uses_short_divider_detected_inside_an_irregular_table_row():
    ink = np.zeros((430, 600), dtype=bool)
    horizontal, vertical = np.zeros_like(ink), np.zeros_like(ink)
    for y in (48, 115, 225, 295):
        horizontal[y, 45:546] = True
    vertical[48:296, (45, 545)] = True
    vertical[48:225, 240] = True
    for y in (70, 146, 252):
        ink[y : y + 13, 68:210] = True
        ink[y : y + 13, 264:485] = True
    raw_ink = ink | horizontal | vertical
    raw_ink[242:295, 240] = True

    regions, _, _ = ordered_regions(ink, horizontal, vertical, 16, ink=raw_ink)

    assert order_at(
        regions, [(86, 75), (280, 75), (86, 150), (280, 150), (86, 258), (280, 258)]
    ) == [0, 1, 2, 3, 4, 5]


def test_uses_repeated_line_spacing_to_join_strokes_from_the_same_line():
    votes = np.zeros(650, dtype=float)
    votes[[135, 167, 198, 229, 283, 349, 414, 476, 532]] = 15

    peaks, close_lines = handwriting.line_peaks(votes, 23)

    assert peaks.tolist() == [151, 213, 283, 349, 414, 476, 532]
    assert close_lines == {151, 213}


def test_short_note_uses_ink_contrast_instead_of_white_page_margins():
    strength = np.zeros((420, 1000), dtype=np.int16)
    for x in range(250, 550, 18):
        strength[200:218, x : x + 8] = 110

    lines, uncertain = handwriting.line_images(strength)
    assert len(lines) == 1
    assert not uncertain

    lines, uncertain = handwriting.line_images(strength // 7)
    assert len(lines) == 1
    assert uncertain
