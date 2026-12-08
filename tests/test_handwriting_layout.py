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
