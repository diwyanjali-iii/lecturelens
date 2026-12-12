# Exercises reading order on controlled pages and checks the rotation retry without loading TrOCR.

import numpy as np
import pymupdf
import pytest
from PIL import Image, ImageDraw

from lecturelens.services import handwriting
from lecturelens.services.handwriting_layout import (
    Region,
    ordered_regions,
    unruled_table_layout,
    unruled_table_order,
)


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


def test_unruled_cells_keep_their_rows_and_surrounding_text():
    # This is the column-major sequence either recognizer can return.
    boxes = [
        Region(12, 31, 32, 680),
        Region(100, 123, 60, 245),
        Region(153, 176, 62, 278),
        Region(205, 226, 54, 250),
        Region(101, 128, 412, 492),
        Region(146, 170, 417, 551),
        Region(209, 228, 410, 502),
        Region(314, 338, 30, 620),
    ]
    assert unruled_table_order(boxes) == [0, 1, 4, 2, 5, 3, 6, 7]
    row_order = [boxes[index] for index in (0, 1, 4, 2, 5, 3, 6, 7)]
    assert unruled_table_layout(row_order) == (list(range(len(boxes))), True)
    missing_cell = [
        *boxes[:3],
        Region(257, 278, 54, 250),
        *boxes[4:6],
        boxes[6],
        Region(261, 281, 412, 505),
        boxes[-1],
    ]
    assert unruled_table_order(missing_cell) == [0, 1, 4, 2, 5, 6, 3, 7, 8]
    # Equally wide columns with the same baselines can be ordinary prose.
    prose = (
        boxes[:1]
        + [Region(box.top, box.bottom, box.left, box.left + 275) for box in boxes[1:-1]]
        + boxes[-1:]
    )
    assert unruled_table_order(prose) == list(range(len(prose)))
    assert not unruled_table_layout(prose)[1]


def test_vision_orders_unruled_observations_without_changing_their_confidence():
    from lecturelens.services.vision_ocr import _lecture_lines

    lines = [
        ("Name", 0.10, 0.20, 0.92),
        ("Date", 0.10, 0.27, 0.78),
        ("Fee", 0.10, 0.34, 0.87),
        ("Text", 0.55, 0.205, 0.93),
        ("May 10", 0.55, 0.265, 0.88),
        ("£15", 0.55, 0.34, 0.41),
    ]
    observations = [
        {
            "text": text,
            "x": x,
            "y": y,
            "confidence": confidence,
            "width": 0.09,
            "height": 0.028,
        }
        for text, x, y, confidence in lines
    ]
    recognized = _lecture_lines(observations, (950, 950))
    assert [(line.text, line.confidence) for line in recognized] == [
        (lines[i][0], lines[i][3]) for i in (0, 3, 1, 4, 2, 5)
    ]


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
        result = handwriting.recognize_with_trocr(page)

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
        result = handwriting.recognize_with_trocr(pdf.new_page(width=80, height=60))

    assert len(result.text.splitlines()) == 7
    assert result.needs_review


@pytest.mark.parametrize(
    ("small_crops", "rejected_count", "uncertain", "needs_review"),
    [
        (True, 2, False, False),
        (False, 2, False, True),
        (True, 2, True, True),
        (True, 24, False, True),
    ],
)
def test_review_discounts_sparse_rejected_crops_only_on_simple_pages(
    monkeypatch, small_crops, rejected_count, uncertain, needs_review
):
    full = Image.new("RGB", (160, 24), "white")
    ImageDraw.Draw(full).rectangle((4, 4, 140, 19), fill="black")
    sparse = Image.new("RGB", full.size, "white")
    ImageDraw.Draw(sparse).rectangle((4, 4, 25, 9), fill="black")
    crops = [full] * 5 + [sparse if small_crops else full] * rejected_count
    monkeypatch.setattr(handwriting, "deskew_angle", lambda strength: (0, False))
    monkeypatch.setattr(handwriting, "line_images", lambda strength: (crops, uncertain))
    monkeypatch.setattr(
        handwriting,
        "read_lines",
        lambda lines: (
            [("Recognized text", 0.92)] * 5 + [("Unreadable", 0.35)] * rejected_count
        ),
    )
    with pymupdf.open() as pdf:
        result = handwriting.recognize_with_trocr(pdf.new_page(width=80, height=60))

    assert result.needs_review is needs_review
    assert result.text.splitlines() == ["Recognized text"] * 5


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


def test_reads_stacked_tables_with_different_columns_in_page_order():
    ink = np.zeros((630, 620), dtype=bool)
    horizontal, vertical = np.zeros_like(ink), np.zeros_like(ink)
    positions = [(190, 30)]
    ink[26:39, 150:485] = True
    for xs, ys in (
        ((45, 210, 536), (80, 156, 233)),
        ((68, 343, 566), (343, 420, 500)),
    ):
        if ys[0] > 300:
            ink[280:292, 150:485] = True
            positions.append((190, 286))
        for y in ys:
            horizontal[y, xs[0] : xs[-1] + 1] = True
        for x in xs:
            vertical[ys[0] : ys[-1] + 1, x] = True
        for y in ys[:-1]:
            for x in xs[:-1]:
                ink[y + 29 : y + 43, x + 20 : x + 88] = True
                positions.append((x + 36, y + 35))

    regions, uncertain, split_labels = ordered_regions(ink, horizontal, vertical, 14)

    assert order_at(regions, positions) == list(range(len(positions)))
    assert regions[1].left == 45
    assert regions[6].left == 68
    assert uncertain
    assert not split_labels


def test_keeps_tall_diagram_box_together_next_to_two_short_boxes():
    ink = np.zeros((590, 660), dtype=bool)
    horizontal, vertical = np.zeros_like(ink), np.zeros_like(ink)
    for bounds in [(65, 100, 280, 455), (365, 105, 605, 220), (365, 290, 605, 427)]:
        left, top, right, bottom = bounds
        horizontal[[top, bottom], left : right + 1] = True
        vertical[top : bottom + 1, [left, right]] = True
        ink[top + 26 : top + 39, left + 25 : right - 25] = True
    ink[340:356, 100:239] = True
    ink[25:41, 115:480] = True
    ink[480:494, 124:489] = True
    horizontal[150, 280:365] = True

    regions, uncertain, split_labels = ordered_regions(ink, horizontal, vertical, 14)

    assert order_at(
        regions, [(156, 30), (145, 132), (145, 348), (413, 138), (413, 319), (200, 489)]
    ) == [0, 1, 1, 2, 3, 4]
    assert uncertain
    assert not split_labels


def test_keeps_column_order_through_a_spanning_section_heading():
    ink = np.zeros((620, 720), dtype=bool)
    for y in (35, 272, 539):
        ink[y : y + 15, 110:601] = True
    for y in (106, 140, 170, 340, 374, 407):
        ink[y : y + 13, 43:304] = True
        ink[y : y + 13, 422:667] = True
    blank = np.zeros_like(ink)

    regions, _, _ = ordered_regions(ink, blank, blank, 14)

    assert order_at(
        regions,
        [
            (250, 41),
            (64, 110),
            (64, 175),
            (442, 110),
            (442, 175),
            (250, 278),
            (64, 346),
            (64, 411),
            (442, 346),
            (442, 411),
            (250, 545),
        ],
    ) == [0, 1, 1, 2, 2, 3, 4, 4, 5, 5, 6]


def test_batches_similar_crops_without_changing_reading_order(monkeypatch):
    from types import SimpleNamespace

    import torch

    widths = [15, 2, 14, 3, 13, 4, 12, 5, 11, 6, 10, 7, 9, 8]
    batches = []

    class Processor:
        tokenizer = SimpleNamespace(all_special_ids=[0])

        def __call__(self, *, images, return_tensors):
            ids = [image.width for image in images]
            batches.append(ids)
            return SimpleNamespace(pixel_values=torch.tensor(ids))

        def batch_decode(self, sequences, *, skip_special_tokens):
            return [f"Line {token}" for _, token in sequences.tolist()]

    class Model:
        def generate(self, ids, **kwargs):
            return SimpleNamespace(
                sequences=torch.stack((torch.zeros_like(ids), ids), dim=1),
                scores=[torch.nn.functional.one_hot(ids, num_classes=16).float()],
            )

    monkeypatch.setattr(
        handwriting, "handwriting_model", lambda device: (Processor(), Model())
    )
    monkeypatch.setattr(handwriting, "handwriting_device", lambda: "cpu")
    results = handwriting.read_lines([Image.new("RGB", (width, 5)) for width in widths])

    assert batches == [list(range(2, 10)), list(range(10, 16))]
    assert [text for text, _ in results] == [f"Line {width}" for width in widths]


def test_retries_metal_failure_on_cpu_and_keeps_later_pages_on_cpu(monkeypatch):
    import torch

    attempted = []
    monkeypatch.setattr(handwriting, "_metal_failed", False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)

    def recognize(crops, device):
        attempted.append(device)
        if device == "mps":
            raise RuntimeError("Metal failed")
        return [("recognized line", 0.95)] * len(crops)

    monkeypatch.setattr(handwriting, "read_lines_on_device", recognize)
    for _ in range(2):
        assert handwriting.read_lines([Image.new("RGB", (48, 15))]) == [
            ("recognized line", 0.95)
        ]
    assert attempted == ["mps", "cpu", "cpu"]


def test_handwriting_prefers_native_results_and_falls_back_when_empty(monkeypatch):
    page = object()
    monkeypatch.setattr(handwriting, "page_ink", lambda page: np.zeros((100, 100)))
    layout = handwriting.LineLayout(
        [Image.new("RGB", (40, 10))], [Region(10, 20, 10, 50)], False
    )
    monkeypatch.setattr(handwriting, "_line_layout", lambda ink: layout)
    monkeypatch.setattr(
        handwriting,
        "recognize_lines",
        lambda page: [
            handwriting.VisionLine(
                "Native result with an intact printed or handwritten line.",
                0.96,
                (0.10, 0.20, 0.10, 0.50),
            )
        ],
    )
    monkeypatch.setattr(
        handwriting,
        "recognize_with_trocr",
        lambda page: handwriting.HandwritingResult("Fallback text", True),
    )
    assert handwriting.recognize_page(page) == handwriting.HandwritingResult(
        "Native result with an intact printed or handwritten line.", False
    )
    monkeypatch.setattr(handwriting, "recognize_lines", lambda page: [])
    assert handwriting.recognize_page(page).text == "Fallback text"


def test_vision_review_checks_cell_coverage_even_when_line_counts_agree():
    shape = (100, 100)
    layout = handwriting.LineLayout(
        [Image.new("RGB", (20, 10)) for _ in range(4)] + [Image.new("RGB", (2, 2))],
        [
            Region(10, 20, 10, 30),
            Region(10, 20, 50, 70),
            Region(30, 40, 10, 30),
            Region(30, 40, 50, 70),
            Region(45, 47, 45, 47),
        ],
        True,
        unruled_table=True,
    )
    readings = [
        handwriting.VisionLine(
            "Recognized text", 1.0, (top, top + 0.1, left, left + 0.2)
        )
        for top in (0.1, 0.3)
        for left in (0.1, 0.5)
    ]
    assert not handwriting._vision_layout_needs_review(layout, readings, shape)

    # A duplicate observation preserves the count while leaving a cell unread.
    duplicate = [*readings[:3], readings[2]]
    assert handwriting._vision_layout_needs_review(layout, duplicate, shape)

    weak_readings = [
        handwriting.VisionLine(line.text, 0.5, line.bounds) for line in readings
    ]
    assert handwriting._vision_layout_needs_review(layout, weak_readings, shape)


def test_vision_cleanup_preserves_short_diagram_labels_and_body_text():
    from lecturelens.services.vision_ocr import _lecture_lines

    def line(text, x, y):
        return {
            "text": text,
            "confidence": 0.93,
            "x": x,
            "y": y,
            "width": 0.09,
            "height": 0.028,
        }

    result = _lecture_lines(
        [
            line("Questien No", 0.20, 0.09),
            line("Exam No", 0.43, 0.08),
            line("686911 616031", 0.52, 0.105),
            line("Task 01", 0.18, 0.15),
            line("PC 20", 0.33, 0.52),
            line("A", 0.45, 0.53),
            line("Core Switch", 0.61, 0.54),
            line("Page no longer fits on screen", 0.31, 0.81),
            line("Relevant footnote", 0.32, 0.95),
            line("Scanned with", 0.90, 0.95),
            line("CS CamScanner", 0.91, 0.975),
        ],
        (800, 800),
    )
    assert [line.text for line in result] == [
        "Task 01",
        "PC 20",
        "A",
        "Core Switch",
        "Page no longer fits on screen",
        "Relevant footnote",
    ]


def test_vision_preprocessing_suppresses_pale_ink_only_on_strong_scans():
    from io import BytesIO

    from PIL import ImageDraw

    from lecturelens.services.vision_ocr import _foreground_scan

    for darkness in (75, 150):
        scan = Image.new("RGB", (100, 100), "white")
        draw = ImageDraw.Draw(scan)
        draw.rectangle((20, 20, 35, 30), fill=(darkness,) * 3)
        draw.rectangle((20, 40, 35, 50), fill=(195,) * 3)
        buffer = BytesIO()
        scan.save(buffer, format="PNG")
        pixmap = pymupdf.Pixmap(buffer.getvalue())
        with Image.open(BytesIO(_foreground_scan(pixmap))) as result:
            mono = result.convert("L")
            assert mono.getpixel((25, 45)) == (255 if darkness == 75 else 195)
            assert mono.getpixel((25, 25)) < 155
