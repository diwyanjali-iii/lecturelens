"""Prepare photographed handwriting for local, line-by-line recognition."""

import logging
from dataclasses import dataclass
from functools import lru_cache
from itertools import pairwise
from statistics import median

import numpy as np
from PIL import Image, ImageFilter, ImageOps
from scipy import ndimage
from scipy.signal import find_peaks

from lecturelens.services.handwriting_layout import (
    Region,
    ordered_regions,
    unruled_table_layout,
)
from lecturelens.services.model_loading import MODEL_LOAD_LOCK
from lecturelens.services.vision_ocr import VisionLine, recognize_lines

MODEL = "microsoft/trocr-base-handwritten"
MAX_PAGE_EDGE = 1600
MAX_LINES = 80
LINE_BATCH_SIZE = 8
MIN_INDEX_CONFIDENCE = 0.57

logger = logging.getLogger(__name__)
_metal_failed = False


@dataclass(frozen=True)
class HandwritingResult:
    text: str
    needs_review: bool


@dataclass(frozen=True)
class LineLayout:
    crops: list[Image.Image]
    bounds: list[Region]
    uncertain: bool
    truncated: bool = False
    unruled_table: bool = False


# Reuse the local TrOCR model across OCR requests in the same process.
@lru_cache(maxsize=1)
def handwriting_model(device="cpu"):
    with MODEL_LOAD_LOCK:
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel

        processor = TrOCRProcessor.from_pretrained(MODEL, local_files_only=True)
        model = VisionEncoderDecoderModel.from_pretrained(
            MODEL, local_files_only=True, use_safetensors=True
        )
        return processor, model.eval().to(device)


def ink_strength(image):
    # Some notebook rules are light blue. Prefer dark and saturated pen strokes.
    rgb = np.asarray(image.convert("RGB"), dtype=np.int16)
    gray = np.asarray(image.convert("L"), dtype=np.int16)
    gray = np.minimum(gray, (rgb[:, :, 0] + rgb[:, :, 1]) // 2)
    background = Image.fromarray(gray.astype(np.uint8)).filter(
        ImageFilter.GaussianBlur(radius=max(8, min(image.size) // 45))
    )
    return np.maximum(0, np.asarray(background, dtype=np.int16) - gray)


# Compare horizontal ink alignment before deciding how far to rotate the photo.
def deskew_angle(strength):
    mask = Image.fromarray((strength >= 11).astype(np.uint8) * 255)
    mask.thumbnail((420, 420), Image.Resampling.BOX)
    if min(mask.size) < 16:
        return 0, False
    mask = ImageOps.crop(mask, max(1, min(mask.size) // 18))
    if min(mask.size) < 10:
        return 0, False

    def alignment(angle):
        rotated = mask.rotate(angle, resample=Image.Resampling.BILINEAR)
        dark = np.asarray(rotated).astype(float) / 255
        projection = dark.mean(axis=1)
        projection = projection[5:-5]
        if not projection.size:
            return 0.0
        # A horizontal text line makes a clear peak between gaps.
        peak = np.percentile(projection, 92)
        return (peak - np.median(projection)) / max(0.02, dark.mean())

    angles = (0, -3, 3, -6, 6, -9, 9, -12, 12)
    normal = max(((alignment(a), a) for a in angles), key=lambda pair: pair[0])
    sideways = max(
        ((alignment(90 + a), 90 + a) for a in angles), key=lambda pair: pair[0]
    )
    return (sideways[1], True) if sideways[0] > 1.3 * normal[0] else (normal[1], False)


def rules(mask):
    """Find straight runs long enough to be rules, borders, or table lines."""
    width = mask.shape[1]
    window = max(24, width // 7)
    if window >= width:
        return np.zeros_like(mask)
    count = np.pad(mask, ((0, 0), (1, 0))).cumsum(axis=1, dtype=np.int32)
    dense = (count[:, window:] - count[:, :-window]) >= window * 0.90
    bounds = np.pad(dense, ((0, 0), (window // 2, window - window // 2 - 1)))
    # The identified middle of a rule extends to its ends.
    radius = window // 2
    padded = np.pad(bounds, ((0, 0), (radius + 1, radius)))
    counts = padded.cumsum(axis=1, dtype=np.int32)
    spread = counts[:, 2 * radius + 1 :] > counts[:, : -(2 * radius + 1)]
    return mask & spread


def line_peaks(votes, stroke):
    """Recover a close pair only if both lines have distinct, supported peaks."""
    projected = ndimage.gaussian_filter1d(votes, max(1, stroke * 0.33))
    peaks, _ = find_peaks(
        projected,
        distance=max(6, stroke * 0.92),
        prominence=max(0.45, projected.max() * 0.09),
    )
    # Several regular baseline gaps provide context for nearby peaks
    # separated by descenders or slanted handwriting within a single line.
    gaps = np.diff(peaks)
    long_gaps = gaps[(gaps >= stroke * 2.2) & (gaps < stroke * 4)]
    if long_gaps.size >= 3:
        pitch = np.median(long_gaps)
        if np.sum(np.abs(long_gaps - pitch) <= pitch * 0.18) >= 3:
            joined = []
            joined_peaks = set()
            for peak in peaks:
                if (
                    joined
                    and joined[-1] not in joined_peaks
                    and 0.40 * pitch <= peak - joined[-1] <= 0.62 * pitch
                ):
                    joined[-1] = (joined[-1] + peak) // 2
                    joined_peaks.add(joined[-1])
                else:
                    joined.append(peak)
            if len(joined) < len(peaks):
                return np.asarray(joined), joined_peaks
    sharp = ndimage.gaussian_filter1d(votes, max(1, stroke * 0.18))
    nearby, _ = find_peaks(
        sharp,
        distance=max(5, stroke * 0.58),
        prominence=max(0.55, sharp.max() * 0.14),
    )
    recovered = set(peaks)
    close_lines = set()
    for top, bottom in pairwise(nearby):
        weaker, stronger = sorted((sharp[top], sharp[bottom]))
        if (
            bottom - top > stroke * 1.15
            or weaker < stronger * 0.45
            or sharp[top:bottom].min() > weaker * 0.76
        ):
            continue
        merged = {
            peak
            for peak in recovered
            if top - stroke * 0.22 <= peak <= bottom + stroke * 0.22
        }
        if len(merged) != 1 or merged & close_lines:
            continue
        recovered.difference_update(merged)
        recovered.update((top, bottom))
        close_lines.update((top, bottom))
    return np.array(sorted(recovered), dtype=int), close_lines


def join_cell_peaks(peaks, components, centers, stroke):
    """Join two overlapping bands in a cell when the glyphs share a line."""
    if len(peaks) != 2 or peaks[1] - peaks[0] > stroke * 1.8:
        return peaks, set()
    upper, lower = [], []
    midpoint = int(np.mean(peaks))
    for (_, y, x), center in zip(components, centers, strict=True):
        (upper if center <= midpoint else lower).append((y, x))
    if min(len(upper), len(lower)) < 4:
        return peaks, set()

    def bounds(band):
        return (
            (min(y.start for y, _ in band), max(y.stop for y, _ in band)),
            (min(x.start for _, x in band), max(x.stop for _, x in band)),
        )

    def overlap(first, second):
        low, high = first
        other_low, other_high = second
        return (min(high, other_high) - max(low, other_low)) / min(
            high - low, other_high - other_low
        )

    first_y, first_x = bounds(upper)
    second_y, second_x = bounds(lower)
    if overlap(first_y, second_y) < 0.50 or overlap(first_x, second_x) < 0.55:
        return peaks, set()
    return np.array([midpoint]), {midpoint}


def _line_layout(strength):
    height, width = strength.shape
    if min(height, width) < 16:
        return LineLayout([], [], True)
    lo, hi = np.percentile(strength, (85, 99))
    threshold = max(8, min(24, (lo + hi) * 0.32))
    mask = strength >= threshold
    # Brightness changes at the edge of a photographed sheet are rarely ink.
    margin = max(1, min(height, width) // 26)
    mask[:margin] = mask[-margin:] = False
    mask[:, :margin] = mask[:, -margin:] = False
    horizontal, vertical = rules(mask), rules(mask.T).T
    ink = mask & ~(horizontal | vertical)
    # Group connected ink before filtering out marks that are unlikely to be glyphs.
    labels, count = ndimage.label(ink, structure=np.ones((3, 3), dtype=bool))
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    boxes = [
        (index, y, x)
        for index, (y, x) in enumerate(ndimage.find_objects(labels), 1)
        if 3 <= y.stop - y.start <= min(height, width) * 0.09
        and x.stop - x.start <= width * 0.46
        and sizes[index] >= 7
    ]
    if not boxes:
        return LineLayout([], [], True)
    keep = np.zeros(count + 1, dtype=bool)
    keep[[index for index, _, _ in boxes]] = True
    body = keep[labels]
    stroke_height = np.percentile([y.stop - y.start for _, y, _ in boxes], 75)
    # Plan reading order before grouping component centers into text lines.
    regions, complex_layout, split_labels = ordered_regions(
        body, horizontal, vertical, stroke_height, ink=mask
    )
    lines = []
    line_boxes = []
    crop_boxes = []
    # Keep ruled cells and diagram labels in the order already established above.
    check_unruled = complex_layout and not vertical.any()
    # White margins can dominate the whole-page percentile on a short note.
    # Check the stroke pixels before treating the writing as faint.
    faint = hi < 24 and np.percentile(strength[body], 75) < 40
    uncertain = complex_layout or faint
    gain = min(14, max(4, 215 / max(17, hi)))
    adjusted = 255 - np.clip((strength - max(3, threshold * 0.48)) * gain, 0, 255)
    adjusted[~ndimage.binary_dilation(body, iterations=2)] = 255
    # Precompute geometry once, then group each component into its nearest line.
    x_centers = np.array([(x.start + x.stop) / 2 for _, _, x in boxes])
    y_centers = np.array([(y.start + y.stop) / 2 for _, y, _ in boxes])
    integer_centers = y_centers.astype(int)
    widths = np.array([x.stop - x.start for _, _, x in boxes])

    def finish(*, truncated=False):
        order, unruled_table = (
            unruled_table_layout(line_boxes)
            if check_unruled
            else (range(len(lines)), False)
        )
        return LineLayout(
            [lines[i] for i in order],
            [crop_boxes[i] for i in order],
            uncertain or truncated,
            truncated,
            unruled_table,
        )

    for region in regions:
        inside = np.flatnonzero(
            (x_centers >= region.left)
            & (x_centers < region.right)
            & (y_centers >= region.top)
            & (y_centers < region.bottom)
        )
        if not inside.size:
            continue
        relevant = [boxes[index] for index in inside]
        centers = integer_centers[inside]
        votes = np.bincount(centers, weights=np.sqrt(widths[inside]), minlength=height)
        peaks, close_lines = line_peaks(votes, stroke_height)
        if region.irregular_cell:
            peaks, joined = join_cell_peaks(peaks, relevant, centers, stroke_height)
            close_lines = joined or close_lines
        uncertain |= bool(close_lines)
        if not peaks.size:
            continue

        # Binary search uses the sorted peaks and assigns ties to the earlier row.
        after = np.searchsorted(peaks, centers).clip(0, len(peaks) - 1)
        before = (after - 1).clip(min=0)
        closest = np.where(
            np.abs(centers - peaks[before]) <= np.abs(centers - peaks[after]),
            before,
            after,
        )
        rows = [[] for _ in peaks]
        for component, assignment, center in zip(
            relevant, closest, centers, strict=True
        ):
            peak = peaks[assignment]
            tolerance = stroke_height * (1.75 if peak in close_lines else 1.35)
            if abs(center - peak) <= tolerance:
                rows[assignment].append(component)
        for peak, row in zip(peaks, rows, strict=True):
            segments = [row]
            if split_labels and row:
                segments = [[]]
                right = 0
                for index, y, x in sorted(row, key=lambda box: box[2].start):
                    if segments[-1] and x.start - right > max(
                        stroke_height * 4, width * 0.08
                    ):
                        segments.append([])
                    segments[-1].append((index, y, x))
                    right = max(right, x.stop)
            for segment in segments:
                if len(segment) < 2:
                    continue
                top = min(y.start for _, y, _ in segment)
                bottom = max(y.stop for _, y, _ in segment)
                edge = min(x.start for _, _, x in segment)
                far_edge = max(x.stop for _, _, x in segment)
                if far_edge - edge < (bottom - top) * 1.3:
                    continue
                padding = max(3, round(stroke_height * 0.24))
                bounds = (
                    slice(
                        max(region.top, top - padding),
                        min(region.bottom, bottom + padding),
                    ),
                    slice(
                        max(region.left, edge - padding),
                        min(region.right, far_edge + padding),
                    ),
                )
                crop = adjusted[bounds]
                if peak in close_lines:
                    # Keep this row's glyphs even where their crop overlaps another row.
                    selected = np.isin(
                        labels[bounds], [index for index, _, _ in segment]
                    )
                    crop = np.where(
                        ndimage.binary_dilation(selected, iterations=2), crop, 255
                    )
                if len(lines) == MAX_LINES:
                    return finish(truncated=True)
                lines.append(Image.fromarray(crop.astype(np.uint8)).convert("RGB"))
                y, x = bounds
                crop_boxes.append(Region(y.start, y.stop, x.start, x.stop))
                if check_unruled:
                    line_boxes.append(Region(top, bottom, edge, far_edge))
    return finish()


def line_images(strength):
    layout = _line_layout(strength)
    return layout.crops, layout.uncertain


def handwriting_device():
    import torch

    return "mps" if not _metal_failed and torch.backends.mps.is_available() else "cpu"


def read_lines(lines):
    if not lines:
        return []

    global _metal_failed
    device = handwriting_device()
    try:
        return read_lines_on_device(lines, device)
    except (RuntimeError, NotImplementedError) as error:
        if device == "cpu":
            raise
        # Retry the whole batch on CPU, keeping the output complete and ordered.
        # Skip Metal on subsequent pages if this process cannot use it reliably.
        _metal_failed = True
        handwriting_model.cache_clear()
        logger.warning("Handwriting OCR switched to CPU after a Metal error: %s", error)
    return read_lines_on_device(lines, "cpu")


def read_lines_on_device(lines, device):
    import torch

    processor, model = handwriting_model(device)
    # Generation waits for the longest line in each batch. Batch similarly
    # shaped crops together, then put the transcriptions back in reading order.
    order = list(range(len(lines)))
    if len(lines) > LINE_BATCH_SIZE:
        order.sort(key=lambda index: lines[index].width / lines[index].height)
    readings = [("", 0.0)] * len(lines)
    for offset in range(0, len(order), LINE_BATCH_SIZE):
        indices = order[offset : offset + LINE_BATCH_SIZE]
        inputs = processor(
            images=[lines[index] for index in indices], return_tensors="pt"
        )
        with torch.inference_mode():
            output = model.generate(
                inputs.pixel_values.to(device),
                max_new_tokens=64,
                num_beams=1,
                use_cache=True,
                return_dict_in_generate=True,
                output_scores=True,
            )
            tokens = output.sequences[:, 1:]
            # Compute just the selected token's probability. Avoid stacking a
            # batch-by-time-by-vocabulary probability tensor.
            log_probs = torch.stack(
                [
                    logits.gather(1, token[:, None]).squeeze(1)
                    - logits.logsumexp(dim=1)
                    for logits, token in zip(output.scores, tokens.T, strict=True)
                ],
                dim=1,
            )
            special = torch.isin(
                tokens, tokens.new_tensor(processor.tokenizer.all_special_ids)
            )
            count = (~special).sum(dim=1)
            scores = (
                log_probs.masked_fill(special, 0).sum(dim=1) / count.clamp_min(1)
            ).exp()
            scores = scores.masked_fill(count == 0, 0).tolist()
        decoded = processor.batch_decode(output.sequences, skip_special_tokens=True)
        for index, text, score in zip(indices, decoded, scores, strict=True):
            readings[index] = text.strip(), score
    return readings


def weak_recognition(results, indexed_count) -> bool:
    confidences = [score for line, score in results if line]
    return (
        not confidences
        or median(confidences) < 0.84
        or sum(score < 0.70 for score in confidences) > len(confidences) / 4
        or indexed_count < len(results) * 0.80
    )


def page_needs_review(lines, results, indexed, uncertain) -> bool:
    if uncertain:
        return True
    indexed_count = sum(indexed)
    if not weak_recognition(results, indexed_count):
        return False
    if indexed_count < 4:
        return True

    # Borders and specks can produce wide, nearly empty crops. Measure the
    # dark pixels on each crop before counting a rejected crop as a lost line.
    ink = [int(np.count_nonzero(np.asarray(crop)[:, :, 0] < 170)) for crop in lines]
    recorded_ink = [
        weight for weight, retained in zip(ink, indexed, strict=True) if retained
    ]
    typical_ink = median(recorded_ink)
    if not typical_ink or sum(recorded_ink) < sum(ink) * 0.80:
        return True

    sparse_ink = typical_ink / 3
    meaningful_results = [
        result
        for result, weight, retained in zip(results, ink, indexed, strict=True)
        if retained or weight > sparse_ink
    ]
    return weak_recognition(meaningful_results, indexed_count)


def page_ink(page):
    scale = min(130 / 72, MAX_PAGE_EDGE / max(page.rect.width, page.rect.height))
    pixmap = page.get_pixmap(dpi=max(1, int(scale * 72)))
    image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
    return ink_strength(image)


def _vision_ink_coverage(
    layout: LineLayout, accepted: list[VisionLine], shape: tuple[int, int]
):
    """Measure how much of each detected line or cell has a Vision reading."""
    height, width = shape
    covered = np.zeros(shape, dtype=np.uint8)
    for line in accepted:
        top, bottom, left, right = line.bounds
        padding = round((bottom - top) * height * 0.20)
        area = covered[
            max(0, round(top * height) - padding) : min(
                height, round(bottom * height) + padding
            ),
            max(0, round(left * width) - padding) : min(
                width, round(right * width) + padding
            ),
        ]
        np.maximum(area, 2 if line.confidence >= 0.90 else 1, out=area)

    for crop, bounds in zip(layout.crops, layout.bounds, strict=True):
        dark = np.asarray(crop)[:, :, 0] < 170
        possible = int(np.count_nonzero(dark))
        confidence = bounds.crop(covered)[dark]
        yield (
            possible,
            int(np.count_nonzero(confidence)),
            int(np.count_nonzero(confidence == 2)),
        )


def _vision_layout_needs_review(
    layout: LineLayout, accepted: list[VisionLine], shape: tuple[int, int]
) -> bool:
    if layout.truncated or not layout.crops:
        return True

    layout_warning = layout.uncertain or len(accepted) < len(layout.crops) * 0.70
    if layout_warning and not layout.unruled_table:
        return True

    ink = list(_vision_ink_coverage(layout, accepted, shape))
    total_ink = sum(weight for weight, _, _ in ink)
    recognized_ink = sum(weight for _, weight, _ in ink)
    if not total_ink or recognized_ink < total_ink * 0.90:
        return True

    # A missing cell can be small relative to the page but substantial beside
    # the other cells. Compare it to the ink in typical recognized regions.
    reference_ink = [
        weight for weight, covered, _ in ink if covered and covered >= weight * 0.55
    ]
    if not reference_ink:
        return True
    meaningful_ink = median(reference_ink) / 2
    if any(
        weight >= meaningful_ink and covered < weight * 0.45
        for weight, covered, _ in ink
    ):
        return True

    # Several crops can describe the same Vision observation. Only downgrade
    # an ambiguous layout when strong readings account for nearly all its ink.
    if layout_warning:
        return sum(weight for _, _, weight in ink) < total_ink * 0.90
    return False


def recognize_page(page):
    readings = recognize_lines(page)
    accepted = [line for line in readings if line.text and line.confidence >= 0.50]
    if accepted:
        text = "\n".join(line.text for line in accepted)
        # Native confidence is only one signal. Sparse results stay marked for review.
        weak = len(accepted) < len(readings) * 0.80 or len(text.split()) < 8
        if not weak:
            strength = page_ink(page)
            weak = _vision_layout_needs_review(
                _line_layout(strength), accepted, strength.shape
            )
        return HandwritingResult(text, weak)
    return recognize_with_trocr(page)


def recognize_with_trocr(page):
    strength = page_ink(page)
    angle, sideways = deskew_angle(strength)
    if angle and not sideways:
        # Handwriting inside a straight printed grid can slant independently.
        # Rotating the whole page would break the table or diagram boundaries.
        dark = strength >= 20
        if (
            rules(dark.T).sum() > dark.shape[0] * 1.4
            and rules(dark).sum() > dark.shape[1] * 1.4
        ):
            angle = 0

    def prepare(rotation):
        rotated = Image.fromarray(strength.astype(np.uint8)).rotate(
            rotation, expand=True, resample=Image.Resampling.BILINEAR
        )
        return line_images(np.asarray(rotated, dtype=np.int16))

    lines, uncertain = prepare(angle)
    # The ink projection cannot distinguish upright from upside down. Reuse
    # the decoded sample from the winning orientation.
    results = []
    if sideways:
        flipped, flipped_uncertain = prepare(angle + 180)
        sample, flipped_sample = read_lines(lines[:4]), read_lines(flipped[:4])

        def confidence(readings):
            return sum(score for text, score in readings if text) / max(
                1, len(readings)
            )

        if confidence(flipped_sample) > confidence(sample):
            lines, uncertain, sample = flipped, flipped_uncertain, flipped_sample
        results = sample
    results += read_lines(lines[len(results) :]) if len(results) < len(lines) else []
    # Keep stronger lines for indexing. Review warnings use the same decoded lines.
    indexed = [bool(line) and score >= MIN_INDEX_CONFIDENCE for line, score in results]
    text = "\n".join(
        line for (line, _), kept in zip(results, indexed, strict=True) if kept
    )
    return HandwritingResult(
        text, page_needs_review(lines, results, indexed, uncertain)
    )
