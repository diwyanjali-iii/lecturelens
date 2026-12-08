"""Prepare photographed handwriting for local, line-by-line recognition."""

from dataclasses import dataclass
from functools import lru_cache
from statistics import median

import numpy as np
from PIL import Image, ImageFilter, ImageOps
from scipy import ndimage
from scipy.signal import find_peaks

from lecturelens.services.handwriting_layout import ordered_regions

MODEL = "microsoft/trocr-base-handwritten"
MAX_PAGE_EDGE = 1600
MAX_LINES = 80


@dataclass(frozen=True)
class HandwritingResult:
    text: str
    needs_review: bool


# Reuse the local TrOCR model across OCR requests in the same process.
@lru_cache(maxsize=1)
def handwriting_model():
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel

    processor = TrOCRProcessor.from_pretrained(MODEL, local_files_only=True)
    model = VisionEncoderDecoderModel.from_pretrained(
        MODEL, local_files_only=True, use_safetensors=True
    )
    return processor, model.eval()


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


def line_images(strength):
    height, width = strength.shape
    if min(height, width) < 16:
        return [], True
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
        return [], True
    keep = np.zeros(count + 1, dtype=bool)
    keep[[index for index, _, _ in boxes]] = True
    body = keep[labels]
    stroke_height = np.percentile([y.stop - y.start for _, y, _ in boxes], 75)
    # Plan reading order before grouping component centers into text lines.
    regions, complex_layout, split_labels = ordered_regions(
        body, horizontal, vertical, stroke_height
    )
    lines = []
    uncertain = complex_layout or hi < 24
    gain = min(14, max(4, 215 / max(17, hi)))
    adjusted = 255 - np.clip((strength - max(3, threshold * 0.48)) * gain, 0, 255)
    adjusted[~ndimage.binary_dilation(body, iterations=2)] = 255
    # Find line centers from ink components, then crop each segment with a small margin.
    for region in regions:
        relevant = [
            (y, x)
            for _, y, x in boxes
            if region.left <= (x.start + x.stop) / 2 < region.right
            and region.top <= (y.start + y.stop) / 2 < region.bottom
        ]
        if not relevant:
            continue
        centers = np.asarray([(y.start + y.stop) // 2 for y, _ in relevant], dtype=int)
        weights = np.sqrt([x.stop - x.start for _, x in relevant])
        votes = np.bincount(centers, weights=weights, minlength=height)
        projected = ndimage.gaussian_filter1d(votes, max(1, stroke_height * 0.33))
        peaks, _ = find_peaks(
            projected,
            distance=max(6, stroke_height * 0.92),
            prominence=max(0.45, projected.max() * 0.09),
        )
        if not peaks.size:
            continue
        closest = np.abs(centers[:, None] - peaks).argmin(axis=1)
        for i, peak in enumerate(peaks):
            row = [
                (y, x)
                for (y, x), assignment, center in zip(
                    relevant, closest, centers, strict=True
                )
                if assignment == i and abs(center - peak) <= stroke_height * 1.35
            ]
            segments = [row]
            if split_labels and row:
                segments = [[]]
                right = 0
                for y, x in sorted(row, key=lambda box: box[1].start):
                    if segments[-1] and x.start - right > max(
                        stroke_height * 4, width * 0.08
                    ):
                        segments.append([])
                    segments[-1].append((y, x))
                    right = max(right, x.stop)
            for segment in segments:
                if len(segment) < 2:
                    continue
                top = min(y.start for y, _ in segment)
                bottom = max(y.stop for y, _ in segment)
                edge = min(x.start for _, x in segment)
                far_edge = max(x.stop for _, x in segment)
                if far_edge - edge < (bottom - top) * 1.3:
                    continue
                padding = max(3, round(stroke_height * 0.24))
                crop = adjusted[
                    max(region.top, top - padding) : min(
                        region.bottom, bottom + padding
                    ),
                    max(region.left, edge - padding) : min(
                        region.right, far_edge + padding
                    ),
                ]
                lines.append(Image.fromarray(crop.astype(np.uint8)).convert("RGB"))
    return lines[:MAX_LINES], uncertain or len(lines) > MAX_LINES


def read_lines(lines):
    if not lines:
        return []

    import torch

    processor, model = handwriting_model()
    readings = []
    for offset in range(0, len(lines), 8):
        inputs = processor(images=lines[offset : offset + 8], return_tensors="pt")
        with torch.inference_mode():
            output = model.generate(
                inputs.pixel_values,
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
        readings.extend(
            (text.strip(), score) for text, score in zip(decoded, scores, strict=True)
        )
    return readings


def recognize_page(page):
    scale = min(130 / 72, MAX_PAGE_EDGE / max(page.rect.width, page.rect.height))
    pixmap = page.get_pixmap(dpi=max(1, int(scale * 72)))
    image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
    strength = ink_strength(image)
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
    # Keep stronger lines for indexing and flag uncertain pages for review.
    text = "\n".join(line for line, score in results if line and score >= 0.57)
    confidences = [score for line, score in results if line]
    warning = (
        uncertain
        or not confidences
        or median(confidences) < 0.84
        or sum(score < 0.70 for score in confidences) > len(confidences) / 4
        or len(confidences) < len(lines) * 0.80
    )
    return HandwritingResult(text, bool(warning))
