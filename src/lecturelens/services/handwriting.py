"""Recognize horizontally arranged lines in a scanned note with local TrOCR."""

from functools import lru_cache
from itertools import groupby

MODEL = "microsoft/trocr-base-handwritten"


@lru_cache(maxsize=1)
def handwriting_model():
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel

    processor = TrOCRProcessor.from_pretrained(MODEL, local_files_only=True)
    model = VisionEncoderDecoderModel.from_pretrained(
        MODEL, local_files_only=True, use_safetensors=True
    )
    return processor, model.eval()


def recognize_page(page):
    import numpy as np
    import torch
    from PIL import Image

    pixmap = page.get_pixmap(dpi=130)
    image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
    gray = np.asarray(image.convert("L"))
    line_rows = (gray < 145).sum(axis=1) >= max(3, image.width // 100)
    lines = []
    for active, rows in groupby(enumerate(line_rows), key=lambda row: row[1]):
        if not active:
            continue
        run = list(rows)
        top, bottom = run[0][0], run[-1][0] + 1
        if bottom - top < 5:
            continue
        left = np.flatnonzero((gray[top:bottom] < 145).sum(axis=0) >= 2)
        if left.size:
            lines.append(
                image.crop(
                    (
                        max(0, int(left[0]) - 8),
                        max(0, top - 4),
                        min(image.width, int(left[-1]) + 9),
                        min(image.height, bottom + 4),
                    )
                )
            )
    if not lines:
        return ""
    processor, model = handwriting_model()
    text = []
    for offset in range(0, len(lines), 8):
        inputs = processor(images=lines[offset : offset + 8], return_tensors="pt")
        with torch.inference_mode():
            tokens = model.generate(inputs.pixel_values, max_new_tokens=64)
        text.extend(processor.batch_decode(tokens, skip_special_tokens=True))
    return "\n".join(text)
