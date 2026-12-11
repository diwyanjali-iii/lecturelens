"""Turn lecture materials into numbered passages, retaining source-specific locations."""

import math
import re
import zipfile
from contextlib import contextmanager
from functools import lru_cache
from html.parser import HTMLParser
from io import BytesIO
from pathlib import Path

import pymupdf

from lecturelens.services.pdf_extractor import (
    configured_page_limit,
    extract_pdf_pages,
    recognize_scan,
)
from lecturelens.services.workspace import MEDIA_TYPES


# Keep visible HTML text while excluding scripts and styles from the search index.
class VisibleText(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []
        self.hidden = False

    def handle_starttag(self, tag, attrs):
        if tag in {"style", "script"}:
            self.hidden = True

    def handle_endtag(self, tag):
        if tag in {"style", "script"}:
            self.hidden = False

    def handle_data(self, value):
        if not self.hidden:
            self.parts.append(value)


@lru_cache(maxsize=1)
def speech_model():
    from faster_whisper import WhisperModel

    return WhisperModel(
        "base", device="cpu", compute_type="int8", local_files_only=True
    )


@contextmanager
def image_pdf(data, page_number=None):
    """Render uploaded image frames in OCR order, optionally opening just one."""
    from PIL import Image, ImageOps, ImageSequence

    with Image.open(BytesIO(data)) as image, pymupdf.open() as pdf:
        if page_number is None:
            frames = ImageSequence.Iterator(image)
        else:
            image.seek(page_number - 1)
            frames = (image,)
        for frame in frames:
            out = BytesIO()
            oriented = ImageOps.exif_transpose(frame)
            oriented.convert("RGB").save(out, format="PNG")
            page = pdf.new_page(width=oriented.width, height=oriented.height)
            page.insert_image(page.rect, stream=out.getvalue())
        yield pdf


def powerpoint_shapes(shapes):
    from pptx.enum.shapes import MSO_SHAPE_TYPE

    for shape in shapes:
        if shape.shape_type == MSO_SHAPE_TYPE.GROUP:
            yield from powerpoint_shapes(shape.shapes)
        else:
            yield shape


def slide_pictures(shapes):
    from pptx.enum.shapes import MSO_SHAPE_TYPE

    for shape in shapes:
        if shape.shape_type in (MSO_SHAPE_TYPE.PICTURE, MSO_SHAPE_TYPE.LINKED_PICTURE):
            # Linked images have no embedded bytes. Vector artwork is not a scan.
            try:
                image = shape.image
                extension = image.ext
            except (AttributeError, ValueError, KeyError):
                continue
            if extension in {"png", "jpg", "jpeg", "gif", "bmp", "tif", "tiff", "webp"}:
                yield image.blob


def extract_material(
    filename,
    data,
    ocr,
    *,
    slide_titles=None,
    ocr_report=None,
    handwritten=False,
    timestamps=None,
    slide_preview_pictures=None,
):
    """Return (unit label, numbered text). Unknown binaries remain downloadable."""
    suffix = Path(filename).suffix.lower()
    stream = BytesIO(data)
    if suffix == ".pdf":
        return "Page", extract_pdf_pages(
            data,
            ocr=ocr,
            max_pages=configured_page_limit(),
            report=ocr_report,
            handwritten=handwritten,
        )
    # Check the expanded size before reading archive-based document formats.
    if suffix in {".docx", ".pptx", ".xlsx", ".odt", ".odp", ".ods", ".epub"}:
        with zipfile.ZipFile(stream) as archive:
            if sum(f.file_size for f in archive.infolist()) > 256 * 1024**2:
                raise ValueError("Expanded document exceeds 256 MB.")
        stream.seek(0)
    if suffix == ".docx":
        from docx import Document
        from docx.table import Table

        doc = Document(stream)
        parts = []
        for block in doc.iter_inner_content():
            if isinstance(block, Table):
                parts.extend(
                    " | ".join(cell.text for cell in row.cells) for row in block.rows
                )
            else:
                parts.append(block.text)
        return "Document", [(1, "\n".join(parts))]
    if suffix == ".pptx":
        from pptx import Presentation

        # Read grouped shapes, text boxes, and tables in their slide order.
        def shape_text(shapes):
            for shape in shapes:
                if shape.has_text_frame:
                    yield shape.text
                elif shape.has_table:
                    for row in shape.table.rows:
                        cells = [c.text for c in row.cells]
                        if any(cell.strip() for cell in cells):
                            yield " | ".join(cells)

        pages = []
        for number, slide in enumerate(Presentation(stream).slides, 1):
            shapes = list(powerpoint_shapes(slide.shapes))
            text = "\n".join(shape_text(shapes))
            preview = (
                slide_preview_pictures is not None and number in slide_preview_pictures
            )
            if not text.strip() and (
                ocr or handwritten or ocr_report is not None or preview
            ):
                pictures = list(slide_pictures(shapes))
                if pictures and ocr_report is not None:
                    ocr_report.scanned.append(number)
                if preview:
                    slide_preview_pictures[number] = pictures
                if pictures and (ocr or handwritten):
                    recognized = []
                    weak = False
                    for picture in pictures:
                        with image_pdf(picture, 1) as pdf:
                            part, needs_review = recognize_scan(
                                pdf[0], handwritten=handwritten
                            )
                        recognized.append(part)
                        weak |= needs_review
                    text = "\n".join(part for part in recognized if part)
                    if ocr_report is not None:
                        ocr_report.mode = "handwriting" if handwritten else "printed"
                        if weak:
                            ocr_report.weak.append(number)
            if slide_titles is not None:
                title = slide.shapes.title
                heading = title.text.strip() if title is not None else ""
                if not heading:
                    # Some decks use ordinary text boxes instead of title placeholders.
                    heading = next(
                        (
                            line.strip()
                            for line in text.splitlines()
                            if 0 < len(line.split()) <= 14
                            and any(c.isalpha() for c in line)
                        ),
                        "",
                    )
                slide_titles[number] = " ".join(heading.split())
            pages.append((number, text))
        return "Slide", pages
    if suffix == ".xlsx":
        from openpyxl import load_workbook

        book = load_workbook(stream, read_only=True, data_only=True)
        try:
            return "Sheet", [
                (
                    n,
                    sheet.title
                    + "\n"
                    + "\n".join(
                        " | ".join(str(c) for c in row if c is not None)
                        for row in sheet.values
                    ),
                )
                for n, sheet in enumerate(book, 1)
            ]
        finally:
            book.close()
    if suffix in {".odt", ".odp", ".ods"}:
        from lxml import etree

        with zipfile.ZipFile(stream) as archive:
            parser = etree.XMLParser(resolve_entities=False, no_network=True)
            tree = etree.fromstring(archive.read("content.xml"), parser)
        parts = [
            "".join(node.itertext())
            for node in tree.iter()
            if isinstance(node.tag, str) and node.tag.endswith(("}p", "}h"))
        ]
        return "Document", [(1, "\n".join(parts))]
    if suffix == ".epub":
        with pymupdf.open(stream=data, filetype="epub") as book:
            return "Page", [(n, page.get_text()) for n, page in enumerate(book, 1)]
    if suffix in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}:
        with image_pdf(data) as pdf:
            return "Image", extract_pdf_pages(
                pdf.tobytes(),
                ocr=True,
                max_pages=None,
                report=ocr_report,
                handwritten=handwritten,
            )
    if suffix in MEDIA_TYPES:
        import av
        import numpy as np

        # Decode locally to Whisper's 16 kHz mono input format.
        with av.open(stream) as media:
            if not media.streams.audio:
                return "Segment", []
            resampler = av.AudioResampler(format="fltp", layout="mono", rate=16000)
            samples = []
            for frame in media.decode(audio=0):
                samples.extend(
                    out.to_ndarray().ravel() for out in resampler.resample(frame)
                )
            samples.extend(out.to_ndarray().ravel() for out in resampler.resample(None))
        if not samples:
            return "Segment", []
        # Keep the exact playback timestamp alongside each numbered transcription segment.
        segments, _ = speech_model().transcribe(np.concatenate(samples), beam_size=1)
        pages = []
        for number, segment in enumerate(segments, 1):
            start = max(0.0, segment.start) if math.isfinite(segment.start) else 0.0
            if timestamps is not None:
                timestamps[number] = start
            minutes, seconds = divmod(int(start), 60)
            pages.append((number, f"[{minutes}:{seconds:02}] {segment.text.strip()}"))
        return "Segment", pages
    # Treat supported text encodings as searchable and keep other files as attachments.
    try:
        encoding = (
            "utf-16" if data.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
        )
        text = data.decode(encoding)
    except UnicodeError:
        return "File", []
    if re.search(r"[\x00-\x08\x0b\x0e-\x1f]", text):
        return "File", []
    if suffix in {".html", ".htm"}:
        parser = VisibleText()
        parser.feed(text)
        text = "\n".join(parser.parts)
    return "Document", [(1, text)]
