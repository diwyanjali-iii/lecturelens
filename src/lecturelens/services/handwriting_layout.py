"""Order handwriting regions before passing individual lines to TrOCR."""

from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from scipy import ndimage


# Use half-open bounds so adjacent regions do not claim the same pixel.
@dataclass(frozen=True)
class Region:
    top: int
    bottom: int
    left: int
    right: int
    irregular_cell: bool = False

    def crop(self, image):
        return image[self.top : self.bottom, self.left : self.right]


def runs(active):
    borders = np.flatnonzero(np.diff(np.r_[False, active, False]))
    return list(zip(borders[::2], borders[1::2], strict=True))


def rule_coverage(rules, position, start, stop, tolerance):
    return (
        rules[max(0, position - tolerance) : position + tolerance + 1, start:stop]
        .any(axis=0)
        .mean()
    )


def rule_axes(horizontal, vertical, stroke):
    """Recognize a table by its intersecting rules, even above or below prose."""
    if not (np.any(horizontal) and np.any(vertical)):
        return [], []
    crossings = ndimage.binary_dilation(horizontal, iterations=2) & (
        ndimage.binary_dilation(vertical, iterations=2)
    )
    objects = ndimage.find_objects(ndimage.label(crossings)[0])
    if len(objects) < 6:
        return [], []
    points = np.asarray(
        [((y.start + y.stop) // 2, (x.start + x.stop) // 2) for y, x in objects]
    )
    tolerance = max(3, round(stroke * 0.48))

    # Group nearby rule intersections so thick strokes count as one row or column.
    def cluster(positions):
        sorted_positions = np.sort(positions)
        groups = np.split(
            sorted_positions, np.flatnonzero(np.diff(sorted_positions) > tolerance) + 1
        )
        return [int(np.median(group)) for group in groups if len(group) >= 2]

    rows = cluster(points[:, 0])
    columns = cluster(points[:, 1])
    if len(rows) < 3 or len(columns) < 2:
        return [], []
    if min(np.diff(rows)) < stroke or min(np.diff(columns)) < stroke * 2:
        return [], []
    matches = sum(
        np.any(
            (np.abs(points[:, 0] - y) <= tolerance)
            & (np.abs(points[:, 1] - x) <= tolerance)
        )
        for y in rows
        for x in columns
    )
    if matches < len(rows) * len(columns) * 0.55:
        return [], []

    # Horizontal bands and outside walls distinguish a table from nearby boxes.
    # Internal dividers may stop at merged cells or be broken between rows.
    def coverage(rules, position, start, stop):
        return rule_coverage(rules, position, start, stop, tolerance)

    horizontal_edges = [
        coverage(horizontal, y, left, right) >= 0.65
        for y in rows
        for left, right in pairwise(columns)
    ]
    if np.mean(horizontal_edges) < 0.75 or any(
        coverage(vertical.T, x, rows[0], rows[-1]) < 0.72
        for x in (columns[0], columns[-1])
    ):
        return [], []
    if any(
        not any(
            coverage(vertical.T, x, top, bottom) >= 0.60
            for top, bottom in pairwise(rows)
        )
        for x in columns[1:-1]
    ):
        return [], []
    return rows, columns


def table_cells(vertical, rows, columns, stroke, ink):
    """Read each row with the dividers actually present in that band."""
    tolerance = max(3, round(stroke * 0.48))

    def has_divider(x, top, bottom):
        if rule_coverage(vertical.T, x, top, bottom, tolerance) >= 0.32:
            return True
        # A divider can be too short for the page-wide detector. Check its
        # expected position for an unbroken edge taller than the handwriting.
        nearby = ink[top:bottom, x - tolerance : x + tolerance + 1].any(axis=1)
        return any(
            b - a >= max(stroke * 2, (bottom - top) * 0.42) for a, b in runs(nearby)
        )

    # A regular grid already provides reliable crops. Only revisit line
    # boundaries when some rows have merged cells or incomplete dividers.
    irregular = any(
        rule_coverage(vertical.T, x, top, bottom, tolerance) < 0.65
        for top, bottom in pairwise(rows)
        for x in columns[1:-1]
    )
    for top, bottom in pairwise(rows):
        edges = [
            columns[0],
            *(x for x in columns[1:-1] if has_divider(x, top, bottom)),
            columns[-1],
        ]
        yield from (
            Region(top, bottom, left, right, irregular_cell=irregular)
            for left, right in pairwise(edges)
        )


def open_box_regions(body, horizontal, vertical, stroke):
    """Find three-sided boxes with a parallel pair and a perpendicular edge."""
    height, width = body.shape
    tolerance = max(4, round(stroke * 0.6))
    inset = max(3, round(stroke * 0.25))

    def parallel_pairs(axis, minimum):
        segments = [
            ((y.start + y.stop) // 2, x.start, x.stop)
            for y, x in ndimage.find_objects(ndimage.label(axis)[0])
            if x.stop - x.start >= minimum and y.stop - y.start <= tolerance
        ]
        # Skip highly ruled pages rather than testing every possible pair.
        if len(segments) > 64:
            return
        for index, (first, start, stop) in enumerate(segments):
            for second, other_start, other_stop in segments[index + 1 :]:
                if second - first < stroke * 1.8:
                    continue
                if max(abs(start - other_start), abs(stop - other_stop)) <= tolerance:
                    yield (
                        first,
                        second,
                        (start + other_start) // 2,
                        (stop + other_stop) // 2,
                    )

    nodes = []
    horizontal_pairs = parallel_pairs(horizontal, stroke * 3)
    vertical_pairs = parallel_pairs(vertical.T, stroke * 2.5)
    for pairs, edges, vertical_pair in (
        (horizontal_pairs, vertical.T, False),
        (vertical_pairs, horizontal, True),
    ):
        for low, high, start, stop in pairs:
            supports = [
                rule_coverage(edges, edge, low, high, tolerance) >= 0.67
                for edge in (start, stop - 1)
            ]
            if sum(supports) != 1:
                continue
            top, bottom, left, right = (
                (start, stop, low, high) if vertical_pair else (low, high, start, stop)
            )
            if (bottom - top) * (right - left) > height * width * 0.35:
                continue
            node = Region(top + inset, bottom - inset, left + inset, right - inset)
            if node.crop(body).sum() >= stroke * 3:
                nodes.append(node)
    return nodes


def diagram_regions(body, horizontal, vertical, stroke):
    """Read closed figure boxes in spatial order, retaining surrounding prose."""
    outline = ndimage.binary_dilation(horizontal | vertical, iterations=4)
    interiors = ndimage.binary_fill_holes(outline) & ~outline
    height, width = body.shape
    nodes = [
        Region(y.start, y.stop, x.start, x.stop)
        for y, x in ndimage.find_objects(ndimage.label(interiors)[0])
        if x.stop - x.start >= stroke * 3
        and y.stop - y.start >= stroke * 1.8
        and (x.stop - x.start) * (y.stop - y.start) <= height * width * 0.35
        and interiors[y, x].mean() >= 0.65
        and body[y, x].sum() >= stroke * 2
    ]
    for node in open_box_regions(body, horizontal, vertical, stroke):
        if not any(
            node.left < other.right
            and node.right > other.left
            and node.top < other.bottom
            and node.bottom > other.top
            for other in nodes
        ):
            nodes.append(node)
    if not 2 <= len(nodes) <= 24:
        return []

    # Group labels that share a vertical band, then visit each band from left to right.
    bands = []
    for node in sorted(nodes, key=lambda region: region.top):
        if not bands or node.top >= max(item.bottom for item in bands[-1]):
            bands.append([])
        bands[-1].append(node)

    regions = []
    cursor = 0
    for band in bands:
        top = min(node.top for node in band)
        bottom = max(node.bottom for node in band)
        regions.append(Region(cursor, top, 0, width))
        edge = 0
        for node in sorted(band, key=lambda region: region.left):
            if node.left < edge:
                return []
            regions.append(Region(top, bottom, edge, node.left))
            regions.append(Region(top, bottom, node.left, node.right))
            edge = node.right
        regions.append(Region(top, bottom, edge, width))
        cursor = bottom
    regions.append(Region(cursor, height, 0, width))
    return [region for region in regions if region.crop(body).any()]


def ordered_regions(body, horizontal, vertical, stroke, *, ink=None):
    """Keep prose column-major, tables row-major, and isolate diagram labels."""
    height, width = body.shape
    page = Region(0, height, 0, width)
    rows, columns = rule_axes(horizontal, vertical, stroke)
    # Visit table cells row by row and keep surrounding prose in the reading sequence.
    if rows:
        top, bottom = rows[0], rows[-1]
        left, right = columns[0], columns[-1]
        band = (
            Region(0, top, 0, width),
            Region(top, bottom, 0, left),
            *table_cells(
                vertical, rows, columns, stroke, vertical if ink is None else ink
            ),
            Region(top, bottom, right, width),
            Region(bottom, height, 0, width),
        )
        return [region for region in band if region.crop(body).any()], True, False

    # Disjoint regions with both horizontal and vertical rules are likely boxed
    # labels. In those regions use spatial order, without inferring arrow meaning.
    drawing = vertical.sum() > max(80, horizontal.sum() * 0.12)
    if drawing:
        diagram = diagram_regions(body, horizontal, vertical, stroke)
        if diagram:
            return diagram, True, False

    def has_multiple_lines(ink):
        has_ink = ink.sum(axis=1) >= 2
        has_ink = ndimage.binary_closing(
            has_ink, iterations=max(1, round(stroke * 0.40))
        )
        return sum(b - a >= max(3, stroke * 0.45) for a, b in runs(has_ink)) >= 2

    def split(region, remaining):
        ink = region.crop(body)
        populated = np.flatnonzero(ink.sum(axis=0) >= 2)
        if not populated.size:
            return [region]
        if drawing or remaining == 0:
            return [region]
        left, right = int(populated[0]), int(populated[-1]) + 1
        span = right - left
        total = ink.sum()
        gaps = [
            (a, b)
            for a, b in runs(ink.sum(axis=0) <= 2)
            if a >= left + span * 0.22
            and b <= right - span * 0.22
            and b - a >= max(span * 0.035, stroke * 1.5)
            and min(ink[:, :a].sum(), ink[:, b:].sum()) > total * 0.20
            and has_multiple_lines(ink[:, :a])
            and has_multiple_lines(ink[:, b:])
        ]
        if gaps:
            a, b = max(gaps, key=lambda item: item[1] - item[0])
            return [
                *split(
                    Region(region.top, region.bottom, region.left, region.left + a),
                    remaining - 1,
                ),
                *split(
                    Region(region.top, region.bottom, region.left + b, region.right),
                    remaining - 1,
                ),
            ]

        # A full-width heading or section break can conceal the columns below.
        # Split substantial whitespace, but only retain the cut if it finds columns.
        breaks = [
            (a, b)
            for a, b in runs(ink.sum(axis=1) <= 1)
            if b - a >= stroke * 1.45
            and min(ink[:a].sum(), ink[b:].sum()) > total * 0.06
        ]
        if breaks:
            a, b = max(breaks, key=lambda item: item[1] - item[0])
            top = split(
                Region(region.top, region.top + a, region.left, region.right),
                remaining - 1,
            )
            bottom = split(
                Region(region.top + b, region.bottom, region.left, region.right),
                remaining - 1,
            )
            if len(top) + len(bottom) > 2:
                return top + bottom
        return [region]

    regions = split(page, 3)
    return regions, bool(drawing or len(regions) > 1), bool(drawing)
