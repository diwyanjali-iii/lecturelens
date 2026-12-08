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

    def crop(self, image):
        return image[self.top : self.bottom, self.left : self.right]


def runs(active):
    borders = np.flatnonzero(np.diff(np.r_[False, active, False]))
    return list(zip(borders[::2], borders[1::2], strict=True))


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
    if matches < len(rows) * len(columns) * 0.67:
        return [], []

    def continuous(rules, fixed, ends):
        edges = [
            rules[max(0, at - tolerance) : at + tolerance + 1, low:high]
            .any(axis=0)
            .mean()
            for at in fixed
            for low, high in pairwise(ends)
        ]
        return np.mean(np.asarray(edges) >= 0.65) >= 0.75

    # Separate diagram boxes can also put corners on a rectangular lattice.
    # A table requires ruled segments across most neighboring intersections.
    if not (
        continuous(horizontal, rows, columns) and continuous(vertical.T, columns, rows)
    ):
        return [], []
    return rows, columns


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


def ordered_regions(body, horizontal, vertical, stroke):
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
            *(
                Region(y0, y1, x0, x1)
                for y0, y1 in pairwise(rows)
                for x0, x1 in pairwise(columns)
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
