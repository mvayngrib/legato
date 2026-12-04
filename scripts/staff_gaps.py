"""Find staves the segmenter left outside every box, and box each missed system.

YOLO sometimes skips whole systems (e.g. the top half of a single-staff part, or the
lower systems of a photo). Staff lines are easy to find without a model: five evenly
spaced rows that darken most of a narrow vertical strip. fill_gaps(gray, boxes) returns
new [x1, y1, x2, y2] boxes, in page pixels, for staves whose centre is in no box.
"""
from collections import Counter
from typing import List, Optional

import numpy as np

STRIPS = 8
LINE_INK = 0.6  # a staff line darkens most of a strip row


def strip_staves(dark: np.ndarray) -> List[tuple]:
    """(top, bottom, spacing) of each 5-line staff in one strip's dark mask."""
    ink = dark.mean(axis=1)
    rows = np.flatnonzero(ink >= LINE_INK)
    if len(rows) < 5:
        return []
    lines, start = [], rows[0]
    for a, b in zip(rows, rows[1:]):
        if b != a + 1:
            lines.append((start + a) / 2)
            start = b
    lines.append((start + rows[-1]) / 2)
    staves, i = [], 0
    while i + 5 <= len(lines):
        gaps = np.diff(lines[i:i + 5])
        g = np.median(gaps)
        if g >= 3 and np.all(np.abs(gaps - g) <= 0.25 * g + 1):
            staves.append((lines[i], lines[i + 4], g))
            i += 5
        else:
            i += 1
    return staves


def page_staves(gray: np.ndarray) -> List[tuple]:
    """Staves on the page as (top, bottom, spacing), found in most strips that see ink."""
    dark = gray < 0.8 * np.median(gray)
    width = dark.shape[1]
    edges = np.linspace(0.1 * width, 0.9 * width, STRIPS + 1).astype(int)
    found = [s for a, b in zip(edges, edges[1:]) for s in strip_staves(dark[:, a:b])]
    found.sort(key=lambda s: (s[0] + s[1]) / 2)
    clusters: List[list] = []
    for s in found:  # strips see the same staff a little higher or lower on skewed scans
        c = (s[0] + s[1]) / 2
        if clusters and c - clusters[-1][-1][2] <= 2 * s[2]:
            clusters[-1].append((s[0], s[1], c, s[2]))
        else:
            clusters.append([(s[0], s[1], c, s[2])])
    # an indented first system or a short last one spans only some strips
    return [(min(t for t, _, _, _ in cl), max(b for _, b, _, _ in cl), float(np.median([g for *_, g in cl])))
            for cl in clusters if len(cl) >= 3]


def group_systems(staves: List[tuple], per_system: Optional[int]) -> List[List[tuple]]:
    """Split consecutive missed staves into systems: by the page's usual staves per system
    when that divides evenly, otherwise at gaps clearly wider than the tightest one."""
    if per_system and len(staves) % per_system == 0:
        return [staves[i:i + per_system] for i in range(0, len(staves), per_system)]
    if len(staves) < 3:
        return [[s] for s in staves] if len(staves) < 2 or per_system == 1 else [staves]
    gaps = [b[0] - a[1] for a, b in zip(staves, staves[1:])]
    cut = 1.3 * min(gaps)
    systems, cur = [], [staves[0]]
    for gap, s in zip(gaps, staves[1:]):
        if gap > cut:
            systems.append(cur)
            cur = []
        cur.append(s)
    systems.append(cur)
    return systems


def fill_gaps(gray: np.ndarray, boxes: List[List[float]]) -> List[List[int]]:
    """Boxes for systems whose staves lie outside every given box (grayscale page)."""
    height, width = gray.shape
    staves = page_staves(gray)
    inside = lambda s, b: b[1] <= (s[0] + s[1]) / 2 <= b[3]
    per_box = [sum(inside(s, b) for s in staves) for b in boxes]
    counts = Counter(n for n in per_box if n)
    per_system = counts.most_common(1)[0][0] if counts else None
    missed = [s for s in staves if not any(inside(s, b) for b in boxes)]
    # runs of missed staves with no detected box between them
    runs: List[List[tuple]] = []
    for s in missed:
        if runs and not any(runs[-1][-1][1] < (b[1] + b[3]) / 2 < s[0] for b in boxes):
            runs[-1].append(s)
        else:
            runs.append([s])
    x1 = int(min((b[0] for b in boxes), default=0))
    x2 = int(max((b[2] for b in boxes), default=width))
    limits = sorted([0, height] + [y for b in boxes for y in (b[1], b[3])])
    new = []
    for run in runs:
        for system in group_systems(run, per_system):
            top, bottom = system[0][0], system[-1][1]
            pad = 1.5 * (bottom - top) / max(len(system), 1)
            above = max([y for y in limits if y <= top] + [0])
            below = min([y for y in limits if y >= bottom] + [height])
            new.append([x1, int(max(top - pad, above)), x2, int(min(bottom + pad, below))])
    # neighbours added in the same run must not overlap: split at the midpoint
    new.sort(key=lambda b: b[1])
    for a, b in zip(new, new[1:]):
        if a[3] > b[1]:
            mid = (a[3] + b[1]) // 2
            a[3], b[1] = mid, mid
    return new
