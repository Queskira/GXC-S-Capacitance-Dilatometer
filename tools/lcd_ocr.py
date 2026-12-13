"""7-segment LCD temperature reader for GXC-S dilatometer controller panel.

Designed for dark segments on light gray/olive LCD screens (e.g., 61.2 °C),
handling loose user ROI crops, LCD bezel borders, slight camera tilt, and
single-frame glitch suppression via TemperatureSmoother.
"""

from __future__ import annotations

from collections import deque
import cv2
import numpy as np


# (a, b, c, d, e, f, g) standard 7-segment patterns with common LCD glyph variants
SEG_MAP: dict[tuple[int, int, int, int, int, int, int], str] = {
    (1, 1, 1, 1, 1, 1, 0): "0",
    (0, 1, 1, 0, 0, 0, 0): "1",
    (0, 0, 0, 0, 1, 1, 0): "1",
    (1, 1, 0, 1, 1, 0, 1): "2",
    (1, 1, 1, 1, 0, 0, 1): "3",
    (0, 1, 1, 0, 0, 1, 1): "4",
    (1, 0, 1, 1, 0, 1, 1): "5",
    (1, 0, 1, 1, 1, 1, 1): "6",
    (0, 0, 1, 1, 1, 1, 1): "6",
    (1, 1, 1, 0, 0, 0, 0): "7",
    (1, 1, 1, 0, 0, 1, 0): "7",
    (1, 1, 1, 1, 1, 1, 1): "8",
    (1, 1, 1, 1, 0, 1, 1): "9",
    (1, 1, 1, 0, 0, 1, 1): "9",
}


def _classify_digit(digit_mask: np.ndarray, w: int, h: int) -> str | None:
    """Classify one binary digit patch (foreground=255) into '0'..'9' or None."""
    if h <= 4 or w <= 1:
        return None
    aspect = w / float(h)
    if aspect < 0.36:
        # Thin vertical bar is always '1' if reasonably filled
        if float(np.mean(digit_mask > 0)) > 0.25:
            return "1"
        return None

    # Disjoint canonical 7-segment boxes (normalized to digit bounding box)
    # Kept clear of corners so beveled/slanted joints don't trigger neighbors.
    boxes = [
        (0.24, 0.00, 0.78, 0.19),  # a: top
        (0.62, 0.17, 1.00, 0.45),  # b: upper-right
        (0.60, 0.55, 1.00, 0.83),  # c: lower-right
        (0.22, 0.81, 0.76, 1.00),  # d: bottom
        (0.00, 0.55, 0.38, 0.83),  # e: lower-left
        (0.02, 0.17, 0.40, 0.45),  # f: upper-left
        (0.22, 0.41, 0.78, 0.59),  # g: middle
    ]
    bits: list[int] = []
    for x0, y0, x1, y1 in boxes:
        ix0 = max(0, min(w - 1, int(round(x0 * w))))
        ix1 = max(ix0 + 1, min(w, int(round(x1 * w))))
        iy0 = max(0, min(h - 1, int(round(y0 * h))))
        iy1 = max(iy0 + 1, min(h, int(round(y1 * h))))
        patch = digit_mask[iy0:iy1, ix0:ix1]
        fill = float(np.mean(patch > 0)) if patch.size else 0.0
        bits.append(1 if fill >= 0.36 else 0)

    return SEG_MAP.get(tuple(bits))  # type: ignore[arg-type]


def _pick_best_three(candidates: list[tuple[int, int, int, int, int]], img_w: int) -> list[tuple[int, int, int, int, int]]:
    """Select the 3 best horizontally ordered digit boxes if more than 3 passed height filter."""
    if len(candidates) <= 3:
        return candidates

    # Prefer boxes not hugging far-left/far-right ROI edges when extras are border artifacts
    interior = [c for c in candidates if c[0] > 2 and (c[0] + c[2]) < (img_w - 2)]
    pool = interior if len(interior) >= 3 else candidates
    if len(pool) == 3:
        return pool

    best_triplet = pool[:3]
    best_cost = float("inf")
    n = len(pool)
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                tri = (pool[i], pool[j], pool[k])
                cy = [c[1] + 0.5 * c[3] for c in tri]
                hs = [c[3] for c in tri]
                span_y = max(cy) - min(cy)
                span_h = max(hs) - min(hs)
                # Penalize uneven spacing between adjacent centers slightly
                cx = [c[0] + 0.5 * c[2] for c in tri]
                gap_diff = abs((cx[2] - cx[1]) - (cx[1] - cx[0]))
                cost = span_y * 2.0 + span_h * 1.5 + gap_diff * 0.25
                if cost < best_cost:
                    best_cost = cost
                    best_triplet = list(tri)
    return best_triplet


def read_lcd_temperature(bgr_roi: np.ndarray) -> tuple[float | None, str, np.ndarray]:
    """Decode a 3-digit XX.X temperature from a BGR crop of the GXC-S LCD panel.

    Returns:
        (temp_float_or_None, formatted_str_or_empty, annotated_bgr_preview)
    """
    if bgr_roi is None or bgr_roi.size == 0:
        return None, "", np.zeros((40, 80, 3), dtype=np.uint8)

    annotated = bgr_roi.copy()
    H, W = bgr_roi.shape[:2]
    if H < 20 or W < 30:
        return None, "", annotated

    gray = cv2.cvtColor(bgr_roi, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)

    # Odd adaptive block size scaled to digit size
    block = int(round(H * 0.45)) | 1
    block = max(15, min(block, (min(H, W) // 2 * 2 - 1) | 1))
    if block < 5:
        block = 5
    mask = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block, 11
    )

    # Strip large border-touching bezel frames in loose user crops
    n_raw, labels_raw, stats_raw, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    for idx in range(1, n_raw):
        rx, ry, rw, rh, rarea = [int(v) for v in stats_raw[idx]]
        touches_edge = rx <= 1 or ry <= 1 or (rx + rw) >= (W - 1) or (ry + rh) >= (H - 1)
        if touches_edge and (rw > 0.55 * W or rh > 0.88 * H or rarea > 0.18 * H * W):
            mask[labels_raw == idx] = 0

    # Vertically elongated morphological closing bridges diagonal bevel notches
    # between upper/lower segments of the same digit without merging neighbors.
    k_x = max(3, int(round(H * 0.025)) | 1)
    k_y = max(5, int(round(H * 0.065)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (min(k_x, 7), min(k_y, 17)))
    grouped = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    n_cc, _labels, stats, _ = cv2.connectedComponentsWithStats(grouped, connectivity=8)
    pieces: list[tuple[int, int, int, int, int]] = []
    for idx in range(1, n_cc):
        x, y, w, h, area = [int(v) for v in stats[idx]]
        if h < 0.14 * H or area < 0.002 * H * W:
            continue
        if h < 0.12 * W and w > 0.45 * W:
            continue
        pieces.append((x, y, w, h, area))

    # Merge vertically aligned half-digits (e.g., upper 'b' and lower 'c' of '1')
    pieces.sort(key=lambda c: c[0])
    merged: list[list[int]] = []
    for x, y, w, h, area in pieces:
        attached = False
        for box in merged:
            bx, by, bw, bh, barea = box
            ov = min(bx + bw, x + w) - max(bx, x)
            cx_diff = abs((bx + 0.5 * bw) - (x + 0.5 * w))
            comb_h = max(by + bh, y + h) - min(by, y)
            if comb_h <= 0.92 * H and (ov >= 0.25 * min(bw, w) or cx_diff <= 0.08 * H):
                nx0, ny0 = min(bx, x), min(by, y)
                nx1, ny1 = max(bx + bw, x + w), max(by + bh, y + h)
                box[0], box[1], box[2], box[3], box[4] = nx0, ny0, nx1 - nx0, ny1 - ny0, barea + area
                attached = True
                break
        if not attached:
            merged.append([x, y, w, h, area])

    raw_cands: list[tuple[int, int, int, int, int]] = [
        (bx, by, bw, bh, barea)
        for bx, by, bw, bh, barea in merged
        if bh >= 0.25 * H and (bw / float(bh)) <= 0.92
    ]

    if len(raw_cands) < 3:
        for x, y, w, h, _ in raw_cands:
            cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 200, 255), 1)
        return None, "", annotated

    # Filter out shorter secondary glyphs such as '°' and 'c' (~0.55*max_h)
    max_h = max(c[3] for c in raw_cands)
    tall = [c for c in raw_cands if c[3] >= 0.65 * max_h]
    tall.sort(key=lambda c: c[0])

    digits_boxes = _pick_best_three(tall, W)
    if len(digits_boxes) != 3:
        for x, y, w, h, _ in tall:
            cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 200, 255), 1)
        return None, "", annotated

    decoded: list[str] = []
    for x, y, w, h, _ in digits_boxes:
        patch = mask[y : y + h, x : x + w]
        ch = _classify_digit(patch, w, h)
        if ch is None:
            cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 0, 255), 2)
            return None, "", annotated
        decoded.append(ch)
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 210, 0), 2)
        cv2.putText(
            annotated,
            ch,
            (x, max(14, y - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            max(0.45, H / 160.0),
            (0, 220, 0),
            2,
            cv2.LINE_AA,
        )

    val = int(decoded[0]) * 10.0 + int(decoded[1]) + int(decoded[2]) * 0.1
    if not (5.0 <= val <= 150.0):
        return None, "", annotated

    text = f"{val:.1f}"
    return val, text, annotated


class TemperatureSmoother:
    """Reject isolated OCR spikes (>3.5 C jump) unless confirmed by 3 frames."""

    def __init__(self, maxlen: int = 5, max_jump_c: float = 3.5) -> None:
        self.history: deque[float] = deque(maxlen=maxlen)
        self.pending: deque[float] = deque(maxlen=3)
        self.max_jump_c = max_jump_c

    def reset(self) -> None:
        self.history.clear()
        self.pending.clear()

    def update(self, raw_val: float | None) -> float | None:
        if raw_val is None:
            return self.current
        if not self.history:
            self.history.append(raw_val)
            self.pending.clear()
            return raw_val

        ref = float(np.median(self.history))
        if abs(raw_val - ref) <= self.max_jump_c:
            self.history.append(raw_val)
            self.pending.clear()
        else:
            self.pending.append(raw_val)
            if len(self.pending) == 3 and (max(self.pending) - min(self.pending)) <= 1.2:
                self.history.clear()
                self.history.extend(self.pending)
                self.pending.clear()
        return self.current

    @property
    def current(self) -> float | None:
        if not self.history:
            return None
        return round(float(np.median(self.history)), 1)
