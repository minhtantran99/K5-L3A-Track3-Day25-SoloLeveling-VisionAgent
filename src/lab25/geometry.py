"""Hình học box & thống kê. Hệ chuẩn duy nhất: [xmin, ymin, xmax, ymax] trong 0–1000."""
from __future__ import annotations

import math

from .constants import ABSTAIN_REASONS, BOX_AREA_MAX, BOX_AREA_MIN, DECISIONS


def iou(box_a, box_b) -> float:
    """IoU của 2 box [xmin, ymin, xmax, ymax] (cùng hệ toạ độ).

    - Trả 0.0 nếu một trong hai box là None / rỗng / suy biến (diện tích 0).
    - Kết quả nằm trong [0, 1].
    """
    if not isinstance(box_a, (list, tuple)) or not isinstance(box_b, (list, tuple)):
        return 0.0
    if len(box_a) != 4 or len(box_b) != 4:
        return 0.0
    try:
        ax1, ay1, ax2, ay2 = (float(v) for v in box_a)
        bx1, by1, bx2, by2 = (float(v) for v in box_b)
    except (TypeError, ValueError):
        return 0.0
    if any(math.isnan(v) for v in (ax1, ay1, ax2, ay2, bx1, by1, bx2, by2)):
        return 0.0
    if ax2 <= ax1 or ay2 <= ay1 or bx2 <= bx1 or by2 <= by1:
        return 0.0

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0

    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a + area_b - inter
    if union <= 0.0:
        return 0.0
    return max(0.0, min(1.0, inter / union))


def box_area_ratio(box) -> float:
    """Tỉ lệ diện tích box (0–1000) so với toàn ảnh."""
    x1, y1, x2, y2 = map(float, box)
    return max(0.0, x2 - x1) * max(0.0, y2 - y1) / 1_000_000.0


def box_errors(box) -> list[str]:
    """Danh sách lỗi của một box chuẩn 0–1000 (rỗng = hợp lệ).

    Quy tắc (theo đề, Bước 5 – quy tắc 2):
      * đúng 4 số (int/float, không phải bool, không NaN)
      * 0 <= xmin < xmax <= 1000 và 0 <= ymin < ymax <= 1000
      * BOX_AREA_MIN < area_ratio < BOX_AREA_MAX
    """
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return ["box must have 4 numbers"]
    for v in box:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            return ["box values must be finite numbers (not bool/NaN)"]

    x1, y1, x2, y2 = map(float, box)
    errs: list[str] = []
    if not (0.0 <= x1 < x2 <= 1000.0):
        errs.append(f"invalid x range: [{x1}, {x2}]")
    if not (0.0 <= y1 < y2 <= 1000.0):
        errs.append(f"invalid y range: [{y1}, {y2}]")

    area = box_area_ratio((x1, y1, x2, y2))
    if not (BOX_AREA_MIN < area < BOX_AREA_MAX):
        errs.append(f"area_ratio {area:.6f} out of ({BOX_AREA_MIN}, {BOX_AREA_MAX})")
    return errs


def prediction_errors(pred: dict) -> list[str]:
    """Kiểm tra schema + nhất quán abstain/box của 1 dòng prediction (rỗng = hợp lệ).

    Quy tắc 1: abstain == True  -> decision == "ABSTAIN", abstain_reason ∈ ABSTAIN_REASONS,
                                   box_norm1000 là None hoặc [].
    Quy tắc 2: abstain == False -> decision ∈ {APPROVE, REJECT}, abstain_reason là None,
                                   box_norm1000 hợp lệ theo box_errors().
    Cũng yêu cầu: image_id (str), category (str), latency_ms > 0, model_name (str).
    """
    if not isinstance(pred, dict):
        return ["prediction must be a dict"]
    errs: list[str] = []

    for key in ("image_id", "category", "model_name"):
        val = pred.get(key)
        if not isinstance(val, str) or not val.strip():
            errs.append(f"missing or invalid {key}")

    lat = pred.get("latency_ms")
    if isinstance(lat, bool) or not isinstance(lat, (int, float)) or not math.isfinite(lat) or lat <= 0:
        errs.append("latency_ms must be > 0")

    abstain = pred.get("abstain")
    if not isinstance(abstain, bool):
        errs.append("abstain must be a bool")
        return errs

    decision = pred.get("decision")
    reason = pred.get("abstain_reason")
    box = pred.get("box_norm1000")

    if abstain:
        if decision != "ABSTAIN":
            errs.append("abstain=True requires decision=='ABSTAIN'")
        if reason not in ABSTAIN_REASONS:
            errs.append(f"abstain_reason {reason!r} not in {ABSTAIN_REASONS}")
        if box is not None and box != []:
            errs.append("abstain=True requires box_norm1000 to be None or []")
    else:
        if decision not in ("APPROVE", "REJECT"):
            errs.append(f"abstain=False requires decision in ('APPROVE', 'REJECT'), got {decision!r}")
        if reason is not None:
            errs.append("abstain=False requires abstain_reason to be None")
        errs.extend(box_errors(box))

    return errs


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Khoảng tin cậy Wilson score cho tỉ lệ k/n. n == 0 -> (0.0, 1.0)."""
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))
