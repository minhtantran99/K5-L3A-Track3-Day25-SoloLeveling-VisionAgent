"""Bước 6 — Visual overlay: Gold box (xanh lá) + Predicted box (đỏ)."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

GOLD_COLOR = (0, 200, 0)
PRED_COLOR = (230, 0, 0)


def norm1000_to_pixels(box, img_w: int, img_h: int) -> list[int]:
    """[xmin, ymin, xmax, ymax] 0–1000 -> pixel của ảnh kích thước (img_w, img_h)."""
    x1, y1, x2, y2 = (float(v) for v in box)
    return [
        int(round(x1 / 1000.0 * img_w)),
        int(round(y1 / 1000.0 * img_h)),
        int(round(x2 / 1000.0 * img_w)),
        int(round(y2 / 1000.0 * img_h)),
    ]


def draw_overlay(image_path, gold_box, pred_box, out_path, caption: str = "") -> Path:
    """Vẽ gold (xanh lá) và pred (đỏ) lên ảnh gốc, lưu PNG vào out_path.

    - gold_box / pred_box: box 0–1000 hoặc None (bỏ qua box None).
    - Độ dày nét tỉ lệ với kích thước ảnh (≥ 3 px), có nhãn "GOLD"/"PRED".
    - caption (tuỳ chọn) in ở góc trên trái trên nền đen.
    """
    im = ImageOps.exif_transpose(Image.open(image_path)).convert("RGB")
    w, h = im.size
    draw = ImageDraw.Draw(im)
    line_w = max(3, int(round(min(w, h) * 0.006)))
    font = ImageFont.load_default()

    def _draw_box(box, color, label: str) -> None:
        if box is None:
            return
        px = norm1000_to_pixels(box, w, h)
        x1 = max(0, min(w - 1, min(px[0], px[2])))
        y1 = max(0, min(h - 1, min(px[1], px[3])))
        x2 = max(0, min(w - 1, max(px[0], px[2])))
        y2 = max(0, min(h - 1, max(px[1], px[3])))
        draw.rectangle([x1, y1, x2, y2], outline=color, width=line_w)
        bbox = draw.textbbox((0, 0), label, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        ly = max(0, y1 - th - 6)
        draw.rectangle([x1, ly, min(w - 1, x1 + tw + 8), min(h - 1, ly + th + 6)], fill=color)
        draw.text((x1 + 4, ly + 2), label, fill=(255, 255, 255), font=font)

    _draw_box(gold_box, GOLD_COLOR, "GOLD")
    _draw_box(pred_box, PRED_COLOR, "PRED")

    if caption:
        bbox = draw.textbbox((0, 0), caption, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        draw.rectangle([0, 0, min(w - 1, tw + 10), min(h - 1, th + 8)], fill=(0, 0, 0))
        draw.text((5, 3), caption, fill=(255, 255, 255), font=font)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_path, format="PNG")
    return out_path
