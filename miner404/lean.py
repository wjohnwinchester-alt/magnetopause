from __future__ import annotations

import io
from collections.abc import Callable, Sequence

import numpy as np
from PIL import Image

S = 256
G = 128


def _photo_silhouette(photo: bytes) -> np.ndarray | None:
    try:
        im = Image.open(io.BytesIO(photo))
        if im.mode in ("RGBA", "LA") or "transparency" in im.info:
            rgba = im.convert("RGBA")
            rgba.thumbnail((S, S), Image.Resampling.BILINEAR)
            arr = np.asarray(rgba, dtype=np.int32)
            alpha = arr[..., 3]
            if int((alpha < 128).sum()) * 20 >= alpha.size:
                mask = alpha >= 128
                if 120 <= int(mask.sum()) <= int(0.85 * mask.size):
                    return _norm_box(mask)
        rgb_im = im.convert("RGB")
        rgb_im.thumbnail((S, S), Image.Resampling.BILINEAR)
        rgb = np.asarray(rgb_im, dtype=np.int32)
        h, w = rgb.shape[:2]
        if h < 32 or w < 32:
            return None
        band = min(8, h // 6, w // 6)
        border = np.concatenate(
            [
                rgb[:band].reshape(-1, 3),
                rgb[-band:].reshape(-1, 3),
                rgb[:, :band].reshape(-1, 3),
                rgb[:, -band:].reshape(-1, 3),
            ],
            axis=0,
        )
        med = np.median(border, axis=0).astype(np.int32)
        mad = int(np.median(np.abs(border - med).max(axis=1)))
        if mad > 8:
            return None
        diff = np.abs(rgb - med[None, None, :]).max(axis=-1)
        m18 = diff > 18
        m24 = diff > 24
        m30 = diff > 30
        area24 = int(m24.sum())
        total = h * w
        if area24 * 50 < total or area24 * 100 > 85 * total:
            return None
        ring = np.zeros((h, w), dtype=bool)
        ring[:2] = ring[-2:] = True
        ring[:, :2] = ring[:, -2:] = True
        if int(m24[ring].sum()) * 20 > int(ring.sum()):
            return None
        n18, n24, n30 = _norm_box(m18), _norm_box(m24), _norm_box(m30)
        if n18 is None or n24 is None or n30 is None:
            return None
        if _iou_permille(n24, n18) < 900 or _iou_permille(n24, n30) < 900:
            return None
        return n24
    except Exception:
        return None


def _norm_box(mask: np.ndarray) -> np.ndarray | None:
    ys, xs = np.nonzero(mask)
    if ys.size < 40:
        return None
    crop = mask[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]
    ch, cw = crop.shape
    scale = G / max(ch, cw)
    nh = max(1, int(round(ch * scale)))
    nw = max(1, int(round(cw * scale)))
    pil = Image.fromarray((crop.astype(np.uint8) * 255)).resize((nw, nh), Image.Resampling.NEAREST)
    small = np.asarray(pil) > 127
    out = np.zeros((G, G), dtype=bool)
    top = (G - nh) // 2
    left = (G - nw) // 2
    out[top : top + nh, left : left + nw] = small
    return out


def _render_quadrant_masks(sheet_png: bytes) -> list[np.ndarray] | None:
    try:
        im = Image.open(io.BytesIO(sheet_png)).convert("RGB")
        w, h = im.size
        hw, hh = w // 2, h // 2
        out: list[np.ndarray] = []
        for y in (0, hh):
            for x in (0, hw):
                tile = np.asarray(im.crop((x, y, x + hw, y + hh)), dtype=np.int32)
                diff = (255 - tile).max(axis=-1)
                m6 = _norm_box(diff > 6)
                m9 = _norm_box(diff > 9)
                m12 = _norm_box(diff > 12)
                if m6 is None or m9 is None or m12 is None:
                    return None
                if _iou_permille(m9, m6) < 900 or _iou_permille(m9, m12) < 900:
                    return None
                out.append(m9)
        return out
    except Exception:
        return None


def _iou_permille(a: np.ndarray, b: np.ndarray) -> int:
    union = int((a | b).sum())
    if union <= 0:
        return 0
    inter = int((a & b).sum())
    return (1000 * inter) // union


def measure_box_ratios(size_pair_png: bytes) -> tuple[float, float, int] | None:
    try:
        pair = np.asarray(Image.open(io.BytesIO(size_pair_png)).convert("RGB"), dtype=np.int32)
        h, total_w = pair.shape[:2]
        half = total_w // 2
        boxes: list[tuple[int, int]] = []
        for i in range(2):
            tile = pair[:, i * half : (i + 1) * half]
            ys, xs = np.nonzero((255 - tile).max(axis=-1) > 9)
            if ys.size == 0:
                return None
            boxes.append((int(ys.max() - ys.min() + 1), int(xs.max() - xs.min() + 1)))
        wide = max(boxes[0][1], boxes[1][1])
        narrow = min(boxes[0][1], boxes[1][1])
        tall = max(boxes[0][0], boxes[1][0])
        if wide <= 0:
            return None
        r = tall / wide
        q = narrow / wide
        default_pitch = 15 if r < 0.50 and q >= 0.25 else 0
        return r, q, default_pitch
    except Exception:
        return None


def candidate_poses(
    *,
    r: float,
    q: float,
    default_pitch: int,
    view: str,
    support: str,
    visible_top: bool,
    slanted: bool,
) -> list[tuple[int, int]]:
    if slanted or q < 0.25:
        return []
    pitches: list[int] = [default_pitch]
    if support not in ("upright", "flat_face_on", "unknown") and visible_top and r < 0.65:
        if r < 0.32:
            grid_p = (0, 8, 15, 22)
        elif r < 0.50:
            grid_p = (0, 6, 12, 18)
        else:
            grid_p = (0, 5, 10)
        for p in grid_p:
            if p not in pitches:
                pitches.append(p)
    elif default_pitch > 0 and support == "upright":
        pitches.append(0)

    dyaws: list[int] = [0]
    if view == "oblique":
        dyaws.extend([-8, 8, -14, 14])

    out: list[tuple[int, int]] = []
    for p in pitches:
        for dy in dyaws:
            if (dy, p) == (0, default_pitch):
                continue
            out.append((dy, p))
    return out[:12]


def propose_best_pose(
    photo: bytes,
    base_pose: tuple[int, int],
    base_sheet: bytes,
    poses: Sequence[tuple[int, int]],
    render_preview: Callable[[int, int], bytes | None],
) -> tuple[int, int] | None:
    if not poses:
        return None
    target = _photo_silhouette(photo)
    if target is None:
        return None
    base_masks = _render_quadrant_masks(base_sheet)
    if base_masks is None:
        return None
    u0 = [_iou_permille(m, target) for m in base_masks]
    q0 = 2 * max(u0) + sum(u0)

    best_pose: tuple[int, int] | None = None
    best_key: tuple[int, int, int, int] | None = None

    for dy, p in poses:
        sheet = render_preview(dy, p)
        if sheet is None:
            continue
        masks = _render_quadrant_masks(sheet)
        if masks is None:
            continue
        u = [_iou_permille(m, target) for m in masks]
        if u[0] < u0[0] - 40 or u[1] < u0[1] - 40 or u[3] < u0[3] - 40:
            continue
        q = 2 * max(u) + sum(u)
        if q - q0 < 60 or u[2] - u0[2] < 20:
            continue
        key = (
            q,
            -(abs(dy - base_pose[0]) + abs(p - base_pose[1])),
            -abs(p),
            -abs(dy),
        )
        if best_key is None or key > best_key:
            best_key = key
            best_pose = (dy, p)

    return best_pose
