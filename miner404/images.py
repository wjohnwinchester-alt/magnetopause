from __future__ import annotations

import base64
import io

import numpy as np
from PIL import Image

CLOSEUP_SIDE = 1024
VIEW_MIN, VIEW_MAX = 512, 768
SHEET_TILE = 512


def png_data_url(image: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(image).decode("ascii")


def data_url(image: bytes) -> str:
    kind = "jpeg" if image.startswith(b"\xff\xd8") else "png"
    return f"data:image/{kind};base64," + base64.b64encode(image).decode("ascii")


def to_jpeg(image: Image.Image | bytes) -> bytes:
    if isinstance(image, bytes):
        image = Image.open(io.BytesIO(image))
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, "JPEG", quality=90, subsampling=0)
    return buffer.getvalue()


def normalize_target_square(image: bytes, side: int = 1024) -> bytes:
    photo = Image.open(io.BytesIO(image)).convert("RGB")
    if photo.width == side and photo.height == side and image.startswith(b"\x89PNG"):
        return image
    rgb = np.asarray(photo, dtype=np.uint8)
    b = min(16, max(1, photo.height // 8), max(1, photo.width // 8))
    border = np.concatenate(
        [
            rgb[:b].reshape(-1, 3),
            rgb[-b:].reshape(-1, 3),
            rgb[:, :b].reshape(-1, 3),
            rgb[:, -b:].reshape(-1, 3),
        ],
        axis=0,
    )
    bg = tuple(int(v) for v in np.median(border, axis=0))
    scale = min(side / max(1, photo.width), side / max(1, photo.height))
    nw = max(1, min(side, int(round(photo.width * scale))))
    nh = max(1, min(side, int(round(photo.height * scale))))
    resized = photo if (nw == photo.width and nh == photo.height) else photo.resize((nw, nh), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (side, side), bg)
    canvas.paste(resized, ((side - nw) // 2, (side - nh) // 2))
    return to_jpeg(canvas)


def zoomed_views(grid: bytes, columns: int = 2, rows: int = 2, paint: bytes | None = None) -> list[bytes]:
    image = Image.open(io.BytesIO(grid)).convert("RGB")
    pixels = np.asarray(image)
    width, height = image.width // columns, image.height // rows
    boxes: list[tuple[int, int, int, int] | None] = []
    for row in range(rows):
        for column in range(columns):
            top, left = row * height, column * width
            mask = (pixels[top : top + height, left : left + width] < 250).any(axis=2)
            ys, xs = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
            boxes.append(
                (left + int(xs[0]), top + int(ys[0]), left + int(xs[-1]) + 1, top + int(ys[-1]) + 1)
                if ys.size
                else None
            )
    sides = [max(box[2] - box[0], box[3] - box[1]) for box in boxes if box is not None]
    tile_cap = min(width, height)
    side = min(tile_cap, int(max(sides, default=tile_cap) * 1.16) + 2)
    output = min(VIEW_MAX, max(VIEW_MIN, side))
    painted: Image.Image | None = None
    if paint is not None:
        cand_p = Image.open(io.BytesIO(paint)).convert("RGB")
        if cand_p.size != image.size:
            cand_p = cand_p.resize(image.size, Image.Resampling.LANCZOS)
        painted = cand_p
    src_img = painted if painted is not None else image
    views: list[bytes] = []
    for index, box in enumerate(boxes):
        row, column = divmod(index, columns)
        tile_left, tile_top = column * width, row * height
        center_x = (box[0] + box[2]) // 2 if box else tile_left + width // 2
        center_y = (box[1] + box[3]) // 2 if box else tile_top + height // 2
        left = min(max(center_x - side // 2, tile_left), tile_left + width - side)
        top = min(max(center_y - side // 2, tile_top), tile_top + height - side)
        crop = src_img.crop((left, top, left + side, top + side))
        if side != output:
            crop = crop.resize((output, output), Image.Resampling.LANCZOS)
        views.append(to_jpeg(crop))
    return views


def view_sheet(views: list[bytes]) -> bytes:
    gap = 6
    sheet = Image.new("RGB", (2 * SHEET_TILE + gap, 2 * SHEET_TILE + gap), (200, 200, 200))
    for index, view in enumerate(views):
        row, column = divmod(index, 2)
        tile = Image.open(io.BytesIO(view)).convert("RGB").resize((SHEET_TILE, SHEET_TILE), Image.Resampling.LANCZOS)
        sheet.paste(tile, (column * (SHEET_TILE + gap), row * (SHEET_TILE + gap)))
    return to_jpeg(sheet)


def object_closeup(image: bytes) -> bytes | None:
    photo = Image.open(io.BytesIO(image)).convert("RGB")
    small = np.asarray(photo.resize((256, 256), Image.Resampling.BILINEAR), dtype=np.float32)
    border = np.concatenate([small[0], small[-1], small[:, 0], small[:, -1]])
    mask = np.sqrt(((small - np.median(border, axis=0)) ** 2).sum(axis=2)) > 30.0
    if not 0.002 < mask.mean() < 0.9:
        return None
    ys, xs = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    pad = 0.08 * max(int(xs[-1] - xs[0]), int(ys[-1] - ys[0]))
    left, right = max(0.0, xs[0] - pad) / 256.0, min(256.0, xs[-1] + 1 + pad) / 256.0
    top, bottom = max(0.0, ys[0] - pad) / 256.0, min(256.0, ys[-1] + 1 + pad) / 256.0
    if (right - left) * (bottom - top) > 0.6:
        return None
    crop = photo.crop(
        (
            int(left * photo.width),
            int(top * photo.height),
            max(int(left * photo.width) + 1, int(right * photo.width)),
            max(int(top * photo.height) + 1, int(bottom * photo.height)),
        )
    )
    scale = CLOSEUP_SIDE / max(crop.size)
    return to_jpeg(
        crop.resize(
            (max(1, round(crop.width * scale)), max(1, round(crop.height * scale))),
            Image.Resampling.LANCZOS,
        )
    )


def photo_background(image: bytes) -> str | None:
    rgb = np.asarray(Image.open(io.BytesIO(image)).convert("RGB"), dtype=np.uint8)
    b = min(16, max(1, rgb.shape[0] // 8), max(1, rgb.shape[1] // 8))
    border = np.concatenate(
        [
            rgb[:b].reshape(-1, 3),
            rgb[-b:].reshape(-1, 3),
            rgb[:, :b].reshape(-1, 3),
            rgb[:, -b:].reshape(-1, 3),
        ]
    )
    colour = np.median(border, axis=0).astype(int)
    if colour.min() >= 245:
        return None
    return "%02x%02x%02x" % tuple(int(v) for v in colour)


def object_square(image: bytes) -> Image.Image:
    photo = Image.open(io.BytesIO(image)).convert("RGB")
    pw, ph = photo.width, photo.height
    small = np.asarray(photo.resize((256, 256), Image.Resampling.BILINEAR), dtype=np.float32)
    border = np.concatenate([small[0], small[-1], small[:, 0], small[:, -1]])
    med_bg = tuple(int(round(v)) for v in np.median(border, axis=0))
    mask = np.sqrt(((small - np.median(border, axis=0)) ** 2).sum(axis=2)) > 30.0
    if 0.002 < mask.mean() < 0.95:
        ys, xs = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
        x0 = int(xs[0] * pw / 256.0)
        x1 = max(x0 + 1, int(round((xs[-1] + 1) * pw / 256.0)))
        y0 = int(ys[0] * ph / 256.0)
        y1 = max(y0 + 1, int(round((ys[-1] + 1) * ph / 256.0)))
    else:
        x0, y0, x1, y1 = 0, 0, pw, ph
    side = max(1, int(round(max(x1 - x0, y1 - y0) * 1.16)) + 2)
    cx = (x0 + x1) // 2
    cy = (y0 + y1) // 2
    left = cx - side // 2
    top = cy - side // 2
    if left >= 0 and top >= 0 and left + side <= pw and top + side <= ph:
        return photo.crop((left, top, left + side, top + side))
    canvas = Image.new("RGB", (side, side), med_bg)
    src_l = max(0, left)
    src_t = max(0, top)
    src_r = min(pw, left + side)
    src_b = min(ph, top + side)
    if src_r > src_l and src_b > src_t:
        sub = photo.crop((src_l, src_t, src_r, src_b))
        canvas.paste(sub, (src_l - left, src_t - top))
    return canvas


def side_by_side(photo: Image.Image, view: bytes, target_height: int | None = None) -> bytes:
    right = Image.open(io.BytesIO(view)).convert("RGB")
    size = int(target_height) if target_height is not None else right.height
    left = photo.resize((size, size), Image.Resampling.LANCZOS)
    right_r = right if right.size == (size, size) else right.resize((size, size), Image.Resampling.LANCZOS)
    sheet = Image.new("RGB", (2 * size + 6, size), (255, 255, 255))
    sheet.paste(left, (0, 0))
    sheet.paste(right_r, (size + 6, 0))
    return to_jpeg(sheet)
