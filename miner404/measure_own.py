import io
import numpy as np
from PIL import Image, ImageFilter

S = 256
N = 128
BANDS = 10


def rgb256(png):
    return np.asarray(Image.open(io.BytesIO(png)).convert("RGB").resize((S, S), Image.BILINEAR)).astype(np.float32)


def _plane(rgb):
    h, w = rgb.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    r = 8
    b = np.zeros((h, w), bool)
    b[:r] = b[-r:] = True
    b[:, :r] = b[:, -r:] = True
    A = np.c_[xx[b] / w, yy[b] / h, np.ones(b.sum())]
    Y = rgb[b]
    keep = np.ones(len(Y), bool)
    for _ in range(3):
        c, *_ = np.linalg.lstsq(A[keep], Y[keep], rcond=None)
        e = np.abs(A @ c - Y).max(1)
        keep = e <= max(6.0, 2.5 * float(np.median(e)))
    bg = (np.c_[xx.ravel() / w, yy.ravel() / h, np.ones(h * w)] @ c).reshape(h, w, 3)
    return bg, float(np.median(e[keep])) if keep.any() else 0.0, b


def _morph(m, grow, shrink):
    im = Image.fromarray(m.astype(np.uint8) * 255)
    if grow:
        im = im.filter(ImageFilter.MaxFilter(2 * grow + 1))
    if shrink:
        im = im.filter(ImageFilter.MinFilter(2 * shrink + 1))
    return np.asarray(im) > 127


def _fill(m):
    im = np.pad(~m, 1, constant_values=True)
    seen = np.zeros_like(im)
    seen[0, 0] = True
    while True:
        g = seen.copy()
        g[1:] |= seen[:-1]
        g[:-1] |= seen[1:]
        g[:, 1:] |= seen[:, :-1]
        g[:, :-1] |= seen[:, 1:]
        g &= im
        if (g == seen).all():
            break
        seen = g
    return ~seen[1:-1, 1:-1]


def _labels(mask):
    h, w = mask.shape
    lab = np.where(mask, np.arange(1, h * w + 1, dtype=np.int32).reshape(h, w), 0)
    big = h * w + 10
    for _ in range(h + w + 8):
        m = np.where(mask, lab, big)
        n = m.copy()
        n[1:] = np.minimum(n[1:], m[:-1])
        n[:-1] = np.minimum(n[:-1], m[1:])
        n[:, 1:] = np.minimum(n[:, 1:], m[:, :-1])
        n[:, :-1] = np.minimum(n[:, :-1], m[:, 1:])
        n = np.where(mask, n, 0)
        if (n == lab).all():
            break
        lab = n
    return lab


def _pieces(m):
    if not m.any():
        return m
    lab = _labels(m)
    ids, counts = np.unique(lab[lab > 0], return_counts=True)
    if len(ids) == 0:
        return m
    keep = ids[counts >= max(12, int(0.04 * counts.max()))]
    return np.isin(lab, keep)


def _component_count(m):
    if not m.any():
        return 0
    lab = _labels(_morph(m, 2, 0))
    ids, counts = np.unique(lab[lab > 0], return_counts=True)
    if len(ids) == 0:
        return 0
    return int((counts >= max(24, int(0.03 * counts.max()))).sum())


def _seg(rgb, bg, noise, b, k):
    d = np.abs(rgb - bg).max(-1)
    cut = k * max(18.0, 3 * noise + 8)
    l, lb = rgb.mean(-1), bg.mean(-1)
    tint = np.abs((rgb - l[..., None]) - (bg - lb[..., None])).max(-1)
    shadow = (l < 0.98 * lb) & (l > 0.45 * lb) & (tint < 12) & (d < 4 * cut)
    m = (d > cut) & ~shadow
    m = _fill(_morph(_morph(m, 0, 1), 4, 3))
    m = _pieces(m)
    if m.sum() < 80 or m[b].mean() > 0.5:
        return None
    return m


def norm(m):
    ys, xs = np.nonzero(m)
    c = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = c.shape
    s = N / max(h, w)
    h2, w2 = max(1, round(h * s)), max(1, round(w * s))
    sm = np.asarray(Image.fromarray(c.astype(np.uint8) * 255).resize((w2, h2), Image.BILINEAR)) > 127
    o = np.zeros((N, N), bool)
    t, l = (N - h2) // 2, (N - w2) // 2
    o[t:t + h2, l:l + w2] = sm
    return o


def iou(a, b):
    a, b = norm(a), norm(b)
    return float((a & b).sum() / max(1, (a | b).sum()))


def aspect(m):
    ys, xs = np.nonzero(m)
    return float((xs.max() - xs.min() + 1) / (ys.max() - ys.min() + 1))


def photo_mask(png):
    rgb = rgb256(png)
    bg, noise, b = _plane(rgb)
    m = _seg(rgb, bg, noise, b, 1.0)
    if m is None:
        return None
    for k in (0.75, 1.25):
        o = _seg(rgb, bg, noise, b, k)
        if o is None or iou(m, o) < 0.8:
            return None
    return m, rgb


def render_mask(rgb):
    return (255 - rgb).max(-1) > 8


def profile(m):
    ys, xs = np.nonzero(m)
    c = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = c.shape
    wid = [float(c[int(i * h / BANDS):max(int(i * h / BANDS) + 1, int((i + 1) * h / BANDS))].any(0).sum() / w) for i in range(BANDS)]
    hei = [float(c[:, int(i * w / BANDS):max(int(i * w / BANDS) + 1, int((i + 1) * w / BANDS))].any(1).sum() / h) for i in range(BANDS)]
    return wid, hei


def lab(rgb):
    x = rgb / 255.0
    x = np.where(x > 0.04045, ((x + 0.055) / 1.055) ** 2.4, x / 12.92)
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = x @ M.T / np.array([0.9505, 1.0, 1.089])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def color(rgb, m):
    inner = _morph(m, 0, 2)
    inner = inner if inner.sum() >= 30 else m
    L = lab(rgb)[inner]
    C = np.hypot(L[:, 1], L[:, 2])
    g = np.abs(np.diff(lab(rgb)[..., 0], axis=0))[:, :-1] + np.abs(np.diff(lab(rgb)[..., 0], axis=1))[:-1]
    return {
        "L": float(L[:, 0].mean()),
        "a": float(L[:, 1].mean()),
        "b": float(L[:, 2].mean()),
        "C": float(C.mean()),
        "C90": float(np.percentile(C, 90)),
        "Lsd": float(L[:, 0].std()),
        "L5": float(np.percentile(L[:, 0], 5)),
        "L95": float(np.percentile(L[:, 0], 95)),
        "shine": float(((L[:, 0] > 88) & (C < 8)).mean()),
        "dark": float((L[:, 0] < 20).mean()),
        "edge": float(g[inner[:-1, :-1]].mean()),
    }


def photo_reference(png):
    res = photo_mask(png)
    if res is None:
        return None
    m, rgb = res
    return {
        "aspect": aspect(m),
        "components": _component_count(m),
        "color": color(rgb, m),
    }


def _floating_islands(mask):
    if mask.sum() < 40:
        return 0
    bridged = _morph(mask, 2, 0)
    lab_m = _labels(bridged)
    ids, counts = np.unique(lab_m[lab_m > 0], return_counts=True)
    if len(ids) <= 1:
        return 0
    largest = int(counts.max())
    small = 0
    for cid, cnt in zip(ids, counts):
        if cnt == largest:
            continue
        raw_area = int((mask & (lab_m == cid)).sum())
        if raw_area >= 12 and raw_area < 0.04 * largest:
            small += 1
    return small


def diagnose_render(ref, front_png, tilted=False):
    try:
        sheet = Image.open(io.BytesIO(front_png)).convert("RGB")
        w, h = sheet.size
        hw, hh = w // 2, h // 2
        tiles = []
        for y in (0, hh):
            for x in (0, hw):
                crop = sheet.crop((x, y, x + hw, y + hh)).resize((S, S), Image.BILINEAR)
                rgb = np.asarray(crop, dtype=np.float32)
                m = render_mask(rgb)
                tiles.append((rgb, m))
        notes = []
        if ref is None or ref["components"] == 1:
            float_views = sum(1 for _, m in tiles if _floating_islands(m) > 0)
            if float_views >= 2:
                notes.append(
                    "- Measured geometry check: detached small floating fragments appear in multiple front renders; attach every part solidly or remove stray floating pieces."
                )
        eye_masks = [(rgb, m) for rgb, m in tiles[:2] if m.sum() >= 60]
        all_aspects = [aspect(m) for _, m in tiles if m.sum() >= 60]
        if ref is not None and len(eye_masks) == 2:
            if not tilted and len(all_aspects) >= 3:
                p_asp = float(ref["aspect"])
                min_asp = min(all_aspects)
                max_asp = max(all_aspects)
                if min_asp > 1.32 * p_asp:
                    notes.append(
                        f"- Measured proportion check: front renders are noticeably wider/flatter than the target photo (render W:H ~ {min_asp:.2f} vs photo W:H ~ {p_asp:.2f}); adjust part dimensions so height-to-width matches the photo."
                    )
                elif max_asp < 0.74 * p_asp:
                    notes.append(
                        f"- Measured proportion check: front renders are noticeably narrower/taller than the target photo (render W:H ~ {max_asp:.2f} vs photo W:H ~ {p_asp:.2f}); adjust part dimensions so width-to-height matches the photo."
                    )
            if len(notes) < 2:
                c0 = color(eye_masks[0][0], eye_masks[0][1])
                c1 = color(eye_masks[1][0], eye_masks[1][1])
                r_L = 0.5 * (c0["L"] + c1["L"])
                r_C = 0.5 * (c0["C"] + c1["C"])
                r_Lsd = 0.5 * (c0["Lsd"] + c1["Lsd"])
                p_L = float(ref["color"]["L"])
                p_C = float(ref["color"]["C"])
                p_Lsd = float(ref["color"]["Lsd"])
                dark_washed = p_L < 35.0 and r_L > p_L + 12.0
                dark_crushed = (r_L < 17.0 and r_L < p_L - 6.0) or (r_L < 22.0 and p_Lsd >= 8.0 and r_Lsd < 0.55 * p_Lsd)
                if dark_crushed:
                    notes.append(
                        f"- Measured colour check: dark surfaces are crushed too close to a flat black silhouette (render L*={r_L:.0f}, contrast={r_Lsd:.1f} vs photo L*={p_L:.0f}, contrast={p_Lsd:.1f}); brighten lit fold ridges, cushion faces and raised piping so 3D form and seams read clearly on white."
                    )
                elif abs(r_L - p_L) > 18.0 or dark_washed or (p_C > 22.0 and r_C < 0.55 * p_C):
                    tone = (
                        "lighter / washed out" if dark_washed
                        else "darker" if r_L < p_L - 18.0
                        else "lighter" if r_L > p_L + 18.0
                        else "more washed out"
                    )
                    notes.append(
                        f"- Measured colour check: rendered surfaces read noticeably {tone} than the target photo (render L*={r_L:.0f}, chroma={r_C:.0f} vs photo L*={p_L:.0f}, chroma={p_C:.0f}); align material hex tones and saturation."
                    )
        if not notes:
            return ""
        return "\n\nMeasured checks on current renders:\n" + "\n".join(notes[:2])
    except Exception:
        return ""
