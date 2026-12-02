"""Image -> 20 features, exactly as in the paper (12 color features + 8 absorbance features).

Steps, all on the one photograph:
  1. orientation from EXIF, RGB, resize to a width of 2016 pixels (if wider);
  2. find the two dark holder arms and the cuvette bottom, and place the measuring region between the arms;
  3. color features: the mean R, G, B of the measuring region, expressed as RGB, chromaticity, HSV and CIELAB;
  4. absorbance features: in linear light, the liquid (median of the measuring region) against the white wall (100 %)
     and the dark holder arms (0 %): T = (liquid - dark) / (white - dark), A = -log10 T, per channel.
"""
import numpy as np
from PIL import Image, ImageOps

from . import colourconv

MAX_WIDTH = 2016
F12 = ["R", "G", "B", "r_norm", "g_norm", "b_norm", "H", "S", "V", "L*", "a*", "b*"]
OD8 = ["od_AR", "od_AG", "od_AB", "od_BmR", "od_BmG", "od_mean", "od_Bfrac", "od_Gfrac"]
F20 = F12 + OD8


def load_image(src):
    """Path, file object or PIL image -> PIL RGB image, upright, at most 2016 pixels wide."""
    im = src if isinstance(src, Image.Image) else Image.open(src)
    im = ImageOps.exif_transpose(im).convert("RGB")
    if im.width > MAX_WIDTH:
        im = im.resize((MAX_WIDTH, int(im.height * MAX_WIDTH / im.width)))
    return im


def detect_roi(a):
    """Measuring region between the dark holder arms, above the cuvette bottom. Returns (x0, y0, x1, y1, ok)."""
    g = a.mean(2); H, W = g.shape; cen = W // 2
    band = g[int(.28 * H):int(.55 * H)].mean(0)
    dark = np.where(band < 95)[0]
    near = dark[(dark > .42 * W) & (dark < .58 * W)]
    L, R = near[near < cen], near[near > cen]
    ok = len(L) > 0 and len(R) > 0
    lx = int(L.max()) if len(L) else int(.485 * W)
    rx = int(R.min()) if len(R) else int(.515 * W)
    if rx - lx < .03 * W:
        lx, rx = int(.485 * W), int(.515 * W); ok = False
    pad = int(.18 * (rx - lx)); x0, x1 = lx + pad, rx - pad
    strip = g[:, x0:x1].mean(1)
    ys = np.arange(int(.40 * H), int(.75 * H))
    below = ys[strip[ys] < 85]
    base = int(below.min()) if len(below) else int(.58 * H)
    if not len(below):
        ok = False
    return x0, base - int(.13 * H), x1, base - int(.025 * H), ok


def _lin(a):
    a = a / 255.0
    return np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)


def _arm_columns(g):
    H, W = g.shape
    band = g[int(.28 * H):int(.55 * H)].mean(0); dark = np.where(band < 95)[0]
    return dark[(dark > .42 * W) & (dark < .58 * W)], int(.28 * H), int(.55 * H)


def color_features(R, G, B):
    s = R + G + B + 1e-9; v = np.array([R, G, B]) / 255
    h = colourconv.rgb2hsv(v); l = colourconv.rgb2lab(v)
    return dict(zip(F12, [R, G, B, R / s, G / s, B / s, h[0], h[1], h[2], l[0], l[1], l[2]]))


def extract(im):
    """PIL image (from load_image) -> (features dict, region box, checks dict)."""
    a = np.asarray(im).astype(float); H, W, _ = a.shape; g = a.mean(2)
    x0, y0, x1, y1, roi_ok = detect_roi(a)
    raw = a[y0:y1, x0:x1].reshape(-1, 3).mean(0)
    f = color_features(*raw)
    A = _lin(a)
    wall_px = a[int(.05 * H):int(.15 * H), int(.10 * W):int(.28 * W)].reshape(-1, 3)
    wall = np.median(A[int(.05 * H):int(.15 * H), int(.10 * W):int(.28 * W)].reshape(-1, 3), 0)
    cols, r0, r1 = _arm_columns(g)
    arms = np.median(A[r0:r1][:, cols].reshape(-1, 3), 0) if len(cols) else np.zeros(3)
    liq = np.median(A[y0:y1, x0:x1].reshape(-1, 3), 0)
    T = np.clip((liq - arms) / np.maximum(wall - arms, 1e-6), 1e-4, 1); Ac = -np.log10(T); s = Ac.sum() + 1e-9
    f.update(od_AR=Ac[0], od_AG=Ac[1], od_AB=Ac[2], od_BmR=Ac[2] - Ac[0], od_BmG=Ac[2] - Ac[1], od_mean=Ac.mean(), od_Bfrac=Ac[2] / s, od_Gfrac=Ac[1] / s)
    checks = dict(region_found=bool(roi_ok), white_found=bool(wall_px.mean() > 120), arms_found=bool(len(cols) > 0))
    return {k: float(v) for k, v in f.items()}, (x0, y0, x1, y1), checks
