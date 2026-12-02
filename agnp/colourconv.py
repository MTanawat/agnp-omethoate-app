"""Pure-numpy sRGB -> HSV / CIE L*a*b* conversions for one averaged color.
Identical to scikit-image 0.25.2 skimage.color.rgb2hsv / rgb2lab (D65, 2-degree observer)."""
import numpy as np

_XYZ_FROM_RGB = np.array([[0.412453, 0.357580, 0.180423], [0.212671, 0.715160, 0.072169], [0.019334, 0.119193, 0.950227]])
_WHITE_D65 = np.array([0.95047, 1.0, 1.08883])


def rgb2hsv(rgb):
    """RGB in [0, 1] -> (H, S, V), each in [0, 1]."""
    r, g, b = (float(v) for v in np.asarray(rgb, dtype=float).ravel()[:3])
    mx, mn = max(r, g, b), min(r, g, b); delta = mx - mn
    v = mx; s = delta / mx if mx > 0 else 0.0
    if delta == 0: h = 0.0
    elif mx == r: h = (g - b) / delta
    elif mx == g: h = 2.0 + (b - r) / delta
    else: h = 4.0 + (r - g) / delta
    return np.array([(h / 6.0) % 1.0, s, v])


def rgb2lab(rgb):
    """sRGB in [0, 1] -> (L*, a*, b*) under D65."""
    arr = np.asarray(rgb, dtype=float).ravel()[:3].copy()
    mask = arr > 0.04045
    arr[mask] = ((arr[mask] + 0.055) / 1.055) ** 2.4; arr[~mask] /= 12.92
    t = (_XYZ_FROM_RGB @ arr) / _WHITE_D65
    mask = t > 0.008856
    t[mask] = np.cbrt(t[mask]); t[~mask] = 7.787 * t[~mask] + 16.0 / 116.0
    x, y, z = t
    return np.array([116.0 * y - 16.0, 500.0 * (x - y), 200.0 * (y - z)])
