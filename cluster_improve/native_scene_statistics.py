"""Extract NIQE-style luminance features without fitting a reference or quality score."""

from concurrent.futures import ThreadPoolExecutor
from math import lgamma

import cv2
import numpy as np

FEATURE_NAMES = tuple(
    f'{scale}_{feature}'
    for scale in ('native', 'half')
    for feature in ('mscn_shape', 'mscn_scale', *(
        f'{direction}_{parameter}'
        for direction in ('horizontal', 'vertical', 'diagonal_down', 'diagonal_up')
        for parameter in ('shape', 'mean', 'left_scale', 'right_scale')
    ))
)

# Moment-ratio lookup for the asymmetric generalized Gaussian shape and scale.
_SHAPES = np.arange(200, 10001, dtype=np.float64) / 1000
_LG1, _LG2, _LG3 = (
    np.array([lgamma(multiplier / shape) for shape in _SHAPES])
    for multiplier in (1, 2, 3)
)
_MOMENT_RATIOS = np.exp(2 * _LG2 - _LG1 - _LG3)
_SCALE_FACTORS = np.exp((_LG1 - _LG3) / 2)
_MEAN_FACTORS = np.exp(_LG2 - _LG1)
_ZERO_DISTRIBUTION = (_SHAPES[0], 0., 0., 0.)


def _distribution(values):
    squared = values * values
    second_moment = squared.mean(dtype=np.float64)
    if second_moment == 0:
        return _ZERO_DISTRIBUTION

    negative = values < 0
    positive = values > 0
    left = np.sqrt(squared.sum(where=negative, dtype=np.float64) / max(1, negative.sum()))
    right = np.sqrt(squared.sum(where=positive, dtype=np.float64) / max(1, positive.sum()))
    moment_ratio = np.abs(values).mean(dtype=np.float64)**2 / second_moment
    corrected_ratio = moment_ratio * (left**3 + right**3) * (left + right) / (left**2 + right**2)**2
    upper = np.searchsorted(_MOMENT_RATIOS, corrected_ratio).clip(1, len(_SHAPES) - 1)
    lower = upper - 1
    index = lower if corrected_ratio - _MOMENT_RATIOS[lower] <= _MOMENT_RATIOS[upper] - corrected_ratio else upper
    left *= _SCALE_FACTORS[index]
    right *= _SCALE_FACTORS[index]
    return _SHAPES[index], (right - left) * _MEAN_FACTORS[index], left, right


def _scale_features(luma):
    if luma.min() == luma.max():
        return [_SHAPES[0], 0., *(_ZERO_DISTRIBUTION * 4)]
    mean = cv2.GaussianBlur(luma, (7, 7), 7 / 6, borderType=cv2.BORDER_REPLICATE)
    variance = cv2.GaussianBlur(luma * luma, (7, 7), 7 / 6, borderType=cv2.BORDER_REPLICATE) - mean * mean
    coefficients = (luma - mean) / (1 + np.sqrt(np.maximum(variance, 0)))
    shape, _, left, right = _distribution(coefficients)
    features = [shape, (left + right) / 2]
    # Adjacent pairs are formed within the image, including no wrapped borders.
    features.extend(_distribution(coefficients[:, 1:] * coefficients[:, :-1]))
    features.extend(_distribution(coefficients[1:] * coefficients[:-1]))
    features.extend(_distribution(coefficients[1:, 1:] * coefficients[:-1, :-1]))
    features.extend(_distribution(coefficients[:-1, 1:] * coefficients[1:, :-1]))
    return features


def statistics_from_bgr(bgr):
    """Return 36 raw native and half-scale statistics in FEATURE_NAMES order."""
    if bgr.ndim != 3 or bgr.shape[2] != 3 or bgr.dtype != np.uint8:
        raise ValueError('Expected an H×W×3 BGR uint8 image')
    if min(bgr.shape[:2]) < 4:
        raise ValueError('Image must have a height and width of at least four pixels')
    luma = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    height, width = luma.shape
    half = cv2.resize(luma, (width // 2, height // 2), interpolation=cv2.INTER_AREA)
    return np.array(_scale_features(luma) + _scale_features(half), dtype=np.float64)


def visual_stats(path):
    """Decode a source image and compute its luminance features."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f'Cannot decode image: {path}')
    return statistics_from_bgr(bgr)


def file_stats(paths, jobs=6):
    """Return feature rows in the order of the input paths."""
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        return np.stack(list(pool.map(visual_stats, paths)))
