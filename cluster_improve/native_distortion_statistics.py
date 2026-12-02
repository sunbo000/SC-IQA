"""Extract native-resolution image statistics for distortion clustering."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial

import cv2
import numpy as np

FEATURE_NAMES = (
    'dark_pixel_fraction', 'bright_pixel_fraction', 'luma_median', 'luma_p90_p10',
    'local_luma_contrast', 'chroma_median', 'chroma_p90', 'color_imbalance',
    'fine_edge_strength', 'fine_to_coarse_edge_ratio', 'flat_patch_noise', 'jpeg_grid_excess',
    'neighbor_repeat_excess', 'strong_edge_halo',
)
LOCAL_ARTIFACT_FEATURE_NAMES = FEATURE_NAMES[9:13]


def _mean_gradient(luma):
    return (np.abs(np.diff(luma, axis=0)).mean() + np.abs(np.diff(luma, axis=1)).mean()) / 2


def _jpeg_grid_excess(luma):
    scores = []
    for view in (luma, luma.T):
        diffs = np.abs(np.diff(view, axis=1)).mean(0)
        offsets = np.array([np.mean(diffs[i::8]) for i in range(8)])
        scores.append(offsets.max() / (np.median(offsets) + 1e-4) - 1.)
    excess = np.mean(scores)
    return np.log1p(excess) if excess > -1. else 0.


def statistics_from_bgr(bgr, *, local_artifacts_only=False):
    """Return the original 14 statistics or just the four local artifact statistics."""
    if bgr.ndim != 3 or bgr.shape[2] != 3 or bgr.dtype != np.uint8:
        raise ValueError('Expected an H×W×3 BGR uint8 image')
    if min(bgr.shape[:2]) < 16:
        raise ValueError('Native distortion statistics need a complete 16×16 block')

    luma = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.
    coarse = cv2.GaussianBlur(luma, (0, 0), 2., borderType=cv2.BORDER_REFLECT)
    fine_edge = _mean_gradient(luma)

    height_blocks, width_blocks = (length // 16 for length in luma.shape)
    samples = luma[:16 * height_blocks, :16 * width_blocks]
    blocks = samples.reshape(height_blocks, 16, width_blocks, 16).transpose(0, 2, 1, 3)
    bands = (samples[::2, ::2] - samples[1::2, ::2] - samples[::2, 1::2] + samples[1::2, 1::2]) / 2.
    bands = bands.reshape(height_blocks, 8, width_blocks, 8).transpose(0, 2, 1, 3)
    local_std = blocks.std(axis=(2, 3)).ravel()
    local_mad = np.median(np.abs(bands), axis=(2, 3)).ravel()
    flat = local_std <= np.quantile(local_std, .25)

    repeat = np.mean([np.mean(np.abs(np.diff(view, axis=1)) < (1. / 255.)) for view in (luma, luma.T)])
    artifacts = (
        np.log((fine_edge + 1e-4) / (_mean_gradient(coarse) + 1e-4)),
        np.log(np.median(local_mad[flat]) + 1e-4), _jpeg_grid_excess(luma), repeat,
    )
    if local_artifacts_only:
        return np.array(artifacts)

    smooth = cv2.GaussianBlur(luma, (0, 0), 1., borderType=cv2.BORDER_REFLECT)
    edge = np.hypot(cv2.Sobel(smooth, -1, 1, 0, ksize=3), cv2.Sobel(smooth, -1, 0, 1, ksize=3))
    steep = edge > np.quantile(edge, .9)
    halo = np.mean(np.abs(luma - smooth)[steep]) if steep.any() else 0.
    color = bgr.astype(np.float32) / 255.
    chroma = color.max(2) - color.min(2)
    channels = color.mean((0, 1))
    q10, q50, q90 = np.quantile(luma, [.1, .5, .9])
    c50, c90 = np.quantile(chroma, [.5, .9])
    return np.array((
        (luma < .025).mean(), (luma > .975).mean(), q50, q90 - q10,
        np.median(local_std), c50, c90, channels.max() - channels.min(),
        np.log(fine_edge + 1e-4), *artifacts, halo / (fine_edge + 1e-4),
    ))


def visual_stats(path, *, local_artifacts_only=False):
    """Decode an image from disk and compute statistics without resizing it."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f'Cannot decode image: {path}')
    return statistics_from_bgr(bgr, local_artifacts_only=local_artifacts_only)


def file_stats(paths, jobs=6, *, local_artifacts_only=False):
    """Compute a matrix of raw features in the same order as the input paths."""
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        read = partial(visual_stats, local_artifacts_only=local_artifacts_only)
        return np.stack(list(pool.map(read, paths)))
