"""Select LIVE-Wild and KonIQ training rows using original-image CLIP features.

Generate the LIVE-Wild baseline cache with Sample Chosen/livew_NewScene_sample_chosen.py.
Use data_preprocess.py to extract L2-normalized FP32 ViT-B/32 features for KonIQ.
Supply the KonIQ feature file in the same row order as the training data. With
these cached inputs, this selector runs on CPU using NumPy and SciPy.
"""

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import savemat
from scipy.spatial.distance import cdist
from scipy.stats import rankdata


CLIP_SHA256 = '40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af'
ALPHA = 0.75
RESIDUAL_WEIGHT = 0.15
NEIGHBOR_COUNT = 20
ZERO_SQUARED_NORM = 1e-12
TOPSIS_WEIGHTS = (0.05, 0.95)
TRAIN_FRACTION = 0.25
LIVEW_SPLIT = 'livew_NewScene_sample_chosen_result.mat'
KONIQ_SPLIT = 'livew_ExistingScene_sample_chosen.mat'


@dataclass(frozen=True)
class Baseline:
    config: dict
    features: np.ndarray
    distortions: np.ndarray
    clusters: np.ndarray
    centroids: np.ndarray
    distances: np.ndarray
    quality: np.ndarray
    text_directions: np.ndarray
    train_indices: np.ndarray
    test_indices: np.ndarray


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def split_scores(distances, difficulty, weights=TOPSIS_WEIGHTS, fraction=TRAIN_FRACTION):
    """Return TOPSIS scores and rank-ordered, zero-based train and test indices."""
    criteria = np.concatenate((distances.max() - distances, difficulty), axis=1)
    norms = np.linalg.norm(criteria, axis=0)
    norms[norms == 0] = 1
    criteria = criteria / norms
    maximum, minimum = criteria.max(axis=0), criteria.min(axis=0)
    weights = np.asarray(weights)
    positive = np.sqrt(((criteria - maximum) ** 2 * weights).sum(axis=1))
    negative = np.sqrt(((criteria - minimum) ** 2 * weights).sum(axis=1))
    score = negative / (positive + negative)
    order = np.argsort(rankdata(-score, method='min'))
    count = int(len(order) * fraction)
    return score, order[:count], order[count:]


def load_baseline(directory):
    """Load and verify the original selector's manifested cache in LIVE-Wild row order."""
    directory = Path(directory)
    config = json.loads((directory / 'config.json').read_text(encoding='utf-8'))
    if (not config['does_not_read_author_selection'] or config['clip_sha256'] != CLIP_SHA256
            or config['count'] != 1169 or config['fraction'] != TRAIN_FRACTION
            or config['topsis_weights'] != list(TOPSIS_WEIGHTS)):
        raise ValueError('Expected the original ViT-B/32 LIVE-Wild selector cache at weights 0.05/0.95')

    feature_path = directory / 'image_features_fp32.npy'
    arrays_path = directory / 'intermediates.npz'
    text_path = directory / 'normalized_text_vectors.npz'
    for path in (feature_path, arrays_path, text_path):
        if file_sha256(path) != config['outputs'][path.name]:
            raise ValueError(f'Baseline file differs from its manifest: {path}')

    features = np.load(feature_path, allow_pickle=False)
    if (features.shape != (config['count'], 512) or features.dtype != np.float32
            or not np.allclose(np.linalg.norm(features, axis=1), 1, rtol=0, atol=1e-6)):
        raise ValueError('Expected 1,169 L2-normalized FP32 ViT-B/32 image features')

    with np.load(arrays_path, allow_pickle=False) as archive:
        distortions, clusters, centroids = archive['distortions'], archive['clusters'], archive['centroids']
        distances, quality = archive['distances'], archive['quality']
        train, test = archive['train_ind'], archive['test_ind']
        if (quality.shape != (len(features), 3) or quality.dtype != np.float32
                or not np.isfinite(quality).all() or np.any((quality < 0) | (quality > 1))
                or distances.shape != (len(features), 1) or not np.isfinite(distances).all()):
            raise ValueError('Invalid cached quality probabilities or cluster distances')
        difficulty = quality.std(axis=1, keepdims=True)
        _, expected_train, expected_test = split_scores(distances, difficulty)
        if not (np.array_equal(difficulty, archive['std']) and np.array_equal(train, expected_train)
                and np.array_equal(test, expected_test)):
            raise ValueError('Original difficulty and LIVE-Wild split could not be reproduced from the cache')

    with np.load(text_path, allow_pickle=False) as archive:
        pairs = np.stack([archive[f'v{index}'] for index in range(8)]).astype(np.float32)
    if pairs.shape != (8, 2, features.shape[1]) or not np.isfinite(pairs).all():
        raise ValueError('Expected five distortion and three quality prompt pairs from the original selector')
    directions = pairs[:, 0] - pairs[:, 1]
    return Baseline(config, features, distortions, clusters, centroids, distances, quality, directions, train, test)


def load_koniq_features(path):
    """Load the caller's original-order, L2-normalized KonIQ ViT-B/32 vectors."""
    features = np.load(path, allow_pickle=False)
    if (not isinstance(features, np.ndarray) or features.ndim != 2 or features.shape[1] != 512
            or len(features) < 3 or features.dtype != np.float32
            or not np.allclose(np.linalg.norm(features, axis=1), 1, rtol=0, atol=1e-6)):
        raise ValueError('KonIQ feature file must be an L2-normalized FP32 array with shape (rows, 512)')
    return features


def select_koniq(features, train_indices, koniq_features):
    """Return per-image top three matches, their sorted union, and its complement."""
    similarity = features[train_indices] @ koniq_features.T
    top_three = np.argsort(-similarity, axis=1)[:, :3].copy()
    train = np.unique(top_three)
    test = np.setdiff1d(np.arange(len(koniq_features)), train)
    return top_three, train, test


def local_neighbors(features, directions):
    vectors = features.astype(np.float64)
    prompt_directions = directions.astype(np.float64)
    basis, triangle = np.linalg.qr(prompt_directions.T)
    if np.linalg.matrix_rank(triangle) != len(prompt_directions):
        raise ValueError('Expected eight independent prompt directions')

    content = vectors - (vectors @ basis) @ basis.T
    norms = np.linalg.norm(content, axis=1, keepdims=True)
    if np.any(norms <= np.finfo(content.dtype).eps):
        raise ValueError('Image has zero content norm after removing prompt directions')
    content /= norms
    content_distances = np.maximum(1 - content @ content.T, 0)
    distortion_ranks = (rankdata(vectors @ prompt_directions[:5].T, axis=0) - 1) / (len(vectors) - 1)
    distortion_distances = cdist(distortion_ranks, distortion_ranks, 'sqeuclidean')
    pairs = np.triu_indices(len(vectors), k=1)
    content_scale = np.median(content_distances[pairs])
    distortion_scale = np.median(distortion_distances[pairs])
    if min(content_scale, distortion_scale) <= 0:
        raise ValueError('Content and distortion distances need positive pairwise medians')
    joint = (content_distances / content_scale + distortion_distances / distortion_scale) / 2
    np.fill_diagonal(joint, np.inf)
    neighbors = np.argsort(joint, axis=1, kind='stable')[:, :NEIGHBOR_COUNT]
    distances = np.take_along_axis(joint, neighbors, axis=1)
    return neighbors, distances, np.array([content_scale, distortion_scale])


def local_residual_difficulty(baseline, alpha=ALPHA):
    """Return the mixed difficulty and the intermediate values that determine it."""
    if not 0 <= alpha <= 1:
        raise ValueError('Alpha must be between zero and one')
    directions = baseline.text_directions
    margins = 100 * (baseline.features @ directions[5:].T)
    shifts = margins[:, 1:] - margins[:, :1]
    offsets = np.median(shifts, axis=0)
    residuals = shifts - offsets
    rms = np.sqrt(np.mean(residuals ** 2, axis=1))

    neighbors, distances, scales = local_neighbors(baseline.features, directions)
    neighbor_median = np.median(residuals[neighbors], axis=1)
    squared_norm = np.sum(residuals * residuals, axis=1)
    usable = squared_norm > ZERO_SQUARED_NORM
    projection = np.sum(residuals * neighbor_median, axis=1)
    support = np.divide(projection, squared_norm, out=np.zeros_like(projection), where=usable)
    support = np.clip(support, 0, 1)
    supported_rms = rms * np.sqrt((1 - alpha) + alpha * support ** 2)

    original = baseline.quality.std(axis=1)
    original_norm, residual_norm = np.linalg.norm(original), np.linalg.norm(supported_rms)
    if min(original_norm, residual_norm) <= 0:
        raise ValueError('Both difficulty components need a positive L2 norm')
    difficulty = ((1 - RESIDUAL_WEIGHT) * original / original_norm
                  + RESIDUAL_WEIGHT * supported_rms / residual_norm)[:, None]
    return dict(difficulty=difficulty, original_difficulty=original, quality_margins=margins,
                branch_shift_medians=offsets, mask_residuals=residuals, logit_residual_rms=rms,
                neighbors=neighbors, neighbor_distances=distances, distance_scales=scales,
                neighbor_median_residuals=neighbor_median, local_support=support, zero_norm_residuals=~usable,
                supported_logit_residual_rms=supported_rms)


def write_selection(out, train, test, koniq_train, koniq_test, arrays, metadata):
    """Write the two training-compatible splits, replay arrays, and a hash manifest."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    paths = [out / name for name in (LIVEW_SPLIT, KONIQ_SPLIT, 'intermediates.npz', 'config.json')]
    livew_path, koniq_path, arrays_path, config_path = paths
    try:
        savemat(livew_path, {'train_ind': train[:, None], 'test_ind': test[:, None]})
        savemat(koniq_path, {'train_ind': koniq_train[:, None], 'test_ind': koniq_test[:, None]})
        replay = dict(arrays, train_ind=train, test_ind=test, koniq_train_indices=koniq_train, koniq_test_indices=koniq_test)
        np.savez_compressed(arrays_path, **replay)
        config = dict(metadata, train_count=len(train), test_count=len(test),
                      koniq_train_count=len(koniq_train), koniq_test_count=len(koniq_test),
                      outputs={path.name: file_sha256(path) for path in paths[:-1]})
        config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    except BaseException:
        for path in paths:
            path.unlink(missing_ok=True)
        out.rmdir()
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', required=True, type=Path, help='Cache directory from the original LIVE-Wild selector')
    parser.add_argument('--koniq-features', required=True, type=Path, help='Normalized FP32 ViT-B/32 KonIQ .npy in training row order')
    parser.add_argument('--out', required=True, type=Path, help='New output directory for the splits and audit data')
    args = parser.parse_args()

    baseline = load_baseline(args.baseline)
    koniq = load_koniq_features(args.koniq_features)
    arrays = local_residual_difficulty(baseline)
    score, train, test = split_scores(baseline.distances, arrays['difficulty'])
    top_three, koniq_train, koniq_test = select_koniq(baseline.features, train, koniq)
    arrays.update(score=score, quality=baseline.quality, distances=baseline.distances, koniq_top_three=top_three,
                  original_train_indices=baseline.train_indices, original_test_indices=baseline.test_indices)
    metadata = dict(selection_method='locally_supported_logit_residual_alpha75', alpha=ALPHA,
                    residual_weight=RESIDUAL_WEIGHT, neighbor_count=NEIGHBOR_COUNT,
                    zero_squared_norm=ZERO_SQUARED_NORM, topsis_weights=TOPSIS_WEIGHTS, fraction=TRAIN_FRACTION,
                    clip_sha256=CLIP_SHA256, label_inputs=[], index_base=0,
                    baseline_config_sha256=file_sha256(args.baseline / 'config.json'),
                    koniq_features_sha256=file_sha256(args.koniq_features), script_sha256=file_sha256(__file__))
    write_selection(args.out, train, test, koniq_train, koniq_test, arrays, metadata)
    print(f'LIVE-Wild {len(train)}/{len(test)}, KonIQ {len(koniq_train)}/{len(koniq_test)} train/test rows in {args.out}')


if __name__ == '__main__':
    main()
