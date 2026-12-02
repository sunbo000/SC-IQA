"""Select LIVE-Wild images using saved raw-image CLIP features and distortion coverage."""

import argparse
from contextlib import nullcontext
import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from scipy.io import savemat
from scipy.stats import rankdata
from sklearn.cluster import KMeans

from distortion_distribution import (
    balance_distortions, centered_cosine, hybrid_features, local_artifact_profile,
    native_statistics_profile, response_severity,
)
from native_distortion_statistics import FEATURE_NAMES, LOCAL_ARTIFACT_FEATURE_NAMES, file_stats
from select_livew_distortion_coverage import read_profile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'Sample Chosen')]
import livew_NewScene_sample_chosen as base

LIVEW_MAT = 'livew_NewScene_sample_chosen_result.mat'
FEATURES = ('image_features_fp32.npy', 'livew_imgfeature_224.mat',
            'image_selection.csv', 'intermediates.npz')


def read_cache(path, files):
    config = json.loads((path / 'config.json').read_text())
    if not config['does_not_read_author_selection'] or config['count'] != 1169:
        raise ValueError(f'Expected 1,169 raw-image feature rows in {path}')
    for name in files:
        if base.digest_file(path / name) != config['outputs'][name]:
            raise ValueError(f'Cache checksum mismatch for {path / name}')
    return config


def read_response(cache, config):
    provenance = json.loads(cache.with_name('config.json').read_text())
    if (provenance['inputs']['clip']['sha256'] != config['clip_sha256']
            or provenance['clean_pixel_sha256'] != config['pixel_sha256']
            or base.digest_file(cache) != provenance['outputs'][cache.name]):
        raise ValueError('Synthetic distortion response cache does not match the LIVEW inputs')
    with np.load(cache, allow_pickle=False) as responses:
        np.testing.assert_array_equal(responses['row_index'], np.arange(config['count']))
        clean = responses['clean_margin'].astype(np.float64)[:, None]
        mild, strong = responses['degraded_margins'].astype(np.float64).transpose(2, 0, 1)
    return np.column_stack((clean - mild, mild - strong))


def selection(paper, v2, whole, source, weights, method, band, max_swaps, share, extra_profiles,
              criterion, difficulty, rank_penalty):
    native = residual = None
    if method in ('native', 'residual', 'hybrid'):
        native = centered_cosine(v2['crop_embeddings'], v2['class_text'])
        residual = native - centered_cosine(whole, v2['class_text'])
    direct_profile = method in ('local_artifact_cluster', 'native_statistics_cluster', 'profile_cluster')
    is_cluster_replacement = direct_profile or method in ('hybrid', 'hybrid_statistics', 'hybrid_response', 'native_cluster')
    if is_cluster_replacement:
        if method == 'native_cluster':
            features = v2['distortions']
        elif direct_profile:
            features = extra_profiles
        else:
            extra = residual if method == 'hybrid' else extra_profiles
            features = hybrid_features(paper['distortions'], extra, share)
        km = KMeans(n_clusters=7, random_state=82, n_init=10).fit(features)
        clusters, centroids = km.labels_, km.cluster_centers_
        distances = np.linalg.norm(features - centroids[clusters], axis=1, keepdims=True)
    else:
        features = paper['distortions']
        clusters, centroids, distances = (paper[key] for key in ('clusters', 'centroids', 'distances'))
    if method == 'response_criterion':
        # Allocate part of the joint score to robustness under controlled distortions.
        # Keep the masked uncertainty column and the five-prompt cluster geometry fixed.
        severity = response_severity(extra_profiles)
        columns = np.hstack((base.min2max(distances), difficulty, severity))
        scoring_weights = np.asarray((weights[0] * (1 - share), weights[1] * (1 - share), share))
    else:
        columns = np.hstack((base.min2max(distances), difficulty))
        scoring_weights = weights
    score = base.topsis(base.standard(columns), scoring_weights)
    order = np.argsort(rankdata(-score, method='min'))
    count = len(order) // 4
    arrays = dict(distortions=features, clusters=clusters, centroids=centroids, distances=distances,
                  quality=paper['quality'], std=paper['std'], difficulty=difficulty, score=score,
                  original_order=order)
    if is_cluster_replacement:
        return order[:count], order[count:], arrays
    if method == 'response_criterion':
        arrays.update(response_severity=severity, scoring_weights=scoring_weights)
        return order[:count], order[count:], arrays

    profile = {'native': native, 'residual': residual, 'original': paper['distortions'],
               'statistics': extra_profiles, 'response': extra_profiles}[method]
    transfer = np.argsort(-(whole @ source.T), axis=1)[:, :3].copy()
    support_cost = rank_penalty * np.argsort(order) / (len(order) - 1)
    train, test, swaps, trace = balance_distortions(order, count, transfer, profile,
                                                    band=band, max_swaps=max_swaps, criterion=criterion,
                                                    support_cost=support_cost)
    arrays.update(balancing_profile=profile, swap_rows=np.asarray(swaps, dtype=np.int64).reshape(-1, 2),
                  objective_trace=np.asarray(trace), all_livew_koniq_top_three=transfer)
    return train, test, arrays


def run(args):
    config = read_cache(args.paper, FEATURES)
    if args.v2 is not None:
        reference = read_cache(args.v2, ('image_features_fp32.npy', 'intermediates.npz'))
        for key in ('clip_sha256', 'metadata_sha256', 'pixel_sha256'):
            if config[key] != reference[key]:
                raise ValueError(f'Incompatible LIVEW feature caches ({key})')
        if config['outputs']['image_features_fp32.npy'] != reference['outputs']['image_features_fp32.npy']:
            raise ValueError('Whole-image features differ between LIVEW caches')
    source_config = json.loads(args.koniq_features.with_name('config.json').read_text())
    source_sha = base.digest_file(args.koniq_features)
    if source_sha != source_config['output_sha256'][args.koniq_features.name]:
        raise ValueError('KonIQ source feature checksum mismatch')
    source = np.load(args.koniq_features, allow_pickle=False)
    whole = np.load(args.paper / 'image_features_fp32.npy', allow_pickle=False)
    with (args.paper / 'image_selection.csv').open(encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    statistics = None
    response = None
    profile = None
    local_only = args.method == 'local_artifact_cluster'
    if args.method in ('statistics', 'hybrid_statistics', 'native_statistics_cluster', 'local_artifact_cluster'):
        paths = (Path(config['dataset']) / row['image_path'] for row in rows)
        statistics = file_stats(paths, local_artifacts_only=local_only)
        if local_only:
            statistics = local_artifact_profile(statistics)
        elif args.method == 'native_statistics_cluster':
            statistics = native_statistics_profile(statistics, args.native_whitening)
        else:
            low, high = np.quantile(statistics, [.01, .99], axis=0)
            statistics = np.clip(statistics, low, high)
    if args.method in ('response', 'hybrid_response', 'response_criterion'):
        response = read_response(args.response_cache, config)
    if args.method == 'profile_cluster':
        profile = read_profile(args.profile, args.profile_key, [row['image_path'] for row in rows])
    alternative_difficulty = None
    if args.difficulty_selection is not None:
        alternative_difficulty = read_cache(args.difficulty_selection, ('intermediates.npz',))
        for key in ('clip_sha256', 'metadata_sha256'):
            if alternative_difficulty[key] != config[key]:
                raise ValueError(f'Difficulty rows use a different {key}')
    v2_data = np.load(args.v2 / 'intermediates.npz', allow_pickle=False) if args.v2 else nullcontext()
    with np.load(args.paper / 'intermediates.npz', allow_pickle=False) as paper, v2_data as v2:
        if v2 is not None:
            np.testing.assert_array_equal(paper['distortions'], v2['paper_distortions'])
            np.testing.assert_array_equal(paper['quality'], v2['quality'])
        difficulty = paper['std']
        if alternative_difficulty is not None:
            with np.load(args.difficulty_selection / 'intermediates.npz', allow_pickle=False) as alt:
                np.testing.assert_array_equal(alt['quality'], paper['quality'])
                difficulty = alt['difficulty']
                if difficulty.shape != paper['std'].shape or not np.isfinite(difficulty).all():
                    raise ValueError('Invalid alternative difficulty')
        extra = response if response is not None else statistics
        if profile is not None:
            extra = profile
        train, test, arrays = selection(paper, v2, whole, source, np.asarray(args.weights),
                                        args.method, args.band, args.max_swaps, args.share,
                                        extra, args.criterion, difficulty, args.rank_penalty)
    args.out.mkdir(parents=True)
    savemat(args.out / LIVEW_MAT, {'train_ind': train[:, None], 'test_ind': test[:, None]})
    np.savez_compressed(args.out / 'intermediates.npz', train_ind=train, test_ind=test, **arrays)
    for name in FEATURES[:2]:
        shutil.copyfile(args.paper / name, args.out / name)
    ranks = np.argsort(np.r_[train, test]) + 1
    with (args.out / 'image_selection.csv').open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for index, row in enumerate(rows):
            row.update(split='train' if ranks[index] <= len(train) else 'test', rank=int(ranks[index]),
                       cluster=int(arrays['clusters'][index]),
                       centroid_distance=float(arrays['distances'][index, 0]),
                       uncertainty=float(arrays['difficulty'][index, 0]),
                       topsis_score=float(arrays['score'][index]))
            writer.writerow(row)
    metadata = {key: config[key] for key in ('dataset', 'count', 'clip_sha256', 'metadata_sha256',
                                              'pixel_sha256', 'image_feature_precision',
                                              'does_not_read_author_selection')}
    metadata.update(method=args.method, topsis_weights=args.weights, fraction=.25, label_inputs=[],
                    train_count=len(train), test_count=len(test),
                    paper_cache={'path': str(args.paper.resolve()), 'sha256': base.digest_file(args.paper / 'config.json')},
                    source_features_sha256=source_sha, script_sha256=base.digest_file(Path(__file__)),
                    distribution_sha256=base.digest_file(Path(__file__).with_name('distortion_distribution.py')),
                    outputs={name: base.digest_file(args.out / name) for name in (*FEATURES, LIVEW_MAT)})
    if args.v2 is not None:
        metadata['v2_cache'] = {'path': str(args.v2.resolve()), 'sha256': base.digest_file(args.v2 / 'config.json')}
    if statistics is not None:
        names = LOCAL_ARTIFACT_FEATURE_NAMES if local_only else FEATURE_NAMES
        metadata.update(statistics_features=list(names),
                        statistics_sha256=base.digest_file(Path(__file__).with_name('native_distortion_statistics.py')))
        if not local_only:
            metadata['statistics_clipping_percentiles'] = [1, 99]
    if response is not None:
        metadata.update(response_cache={'path': str(args.response_cache.resolve()),
                                       'sha256': base.digest_file(args.response_cache)})
    if alternative_difficulty is not None:
        metadata.update(difficulty_selection={'path': str(args.difficulty_selection.resolve()),
                                              'sha256': base.digest_file(args.difficulty_selection / 'config.json')})
    if args.method.startswith('hybrid'):
        metadata.update(extra_energy_share=args.share, profile_dims=arrays['distortions'].shape[1])
    elif args.method == 'native_cluster':
        metadata.update(profile_dims=arrays['distortions'].shape[1])
    elif args.method == 'local_artifact_cluster':
        metadata.update(profile_dims=arrays['distortions'].shape[1], statistics_standardization='pool_zscore')
    elif args.method == 'native_statistics_cluster':
        metadata.update(profile_dims=arrays['distortions'].shape[1],
                        native_whitening=args.native_whitening,
                        variance_floor=.25 if args.native_whitening else None)
    elif args.method == 'profile_cluster':
        metadata.update(profile_dims=profile.shape[1], profile_key=args.profile_key,
                        profile={'path': str(args.profile.resolve()), 'sha256': base.digest_file(args.profile)})
    elif args.method == 'response_criterion':
        metadata.update(scoring_weights=arrays['scoring_weights'].tolist(),
                        response_transition_dimensions=6, severity_cap_percentile=97.5)
    else:
        metadata.update(cutoff_band_per_side=args.band, max_swaps=args.max_swaps, criterion=args.criterion,
                        rank_penalty=args.rank_penalty,
                        profile_dims=arrays['balancing_profile'].shape[1],
                        swaps=arrays['swap_rows'].tolist(), objective_trace=arrays['objective_trace'].tolist())
    (args.out / 'config.json').write_text(json.dumps(metadata, indent=2, allow_nan=False) + '\n')
    print(f'{args.method}: {len(train)} train / {len(test)} test, '
          f'{len(set(train) - set(arrays["original_order"][:len(train)]))} coverage swaps', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('paper', 'koniq-features', 'out'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--v2', type=Path, help='Required for methods using v2 prompt features')
    parser.add_argument('--method', choices=('native', 'native_cluster', 'residual', 'original', 'statistics', 'response',
                                             'hybrid', 'hybrid_statistics', 'hybrid_response',
                                             'response_criterion', 'native_statistics_cluster', 'local_artifact_cluster',
                                             'profile_cluster'),
                        required=True)
    parser.add_argument('--profile', type=Path, help='Ordered per-image features for --method profile_cluster')
    parser.add_argument('--profile-key', default='features')
    parser.add_argument('--response-cache', type=Path,
                        help='Cached quality-logit margins for two synthetic severities per distortion')
    parser.add_argument('--difficulty-selection', type=Path,
                        help='Optional matched ablation with an existing label-free difficulty array')
    parser.add_argument('--weights', type=float, nargs=2, default=(.05, .95))
    parser.add_argument('--criterion', choices=('mmd', 'information'), default='mmd')
    parser.add_argument('--rank-penalty', type=float, default=0,
                        help='Optional cost on normalized original TOPSIS rank for coverage swaps')
    parser.add_argument('--band', type=int, default=96)
    parser.add_argument('--max-swaps', type=int, default=8)
    parser.add_argument('--share', type=float, default=.10)
    parser.add_argument('--native-whitening', type=float, default=0.,
                        help='Power of the covariance eigenvalues used to scale native statistics')
    args = parser.parse_args()
    if min(args.weights) < 0 or not np.isclose(sum(args.weights), 1):
        parser.error('--weights must be nonnegative and sum to 1')
    if not 0 < args.share < 1 or min(args.band, args.max_swaps) < 1:
        parser.error('Expected 0 < --share < 1 and positive --band and --max-swaps')
    if not np.isfinite(args.rank_penalty) or args.rank_penalty < 0:
        parser.error('--rank-penalty must be finite and nonnegative')
    if not 0 <= args.native_whitening <= .5:
        parser.error('--native-whitening must lie between 0 and .5')
    if args.method in ('native', 'native_cluster', 'residual', 'hybrid') and args.v2 is None:
        parser.error(f'{args.method} requires --v2')
    if args.method == 'profile_cluster' and args.profile is None:
        parser.error('profile_cluster requires --profile')
    if args.method in ('response', 'hybrid_response', 'response_criterion') and args.response_cache is None:
        parser.error('Response methods require --response-cache')
    run(args)


if __name__ == '__main__':
    main()
