"""Refine the local-residual split to match the pool's joint distortion CDF."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from locally_supported_logit_residual import (
    ALPHA as PARENT_ALPHA,
    TOPSIS_WEIGHTS,
    TRAIN_FRACTION,
    file_sha256,
    load_baseline,
    load_koniq_features,
    local_residual_difficulty,
    select_koniq,
    split_scores,
    write_selection,
)


CUTOFF_HALF_WIDTH = 48
MAX_SWAPS = 8


def distortion_percentiles(baseline):
    features = baseline.features.astype(np.float64)
    directions = baseline.text_directions[:5].astype(np.float64)
    margins = features @ directions.T
    return (rankdata(margins, axis=0) - 1) / (len(features) - 1)


def orthant_indicators(percentiles):
    """Count joint lower and upper orthants anchored at each image in the pool."""
    lower = np.all(percentiles[:, None, :] <= percentiles[None, :, :], axis=2)
    return np.concatenate((lower, lower.T), axis=1).astype(np.float64)


def refine(distances, parent_difficulty, parent_train, parent_test, transfer, source_count, percentiles):
    indicators = orthant_indicators(percentiles)
    pool_mean = indicators.mean(axis=0)
    train, test = parent_train, parent_test
    difficulty = parent_difficulty.copy()
    incumbents = parent_train[-CUTOFF_HALF_WIDTH:]
    challengers = parent_test[:CUTOFF_HALF_WIDTH]
    counts = np.bincount(transfer[train].ravel(), minlength=source_count)
    parent_union = counts > 0
    residual = indicators[train].mean(axis=0) - pool_mean
    objective_trace = [np.mean(residual ** 2)]
    swaps = []
    used = set()

    for _ in range(MAX_SWAPS):
        proposals = []
        for added in challengers:
            added_source = transfer[added]
            if added in used or not parent_union[added_source].all():
                continue
            after_add = counts.copy()
            after_add[added_source] += 1
            for removed in incumbents:
                if removed in used or not (after_add[transfer[removed]] > 1).all():
                    continue
                change = (indicators[added] - indicators[removed]) / len(train)
                delta = np.mean(change * (2 * residual + change))
                if delta < 0:
                    gap = abs(float(parent_difficulty[removed, 0] - parent_difficulty[added, 0]))
                    proposals.append((delta, gap, removed, added))

        for delta, _, removed, added in sorted(proposals):
            adjusted = difficulty.copy()
            adjusted[[removed, added]] = adjusted[[added, removed]]
            _, selected, heldout = split_scores(distances, adjusted)
            expected = np.sort(np.r_[train[train != removed], added])
            if np.array_equal(np.sort(selected), expected):
                break
        else:
            break

        difficulty, train, test = adjusted, selected, heldout
        residual = indicators[train].mean(axis=0) - pool_mean
        objective = np.mean(residual ** 2)
        if objective >= objective_trace[-1] or not np.isclose(
            objective - objective_trace[-1], delta, atol=1e-11, rtol=0
        ):
            raise RuntimeError('Accepted swap did not lower the joint CDF error as predicted')
        counts[transfer[removed]] -= 1
        counts[transfer[added]] += 1
        if not np.array_equal(counts > 0, parent_union):
            raise RuntimeError('Accepted swap changed the KonIQ selection')
        used.update((removed, added))
        swaps.append((removed, added))
        objective_trace.append(objective)

    score, ranked_train, ranked_test = split_scores(distances, difficulty)
    if not np.array_equal(train, ranked_train) or not np.array_equal(test, ranked_test):
        raise RuntimeError('Final split disagrees with the TOPSIS ranking')
    if not np.array_equal(np.sort(difficulty[:, 0]), np.sort(parent_difficulty[:, 0])):
        raise RuntimeError('Final difficulty values are not a permutation of the parent values')

    swap_rows = np.asarray(swaps, dtype=np.int64).reshape(-1, 2)
    parent_ranks = np.argsort(np.r_[parent_train, parent_test])
    audit = dict(difficulty=difficulty, score=score, swap_rows=swap_rows,
                 zero_based_parent_ranks=parent_ranks[swap_rows], objective_trace=np.array(objective_trace),
                 cutoff_incumbents=incumbents, cutoff_challengers=challengers)
    return train, test, audit


def run(baseline_dir, koniq_file, out):
    baseline = load_baseline(baseline_dir)
    koniq_features = load_koniq_features(koniq_file)
    parent = local_residual_difficulty(baseline, alpha=PARENT_ALPHA)
    parent_difficulty = parent['difficulty']
    parent_score, parent_train, parent_test = split_scores(baseline.distances, parent_difficulty)
    transfer, _, _ = select_koniq(baseline.features, np.arange(len(baseline.features)), koniq_features)
    percentiles = distortion_percentiles(baseline)
    train, test, audit = refine(baseline.distances, parent_difficulty, parent_train, parent_test,
                                transfer, len(koniq_features), percentiles)

    top_three, koniq_train, koniq_test = select_koniq(baseline.features, train, koniq_features)
    parent_koniq_train = np.unique(transfer[parent_train])
    if not np.array_equal(top_three, transfer[train]) or not np.array_equal(koniq_train, parent_koniq_train):
        raise RuntimeError('Final KonIQ top-three selection does not match the parent union')

    arrays = dict(audit, distortion_ranks=percentiles, distortions=baseline.distortions,
                  clusters=baseline.clusters, centroids=baseline.centroids, distances=baseline.distances,
                  quality=baseline.quality, parent_difficulty=parent_difficulty, parent_score=parent_score,
                  parent_train_indices=parent_train, parent_test_indices=parent_test,
                  all_livew_koniq_top_three=transfer, koniq_top_three=top_three)
    trace = audit['objective_trace']
    metadata = dict(
        selection_method='source_stable_distortion_cdf', parent_alpha=PARENT_ALPHA, fraction=TRAIN_FRACTION,
        topsis_weights=list(TOPSIS_WEIGHTS), cutoff_half_width=CUTOFF_HALF_WIDTH, max_swaps=MAX_SWAPS,
        label_inputs=[], clip_sha256=baseline.config['clip_sha256'], index_base=0,
        baseline_config_sha256=file_sha256(baseline_dir / 'config.json'),
        koniq_features_sha256=file_sha256(koniq_file), script_sha256=file_sha256(__file__),
        parent_script_sha256=file_sha256(Path(__file__).with_name('locally_supported_logit_residual.py')),
        objective='Mean squared joint lower- and upper-orthant CDF errors at all image distortion percentiles',
        swap_count=len(audit['swap_rows']), swap_rows=audit['swap_rows'].tolist(),
        zero_based_parent_ranks=audit['zero_based_parent_ranks'].tolist(), objective_trace=trace.tolist(),
        objective_reduction=float(trace[0] - trace[-1]),
    )
    write_selection(out, train, test, koniq_train, koniq_test, arrays, metadata)
    print(json.dumps(metadata, indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            'The script computes the alpha=0.75 local-residual starting split internally. '
            'Prepare the LIVE-Wild cache with "Sample Chosen/livew_NewScene_sample_chosen.py" '
            'and the KonIQ image_features_fp32.npy file with data_preprocess.py.'
        ),
    )
    parser.add_argument('--baseline', type=Path, required=True, help='Original LIVE-Wild selection directory')
    parser.add_argument('--koniq-features', type=Path, required=True, help='Frozen KonIQ image features in dataset order')
    parser.add_argument('--out', type=Path, required=True, help='Fresh output directory')
    args = parser.parse_args()
    run(args.baseline, args.koniq_features, args.out)


if __name__ == '__main__':
    main()
