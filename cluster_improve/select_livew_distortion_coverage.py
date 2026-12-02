"""Use one distortion embedding for both LIVEW clustering and cutoff coverage."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
from scipy.io import loadmat, savemat
from scipy.spatial.distance import cdist
from scipy.stats import rankdata
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

if __package__:
    from .distortion_distribution import kernel_discrepancy
else:
    from distortion_distribution import kernel_discrepancy

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / 'results/livew_distortion_improve/hybrid_statistics20/w005_w095'
SOURCE = Path('/tmp/sc-iqa-fullres-srcc/source/image_features_fp32.npy')
LIVEW_MAT = 'livew_NewScene_sample_chosen_result.mat'
KONIQ_MAT = 'livew_ExistingScene_sample_chosen.mat'


def digest(path):
    sha = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            sha.update(chunk)
    return sha.hexdigest()


def read_profile(path, key, expected_paths):
    with np.load(path, allow_pickle=False) as archive:
        if key not in archive:
            raise ValueError(f'Distortion profile does not contain array {key!r}')
        features = archive[key]
        name_key = next((name for name in ('image_paths', 'names') if name in archive), None)
        if name_key:
            names = archive[name_key].astype(str)
            basenames = np.array([Path(path).name for path in expected_paths])
            matches_paths = np.array_equal(names, expected_paths)
            matches_basenames = len(np.unique(basenames)) == len(basenames) and np.array_equal(names, basenames)
            if not (matches_paths or matches_basenames):
                raise ValueError('Distortion profile filenames differ from the LIVEW row order')
        else:
            if 'row_index' not in archive or not np.array_equal(archive['row_index'], np.arange(len(expected_paths))):
                raise ValueError('Distortion profile must identify the LIVEW rows in order')
    if (features.ndim != 2 or features.shape[0] != len(expected_paths) or features.shape[1] == 0
            or features.dtype.kind not in 'iuf' or not np.isfinite(features).all()):
        raise ValueError('Distortion profile must contain one finite feature row per LIVEW image')
    return features


def is_index_order(values, expected):
    return (values.ndim == 1 and values.dtype.kind in 'iu' and
            np.array_equal(np.sort(values), np.arange(expected)))


def verify_anchor(base, parent_k, images, source_count):
    train, test, order = (base[name] for name in ('train_ind', 'test_ind', 'original_order'))
    if not is_index_order(np.r_[train, test], images) or len(train) != images // 4:
        raise ValueError('Anchor LIVEW train and test indices must partition the original image pool 25/75')
    if not is_index_order(order, images) or not np.array_equal(order, np.r_[train, test]):
        raise ValueError('Anchor LIVEW ranking must contain the saved selection and complement in rank order')
    source_train, source_test = (parent_k[k].ravel() for k in ('train_ind', 'test_ind'))
    if (not is_index_order(np.r_[source_train, source_test], source_count)
            or not np.array_equal(source_train, np.sort(source_train))
            or not np.array_equal(source_test, np.sort(source_test))):
        raise ValueError('Anchor KonIQ train and test indices must be sorted partitions of the source pool')


def topsis(distances, difficulty):
    values = np.column_stack((distances.max() - distances, difficulty))
    norm = np.linalg.norm(values, axis=0)
    values /= np.where(norm > 0, norm, 1.)
    weights = np.array([.05, .95])
    positive = np.sqrt(np.sum((values - values.max(0))**2 * weights, axis=1))
    negative = np.sqrt(np.sum((values - values.min(0))**2 * weights, axis=1))
    return negative / (positive + negative)


def coverage_kernel(features, labels):
    distance = cdist(features, features, 'sqeuclidean')
    positive = distance[distance > 0]
    if not len(positive):
        raise ValueError('Constant distortion features cannot define a coverage kernel')
    return .5 * np.exp(-distance / np.median(positive)) + .5 * (labels[:, None] == labels[None, :])


def possible_swaps(selected, anchors, source_before, transfer, kernel, whole, band, source_limit):
    count = selected.sum()
    outgoing = anchors[max(0, count - band):count]
    incoming = anchors[count:count + band]
    outgoing = outgoing[selected[outgoing]]
    incoming = incoming[~selected[incoming]]
    transfer_counts = np.bincount(transfer[selected].ravel(), minlength=len(source_before))
    current = transfer_counts > 0
    existing_modifications = int(np.count_nonzero(current != source_before))
    _, witness = kernel_discrepancy(kernel, selected)
    dist_change = 2 * (witness[incoming, None] - witness[outgoing]) / count
    dist_change += (2 - 2 * kernel[np.ix_(incoming, outgoing)]) / count**2
    cosine = whole[incoming] @ whole[outgoing].T
    move = np.argwhere(dist_change < -1e-14)
    fixed, changed = [], []
    for i, j in move:
        take, drop = incoming[i], outgoing[j]
        affected = np.union1d(transfer[take], transfer[drop])
        counts = transfer_counts[affected] + np.isin(affected, transfer[take]) - np.isin(affected, transfer[drop])
        modifications = existing_modifications
        modifications += int(np.count_nonzero((counts > 0) != source_before[affected]))
        modifications -= int(np.count_nonzero(current[affected] != source_before[affected]))
        if modifications > source_limit:
            continue
        record = dict(take=int(take), drop=int(drop), gain=float(-dist_change[i, j]),
                      cosine=float(cosine[i, j]), changed_koniq_rows=modifications)
        (fixed if modifications == 0 else changed).append(record)
    return fixed, changed


def shortlist(records, count):
    if not records:
        return []
    # Size-free MMD improvement and whole-image cosine are both in [0, 1].
    gain_scale = max(item['gain'] for item in records)
    return sorted(records, key=lambda item: (-item['gain'] / gain_scale - .25 * item['cosine'],
                                             item['changed_koniq_rows'], item['drop'], item['take']))[:count]


def select_orders(base, full, transfer, kernel, whole, args):
    anchor = base['original_order']
    n = len(base['train_ind'])
    start = np.isin(np.arange(len(anchor)), base['train_ind'])
    source = np.zeros(10073, dtype=bool)
    source[np.unique(transfer[start])] = True
    if args.mode in ('full', 'sweep'):
        yield 'full', full, []
    if args.mode == 'full':
        return
    fixed, changed = possible_swaps(start, anchor, source, transfer, kernel, whole, args.band, args.source_change_limit)
    if args.mode == 'coverage':
        moves = shortlist(fixed, 1)
        if moves:
            move = moves[0]
            start[[move['take'], move['drop']]] = [True, False]
        yield 'coverage', np.r_[anchor[start[anchor]], anchor[~start[anchor]]], moves
        return
    for name, records, count in [('parent_source', fixed, args.fixed), ('changed_source', changed, args.changed)]:
        for i, move in enumerate(shortlist(records, count), 1):
            kept = start.copy()
            kept[[move['take'], move['drop']]] = [True, False]
            yield f'{name}_{i:02}', np.r_[anchor[kept[anchor]], anchor[~kept[anchor]]], [move]
    kept = start.copy()
    moves = []
    for _ in range(args.greedy):
        fixed, _ = possible_swaps(kept, anchor, source, transfer, kernel, whole, args.band, 0)
        best = shortlist(fixed, 1)
        if not best:
            break
        move = best[0]
        kept[[move['take'], move['drop']]] = [True, False]
        moves.append(move)
    if len(moves) > 1:
        assert kept.sum() == n
        yield 'parent_source_greedy', np.r_[anchor[kept[anchor]], anchor[~kept[anchor]]], moves


def write_split(out, order, state, meta, common, moves, *, full):
    livew = out / 'livew'
    koniq = out / 'koniq'
    livew.mkdir(parents=True)
    koniq.mkdir()
    base, parent_k, sim, transfer, rows, kernels = common
    n = len(base['train_ind'])
    train, test = order[:n], order[n:]
    selected = np.isin(np.arange(len(order)), train)
    labels = state['clusters']
    pool_props = np.bincount(labels, minlength=7) / len(labels)
    chosen_props = np.bincount(labels[train], minlength=7) / n
    train_source = np.unique(transfer[train])
    test_source = np.setdiff1d(np.arange(sim.shape[1]), train_source)
    no_source_change = np.array_equal(train_source, parent_k['train_ind'].ravel())
    if no_source_change:
        np.testing.assert_array_equal(test_source, parent_k['test_ind'].ravel())
    savemat(livew / LIVEW_MAT, dict(train_ind=train[:, None], test_ind=test[:, None]))
    savemat(koniq / KONIQ_MAT, dict(sim=sim[train], train_ind=train_source[:, None], test_ind=test_source[:, None]))
    score = state['strong_topsis_score'] if full else base['score']
    anchor_rank = np.argsort(base['original_order']) + 1
    np.savez_compressed(livew / 'intermediates.npz', **state, train_ind=train, test_ind=test,
                        original_order=order, score=score)
    ranks = np.argsort(order) + 1
    with (livew / 'image_selection.csv').open('x', newline='', encoding='utf-8') as stream:
        rank_columns = ['anchor_topsis_rank', 'strong_topsis_rank']
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]) + [x for x in rank_columns if x not in rows[0]])
        writer.writeheader()
        for i, row in enumerate(rows):
            writer.writerow(dict(row, split='train' if selected[i] else 'test', rank=ranks[i],
                                 cluster=labels[i], centroid_distance=state['distances'][i],
                                 uncertainty=base['std'].ravel()[i], topsis_score=score[i],
                                 anchor_topsis_rank=anchor_rank[i], strong_topsis_rank=state['strong_topsis_rank'][i]))
    for name in ('image_features_fp32.npy', 'livew_imgfeature_224.mat'):
        shutil.copyfile(meta['anchor_livew_path'] / name, livew / name)
    config = dict(meta, method='strong_topsis' if full else 'strong_coverage_swaps',
                  anchor_livew_path=str(meta['anchor_livew_path']), label_inputs=[], n=len(train),
                  n_source=len(train_source), source_arrays_same_as_parent=no_source_change,
                  source_symmetric_difference=int(len(np.setxor1d(train_source, parent_k['train_ind'].ravel()))),
                  livew_symmetric_difference=int(len(np.setxor1d(train, base['train_ind']))),
                  effective_swaps=len(moves),
                  coverage_kernel_mmd2=kernel_discrepancy(kernels, selected)[0],
                  cluster_proportion_squared_error=float(np.sum((pool_props - chosen_props)**2)),
                  pool_cluster_counts=np.bincount(labels, minlength=7).tolist(),
                  selection_cluster_counts=np.bincount(labels[train], minlength=7).tolist(),
                  swaps=moves,
                  outputs={p.name: digest(p) for p in livew.iterdir()})
    (livew / 'config.json').write_text(json.dumps(config, indent=2, allow_nan=False) + '\n')
    koniq_config = dict(source_features_sha256=config['source_features_sha256'],
                        livew_selection_sha256=config['outputs'][LIVEW_MAT],
                        anchor_koniq_sha256=config['anchor_koniq_sha256'],
                        identical_parent_fit_arrays=no_source_change,
                        top_k=3, label_inputs=[], train_count=len(train_source), test_count=len(test_source),
                        outputs={KONIQ_MAT: digest(koniq / KONIQ_MAT)})
    (koniq / 'config.json').write_text(json.dumps(koniq_config, indent=2, allow_nan=False) + '\n')
    return {key: config[key] for key in ('method', 'n_source', 'source_arrays_same_as_parent',
                                         'source_symmetric_difference', 'livew_symmetric_difference',
                                         'coverage_kernel_mmd2', 'cluster_proportion_squared_error',
                                         'effective_swaps', 'swaps')}


def run(args):
    parent_live = args.parent / 'livew'
    parent_koniq = args.parent / 'koniq' / KONIQ_MAT
    with (parent_live / 'image_selection.csv').open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    np.testing.assert_array_equal([int(row['row_index']) for row in rows], np.arange(len(rows)))
    features = read_profile(args.profile, args.profile_key, [row['image_path'] for row in rows])
    parent_meta = json.loads((parent_live / 'config.json').read_text())
    for name in ('intermediates.npz', 'image_features_fp32.npy', 'livew_imgfeature_224.mat', 'image_selection.csv'):
        if digest(parent_live / name) != parent_meta['outputs'][name]:
            raise ValueError(f'Anchor selection does not match its saved checksum: {name}')
    if digest(args.source) != parent_meta['source_features_sha256']:
        raise ValueError('KonIQ feature cache differs from the validated parent')
    with np.load(parent_live / 'intermediates.npz', allow_pickle=False) as archive:
        base = {name: archive[name] for name in archive.files}
    parent_k = loadmat(parent_koniq)
    whole = np.load(parent_live / 'image_features_fp32.npy', allow_pickle=False)
    source = np.load(args.source, allow_pickle=False)
    if whole.shape != (len(rows), 512) or source.shape != (10073, 512):
        raise ValueError('Expected aligned 512-dimensional LIVEW and KonIQ image-feature arrays')
    verify_anchor(base, parent_k, len(rows), len(source))
    sim = whole @ source.T
    transfer = np.argsort(-sim, axis=1)[:, :3].copy()
    if not np.array_equal(np.unique(transfer[base['train_ind']]), parent_k['train_ind'].ravel()):
        raise ValueError('The anchor KonIQ partition differs from the retrieved top-three union')
    fit = KMeans(n_clusters=7, random_state=82, n_init=10).fit(features)
    labels, centroids = fit.labels_, fit.cluster_centers_
    if len(np.unique(labels)) != 7:
        raise ValueError('The distortion profile must support seven nonempty clusters')
    distances = np.linalg.norm(features - centroids[labels], axis=1)
    score = topsis(distances, base['std'].ravel())
    full = np.argsort(rankdata(-score, method='min'))
    kernels = coverage_kernel(features, labels)
    state = dict(distortions=features, clusters=labels, centroids=centroids, distances=distances,
                 strong_topsis_score=score, strong_topsis_rank=np.argsort(full) + 1,
                 quality=base['quality'], std=base['std'])
    meta = {key: parent_meta[key] for key in ('dataset', 'count', 'clip_sha256', 'metadata_sha256',
                                             'pixel_sha256', 'image_feature_precision',
                                             'does_not_read_author_selection', 'source_features_sha256')}
    meta.update(profile_sha256=digest(args.profile), profile=str(args.profile.resolve()),
                profile_key=args.profile_key, script_sha256=digest(Path(__file__)),
                anchor_livew_path=parent_live, anchor_livew_sha256=digest(parent_live / 'intermediates.npz'),
                anchor_koniq_sha256=digest(parent_koniq), fraction=.25, topsis_weights=[.05, .95],
                n_clusters=7, n_init=10, seed=82, coverage_band=args.band,
                whole_image_cosine_weight=.25, distortion_feature_kernel_weight=.5, same_cluster_kernel_weight=.5)
    common = (base, parent_k, sim, transfer, rows, kernels)
    parent_selected = np.isin(np.arange(len(rows)), base['train_ind'])
    summary = {'anchor_mmd2': kernel_discrepancy(kernels, parent_selected)[0], 'candidates': {}}
    for name, order, moves in select_orders(base, full, transfer, kernels, whole, args):
        directory = args.out / name / args.parent.name if args.mode == 'sweep' else args.out
        summary['candidates'][name] = write_split(directory, order, state, meta, common, moves, full=name == 'full')
    (args.out / 'screening.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    print(json.dumps(summary, indent=2, allow_nan=False))


def main(*, default_mode='coverage'):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', type=Path, required=True)
    parser.add_argument('--profile-key', default='features')
    parser.add_argument('--parent', type=Path, default=PARENT)
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--mode', choices=('coverage', 'full', 'sweep'), default=default_mode)
    parser.add_argument('--band', type=int, default=64)
    parser.add_argument('--fixed', type=int, default=4)
    parser.add_argument('--changed', type=int, default=3)
    parser.add_argument('--greedy', type=int, default=3)
    parser.add_argument('--source-change-limit', type=int, default=4)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('--out must be a fresh directory')
    if min(args.fixed, args.changed, args.greedy, args.source_change_limit) < 0 or args.band < 1:
        parser.error('Counts must be nonnegative and --band must be positive')
    with threadpool_limits(limits=4):
        run(args)


if __name__ == '__main__':
    main()
