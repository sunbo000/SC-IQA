"""Distortion profiles and unlabeled pool coverage for LIVE-Wild selection."""

import numpy as np
from scipy.linalg import solve_triangular
from scipy.spatial.distance import cdist
from scipy.stats import rankdata


def centered_cosine(image, text):
    """Score each image against the normalized prompts, then center its scores."""
    cosine = image.astype(np.float64) @ text.astype(np.float64).T
    return cosine - cosine.mean(axis=1, keepdims=True)


def unit_block(values, *, standardize=False):
    """Center a feature block and set its mean squared row norm to one."""
    centered = values.astype(np.float64) - values.mean(axis=0, dtype=np.float64)
    if standardize:
        scale = centered.std(axis=0)
        centered /= np.where(scale > 0, scale, 1)
    energy = np.mean(np.sum(centered**2, axis=1))
    if energy <= 0:
        raise ValueError('The pool must contain a nonconstant distortion profile')
    return centered / np.sqrt(energy)


def native_statistics_profile(raw, whitening=0.):
    """Winsorize and standardize native artifact measurements over the unlabeled pool."""
    low, high = np.quantile(raw, [.01, .99], axis=0)
    values = np.clip(raw, low, high)
    values = values - values.mean(axis=0)
    scale = values.std(axis=0)
    values /= np.where(scale > 0, scale, 1.)
    if whitening:
        from sklearn.decomposition import PCA

        pca = PCA(svd_solver='full')
        components = pca.fit_transform(values)
        values = components / np.maximum(pca.explained_variance_, .25) ** whitening
    return values


def local_artifact_profile(raw):
    """Standardize the four artifact measurements over the current unlabeled pool."""
    scale = raw.std(axis=0)
    return (raw - raw.mean(axis=0)) / np.where(scale > 0, scale, 1.)


def hybrid_features(paper, extra, share):
    """Fuse two feature blocks with a specified share of squared distances."""
    return np.column_stack((np.sqrt(1 - share) * unit_block(paper),
                            np.sqrt(share) * unit_block(extra, standardize=True)))


def response_severity(responses):
    """Positive departures from typical quality response to controlled distortions."""
    median = np.median(responses, axis=0)
    deviation = np.median(np.abs(responses - median), axis=0)
    standardized = (responses - median) / np.where(deviation > 0, deviation, 1)
    severity = np.sqrt(np.mean(np.maximum(0, standardized)**2, axis=1, keepdims=True))
    return np.minimum(severity, np.quantile(severity, .975))


def percentile_profiles(profiles):
    return (rankdata(profiles, axis=0) - 1) / (len(profiles) - 1)


def distortion_kernel(ranks):
    """Use pooled percentile profiles and a median-bandwidth Gaussian kernel."""
    distance = cdist(ranks, ranks, 'sqeuclidean')
    positive = distance[distance > 0]
    if not len(positive):
        raise ValueError('Cannot calculate a bandwidth for constant profiles')
    return np.exp(-distance / np.median(positive))


def kernel_discrepancy(kernel, selected):
    pool_mean = kernel.mean(axis=1)
    witness = kernel[:, selected].mean(axis=1) - pool_mean
    return float(witness[selected].mean() - witness.mean()), witness


def information_state(profiles, selected):
    # Ridge scales to one selected image per profile dimension. It retains a
    # positive determinant when empirical feature directions are collinear.
    sample = profiles[selected]
    ridge = np.mean(np.square(profiles).sum(axis=1))
    chol = np.linalg.cholesky(sample.T @ sample + ridge * np.eye(sample.shape[1]))
    whitened = solve_triangular(chol, profiles.T, lower=True).T
    leverage = np.square(whitened).sum(axis=1)
    return float(-2 * np.log(chol.diagonal()).sum()), whitened, leverage


def balance_distortions(order, train_count, transfer, profiles, *, band, max_swaps, criterion='mmd',
                        support_cost=None):
    """Swap near the cutoff to improve distortion coverage without changing KonIQ.

    ``transfer`` holds the three distinct KonIQ neighbours of each LIVEW image.
    Keeping their union fixed isolates the change to the second-stage training set.
    """
    start = order[:train_count]
    selected = np.zeros(len(order), dtype=bool)
    selected[start] = True
    swaps = []

    outgoing = order[max(0, train_count - band):train_count]
    incoming = order[train_count:train_count + band]
    counts = np.bincount(transfer[start].ravel(), minlength=int(transfer.max()) + 1)
    source = counts > 0
    incoming = incoming[source[transfer[incoming]].all(axis=1)]
    remove_source = transfer[outgoing]
    add_source = transfer[incoming]
    covers = (remove_source[None, :, :, None] == add_source[:, None, None, :]).any(axis=3)
    ranks = percentile_profiles(profiles)
    if criterion == 'mmd':
        kernel = distortion_kernel(ranks)
        move_norm = (2 - 2 * kernel[np.ix_(incoming, outgoing)]) / train_count**2
        objective, witness = kernel_discrepancy(kernel, selected)
    else:
        standardized = unit_block(ranks, standardize=True)
        objective, whitened, leverage = information_state(standardized, selected)
    if support_cost is None:
        support_cost = np.zeros(len(order))
    penalty_delta = (support_cost[incoming, None] - support_cost[outgoing][None, :]) / train_count
    trace = [objective + support_cost[selected].mean()]

    for _ in range(max_swaps):
        can_remove = ((counts[remove_source] > 1)[None, :, :] | covers).all(axis=2)
        allowed = can_remove & selected[outgoing][None, :] & ~selected[incoming][:, None]
        if not allowed.any():
            break
        if criterion == 'mmd':
            change = 2 * (witness[incoming, None] - witness[outgoing][None, :]) / train_count
            change += move_norm
        else:
            # Matrix determinant lemma for removing and adding one outer product.
            cross = whitened[incoming] @ whitened[outgoing].T
            ratio = (1 + leverage[incoming, None]) * (1 - leverage[outgoing][None, :]) + cross**2
            change = -np.log(np.maximum(ratio, np.finfo(np.float64).tiny))
        change = np.where(allowed, change + penalty_delta, np.inf)
        add_index, remove_index = np.unravel_index(change.argmin(), change.shape)
        delta = change[add_index, remove_index]
        if delta >= -1e-14:
            break
        add, remove = incoming[add_index], outgoing[remove_index]
        selected[[remove, add]] = [False, True]
        counts[transfer[remove]] -= 1
        counts[transfer[add]] += 1
        if criterion == 'mmd':
            witness += (kernel[:, add] - kernel[:, remove]) / train_count
            objective = float(witness[selected].mean() - witness.mean())
        else:
            objective, whitened, leverage = information_state(standardized, selected)
        trace.append(objective + support_cost[selected].mean())
        swaps.append([int(remove), int(add)])

    train, test = order[selected[order]], order[~selected[order]]
    np.testing.assert_array_equal(np.unique(transfer[train]), np.flatnonzero(source))
    if not np.all(np.diff(trace) < 0) or len(train) != train_count:
        raise RuntimeError('Distortion balancing produced an invalid partition or objective trace')
    return train, test, swaps, trace
