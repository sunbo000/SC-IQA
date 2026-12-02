"""Native pixel measurements for a learned distortion profile."""

from concurrent.futures import ThreadPoolExecutor
import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


EPSILON = 1e-6
FAMILIES = (
    ('blur_or_denoising', (1, 2, 3, 15)),
    ('colour', (4, 5, 7, 8)),
    ('coding_or_resampling', (6, 9, 10, 21, 22)),
    ('noise', (11, 12, 13, 14)),
    ('tone', (16, 17, 18, 25)),
    ('geometry_or_local_damage', (19, 20, 23)),
    ('oversharpening', (24,)),
)
FAMILY_MAP = np.zeros((25, 7))
for family_index, (_, members) in enumerate(FAMILIES):
    FAMILY_MAP[np.asarray(members) - 1, family_index] = 1
PROFILES = ('families', 'types', 'root_types', 'combined')


def profile(probability, geometry):
    """Represent an image by its existing class and artifact-family scores."""
    families = probability @ FAMILY_MAP
    if geometry == 'families':
        return families
    if geometry == 'types':
        return probability
    if geometry == 'root_types':
        return np.sqrt(probability)
    if geometry == 'combined':
        return np.hstack((families, .5 * probability))
    raise ValueError(f'Unknown distortion profile {geometry!r}')


def _quantiles(values, levels=(.10, .50, .90, .99)):
    return np.quantile(values, levels)


def _log_stats(values, levels=(.10, .50, .90, .99)):
    return np.log(_quantiles(np.abs(values), levels) + EPSILON)


def _grid_statistics(diff):
    signals = (np.abs(diff).mean(0), np.abs(diff).mean(1))
    output = []
    for period in (2, 3, 4, 5, 8, 12, 16):
        for axis in signals:
            phases = np.array([axis[i::period].mean() for i in range(period)])
            output.append(np.log((phases.max() + EPSILON) / (np.median(phases) + EPSILON)))
    return output


def _channel_statistics(channel):
    hist = np.bincount(channel[::2, ::2].ravel(), minlength=256)
    count = hist.sum()
    p = hist[hist > 0] / count
    return (-(p * np.log(p)).sum(), np.count_nonzero(hist),
            np.sort(p)[-4:].sum(), np.count_nonzero(hist > .001 * count),
            (hist[0] + hist[-1]) / count, hist[0] / count)


def _noise_statistics(luma, ch1, ch2):
    y = luma.astype(np.float32) / 255
    smooth = cv2.GaussianBlur(y, (0, 0), 1.)
    local_variance = cv2.GaussianBlur(smooth * smooth, (0, 0), 2.)
    local_variance -= cv2.GaussianBlur(smooth, (0, 0), 2.)**2
    sigma = np.sqrt(np.maximum(local_variance, 0))
    local_variance = sigma[::2, ::2]
    flat = local_variance <= np.quantile(local_variance, .25)
    subresidual = (y - smooth)[::2, ::2]
    med = cv2.medianBlur(luma, 3).astype(np.float32) / 255
    gx, gy = cv2.Sobel(smooth, -1, 1, 0), cv2.Sobel(smooth, -1, 0, 1)
    magnitude = np.hypot(gx, gy)[::2, ::2]
    edges = magnitude >= np.quantile(magnitude, .90)
    out = [*_log_stats(subresidual), *_log_stats(subresidual / (sigma[::2, ::2] + .010)),
           *_log_stats(subresidual[flat]), *_log_stats(subresidual[edges]),
           *_log_stats((y-med)[::2, ::2][flat]), *_log_stats(magnitude)]
    for chroma in (ch1, ch2):
        cs = cv2.GaussianBlur(chroma, (0, 0), 1.)
        out.extend(_log_stats((chroma-cs)[::2, ::2][flat], (.5, .9, .99)))
        out.append(float(np.mean(((chroma-cs)[::2, ::2][flat])**2)))
    for stage in (y, smooth, cv2.GaussianBlur(y, (0, 0), 2.)):
        diffs = (np.diff(stage, axis=0), np.diff(stage, axis=1),
                 stage[1:, 1:] - stage[:-1, :-1], stage[1:, :-1] - stage[:-1, 1:])
        out.extend(np.log(np.abs(diff).mean() + EPSILON) for diff in diffs)
    return out


def statistics_from_bgr(bgr):
    if bgr.ndim != 3 or bgr.shape[2] != 3 or bgr.dtype != np.uint8 or min(bgr.shape[:2]) < 40:
        raise ValueError('Expected a uint8 BGR image of at least 40 pixels per side')
    luma, u, v = cv2.split(cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb))
    cf = bgr.astype(np.float32) / 255
    chroma = cf.max(axis=2) - cf.min(axis=2)
    channels = (luma, u, v, *cv2.split(bgr))
    out = [*_quantiles(luma[::2, ::2], (.01,.1,.25,.5,.75,.9,.99)),
           *_quantiles(chroma[::2, ::2], (.01,.1,.25,.5,.75,.9,.99))]
    for channel in channels:
        out.extend(_channel_statistics(channel))
    y = luma.astype(np.float32) / 255
    for axis in (0, 1):
        diff = np.diff(y, axis=axis)
        diff = diff.T if axis == 0 else diff
        out.extend(_grid_statistics(diff))
        out.extend(float((np.abs(diff) < threshold).mean()) for threshold in (.5/255, 1.5/255, 2.5/255))
    out.extend(_noise_statistics(luma, u.astype(np.float32)/255, v.astype(np.float32)/255))
    return np.asarray(out, dtype=np.float32)


def load_statistics(path):
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f'Cannot decode {path}')
    return statistics_from_bgr(bgr)


def file_statistics(paths, jobs=12):
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        return np.stack(list(pool.map(load_statistics, paths)))


def _read_image(path):
    contents = path.read_bytes()
    bgr = cv2.imdecode(np.frombuffer(contents, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f'Cannot decode {path}')
    return statistics_from_bgr(bgr), hashlib.sha256(contents).hexdigest()


def _sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def infer(dataset, manifest, model_path, output, geometry, jobs):
    """Extract native features in explicit CSV row order and score a trusted local model."""
    import joblib

    with manifest.open(newline='', encoding='utf-8') as handle:
        names = np.asarray([row['image_path'] for row in csv.DictReader(handle)])
    if names.size < 1 or len(np.unique(names)) != names.size or any(Path(name).is_absolute() for name in names):
        raise ValueError('Expected distinct, dataset-relative image_path rows in the CSV manifest')
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        measured = list(pool.map(_read_image, (dataset / name for name in names)))
    desc, hashes = zip(*measured)
    model = joblib.load(model_path)
    if model.n_features_in_ != len(desc[0]) or not np.array_equal(model.classes_, np.arange(25)):
        raise ValueError('Expected a 128-input learner with all 25 distortion classes in order')
    model.n_jobs = 1
    probability = model.predict_proba(np.stack(desc))
    features = profile(probability, geometry)
    if not np.isfinite(features).all():
        raise ValueError('Distortion profiles contain nonfinite values')
    np.savez_compressed(output, names=names, features=features, source_file_sha256=hashes)
    record = dict(geometry=geometry, sample_count=len(names), dimensions=features.shape[1],
                  model_sha256=_sha256(model_path), manifest_sha256=_sha256(manifest),
                  source_code_sha256=_sha256(Path(__file__)), output_sha256=_sha256(output))
    output.with_suffix('.json').write_text(json.dumps(record, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True, help='CSV with ordered image_path rows')
    parser.add_argument('--model', type=Path, required=True, help='Trusted local joblib classifier')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--geometry', choices=PROFILES, default='families')
    parser.add_argument('--jobs', type=int, default=8)
    args = parser.parse_args()
    if args.out.suffix != '.npz' or args.jobs < 1:
        parser.error('Use an .npz output path and a positive number of workers')
    infer(args.dataset, args.manifest, args.model, args.out, args.geometry, args.jobs)
