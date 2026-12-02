"""Ablate the SC-IQA data-distortion-distribution module on KADID-10k.

``extract``  caches CLIP ViT-B/32 image embeddings of three views of every
             distorted KADID image (whole image resized to 224, native-resolution
             224 crops, and a distortion-suppressed "content" view) plus the text
             embeddings of every prompt used below.
``evaluate`` builds distortion features from the cache (prompt set x image view x
             content removal), clusters them exactly as SC-IQA does (K-means++,
             k=7, seed 82, n_init=10) and measures how strongly the clusters and
             nearest neighbours follow the source image versus the distortion type.

Labels (source image, distortion type, level) are parsed from KADID file names and
are used only for evaluation and for the ``oracle`` upper bound; every other
feature is computed without labels.
"""

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'Sample Chosen')]
# The evaluated v2 module is the deployed one: share its prompts, crop grid and features.
import distortion_module_v2 as dm
from distortion_module_v2 import CLIP_MEAN, CLIP_STD, MULTI_CLASS, SIZE, grid_positions

CLIP_SHA = '40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af'
NAME = re.compile(r'I(\d{2})_(\d{2})_(\d{2})\.png')
TYPE_NAMES = (
    'GBLUR', 'Lens_Blur', 'Motion_Blur', 'Color_Diffusion', 'Color_Shift', 'Color_Quantization',
    'Saturation_HSV', 'Saturation_Lab', 'JP2K', 'JPEG', 'AWGN', 'AWGN_YCbCr', 'Impulse_Noise',
    'Multiplicative_Noise', 'Denoising', 'Brighten', 'Darken', 'Mean_Shift', 'Jitter',
    'Non-eccentricity_patch', 'Pixelate', 'Quantization', 'Color_Block', 'High_Sharpen',
    'Contrast_Change')
LAYERS = (3, 6, 9)

# Antonym pairs: (positive, negative). The feature of a pair is cos(v, pos) - cos(v, neg).
PROMPT_SETS = {
    # SC-IQA paper / repository prompts.
    'paper': (
        ('the photo features a good distribution of light and shadow',
         'the photo features a poor distribution of light and shadow'),
        ('sharp photo', 'blurry photo'),
        ('the noise enhances the overall quality of this photo',
         'the noise reduces the overall quality of this photo'),
        ('colorful photo', 'dull photo'),
        ('good contrast photo', 'poor contrast photo'),
    ),
    # The five attribute antonyms of CLIP-IQA (Wang et al., AAAI 2023).
    'clipiqa': (
        ('Bright photo.', 'Dark photo.'),
        ('Sharp photo.', 'Blurry photo.'),
        ('Clean photo.', 'Noisy photo.'),
        ('Colorful photo.', 'Dull photo.'),
        ('High contrast photo.', 'Low contrast photo.'),
    ),
    # Generic IQA degradation taxonomy (blur, noise, compression, resolution,
    # exposure, contrast, colour, banding, sharpening, geometry).
    'extended': (
        ('Sharp photo.', 'Blurry photo.'),
        ('A photo taken with a steady camera.', 'A photo with motion blur.'),
        ('Clean photo.', 'Noisy photo.'),
        ('A smooth photo.', 'A grainy photo.'),
        ('A high quality uncompressed photo.', 'A heavily compressed photo with blocky artifacts.'),
        ('A high resolution photo.', 'A pixelated photo.'),
        ('Bright photo.', 'Dark photo.'),
        ('A well exposed photo.', 'An overexposed photo.'),
        ('A well exposed photo.', 'An underexposed photo.'),
        ('High contrast photo.', 'Low contrast photo.'),
        ('Colorful photo.', 'Dull photo.'),
        ('A photo with natural colors.', 'A photo with oversaturated colors.'),
        ('A photo with natural colors.', 'A photo with a color cast.'),
        ('A photo with smooth color gradients.', 'A photo with color banding.'),
        ('A natural looking photo.', 'An oversharpened photo with halos.'),
        ('A photo with clean edges.', 'A photo with jagged distorted edges.'),
    ),
}
# The 'multi' feature set is MULTI_CLASS from distortion_module_v2: cos_i - mean_j cos_j.


def content_view(rgb):
    """Distortion-suppressed view used only to find semantically similar images.

    Grayscale removes colour distortions, histogram equalisation removes global
    brightness/contrast changes, and an area downsample to 96 px averages out
    noise, compression and fine blur, while the scene layout stays recognisable.
    """
    import cv2
    gray = cv2.equalizeHist(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
    small = cv2.resize(gray, (96, round(96 * rgb.shape[0] / rgb.shape[1])), interpolation=cv2.INTER_AREA)
    view = cv2.resize(small, (SIZE, SIZE), interpolation=cv2.INTER_CUBIC)
    return np.repeat(view[..., None], 3, axis=2)


def image_views(rgb):
    """[resize224, crop_1..crop_n, content] as an (n+2, 224, 224, 3) uint8 array."""
    import cv2
    whole = cv2.resize(rgb, (SIZE, SIZE), interpolation=cv2.INTER_CUBIC)
    crops = [rgb[y:y + SIZE, x:x + SIZE]
             for y in grid_positions(rgb.shape[0]) for x in grid_positions(rgb.shape[1])]
    return np.stack([whole, *crops, content_view(rgb)])


class KadidViews:
    def __init__(self, folder, names):
        self.folder, self.names = folder, names

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        import cv2
        image = cv2.imread(str(self.folder / self.names[index]), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f'Cannot decode {self.names[index]}')
        return image_views(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).transpose(0, 3, 1, 2)


def list_images(dataset):
    folder = dataset / 'images' if (dataset / 'images').is_dir() else dataset
    names = sorted(p.name for p in folder.glob('I*_*_*.png'))
    if len(names) != 10125 or not all(NAME.fullmatch(n) for n in names):
        raise ValueError(f'Expected 10,125 KADID distorted images in {folder}, found {len(names)}')
    return folder, names


def labels_from_names(names):
    parsed = np.array([[int(g) for g in NAME.fullmatch(str(n)).groups()] for n in names])
    return parsed[:, 0], parsed[:, 1], parsed[:, 2]


def all_prompts():
    texts = [t for pairs in PROMPT_SETS.values() for pair in pairs for t in pair] + list(MULTI_CLASS)
    return list(dict.fromkeys(texts))


def load_clip(clip_file, device):
    import torch
    from clip import clip
    with open(clip_file, 'rb') as stream:
        if hashlib.sha256(stream.read()).hexdigest() != CLIP_SHA:
            raise ValueError('Expected the original OpenAI CLIP ViT-B/32 checkpoint')
    model, _ = clip.load(str(clip_file), device=device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return model.float().eval(), clip


def extract(args):
    import torch
    from torch.utils.data import DataLoader

    folder, names = list_images(args.dataset)
    model, clip = load_clip(args.clip_file, args.device)
    mean = torch.tensor(CLIP_MEAN, device=args.device).view(1, 3, 1, 1)
    std = torch.tensor(CLIP_STD, device=args.device).view(1, 3, 1, 1)
    loader = DataLoader(KadidViews(folder, names), batch_size=args.batch_size,
                        num_workers=args.workers, persistent_workers=args.workers > 0)
    # Mean patch token after vision blocks 3, 6 and 9 (low/mid-level, not text aligned).
    captured = {}
    for layer in LAYERS:
        model.visual.transformer.resblocks[layer - 1].register_forward_hook(
            lambda module, inputs, output, layer=layer: captured.__setitem__(layer, output[1:].mean(0)))
    chunks, layer_chunks, start = [], [], time.time()
    with torch.no_grad():
        for i, batch in enumerate(loader, 1):
            b, v = batch.shape[:2]
            x = (batch.to(args.device).flatten(0, 1).float() / 255. - mean) / std
            emb = torch.nn.functional.normalize(model.encode_image(x).float(), dim=-1)
            chunks.append(emb.view(b, v, -1).cpu().numpy())
            tokens = torch.stack([captured[layer].float().view(b, v, -1) for layer in LAYERS], 2)
            layer_chunks.append(torch.stack([tokens[:, 0], tokens[:, 1:-1].mean(1)], 1).half().cpu().numpy())
            if i == 1 or i % 20 == 0 or i == len(loader):
                print(f'{min(i * args.batch_size, len(names))}/{len(names)} images, '
                      f'{time.time() - start:.0f}s', flush=True)
        texts = all_prompts()
        text = model.encode_text(clip.tokenize(texts).to(args.device)).float()
        text = torch.nn.functional.normalize(text, dim=-1).cpu().numpy()
    emb = np.concatenate(chunks)
    layers = np.concatenate(layer_chunks)
    args.cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.cache, names=np.array(names), resize224=emb[:, 0], crops=emb[:, 1:-1],
             content=emb[:, -1], layers_resize224=layers[:, 0], layers_crops=layers[:, 1],
             layer_ids=np.array(LAYERS), texts=np.array(texts), text=text, clip_sha256=CLIP_SHA)
    print(f'Saved {args.cache} ({emb.shape[1] - 2} crops per image)', flush=True)


# ----------------------------------------------------------------------------- evaluation

def pair_count(keys):
    counts = np.unique(keys, return_counts=True)[1].astype(np.int64)
    return int((counts * (counts - 1) // 2).sum())


class Evaluator:
    def __init__(self, ref, typ, lev, device):
        import torch
        self.torch, self.device = torch, device
        self.ref, self.typ, self.lev = ref, typ, lev
        self.n = len(ref)
        self.same_ref = torch.as_tensor(ref, device=device)
        self.total_ref, self.total_typ = pair_count(ref), pair_count(typ)

    def neighbours(self, x, k, exclude_same_ref=False, metric='euclidean'):
        """Indices of the k nearest neighbours of every row (self always excluded)."""
        torch = self.torch
        x = torch.as_tensor(x, device=self.device, dtype=torch.float32)
        sq = (x * x).sum(1)
        out = []
        for s in range(0, self.n, 2048):
            q = x[s:s + 2048]
            if metric == 'cosine':
                d = -(q @ x.T)
            else:
                d = sq[s:s + 2048, None] + sq[None] - 2 * q @ x.T
            rows = torch.arange(s, s + len(q), device=self.device)
            d[torch.arange(len(q), device=self.device), rows] = float('inf')
            if exclude_same_ref:
                d[self.same_ref[s:s + 2048, None] == self.same_ref[None]] = float('inf')
            out.append(d.topk(k, largest=False).indices.cpu().numpy())
        return np.concatenate(out)

    def clusters(self, x, k, seed=82):
        from sklearn.cluster import KMeans
        return KMeans(n_clusters=k, random_state=seed, n_init=10, init='k-means++',
                      max_iter=300, tol=1e-4, algorithm='lloyd').fit_predict(x)

    def evaluate(self, x):
        from sklearn.metrics import adjusted_mutual_info_score as ami
        ref, typ, lev = self.ref, self.typ, self.lev
        result = {}
        labels = self.clusters(x, 7)
        total = self.n * (self.n - 1) // 2
        rand = pair_count(labels) / total
        ref_rate = pair_count(ref * 100 + labels) / self.total_ref
        typ_rate = pair_count(typ * 100 + labels) / self.total_typ
        result.update(k7_random=rand, k7_same_ref=ref_rate, k7_same_type=typ_rate,
                      k7_ref_lift=ref_rate / rand, k7_type_lift=typ_rate / rand,
                      k7_ami_ref=ami(ref, labels), k7_ami_type=ami(typ, labels))
        labels = self.clusters(x, 25)
        result.update(k25_ami_ref=ami(ref, labels), k25_ami_type=ami(typ, labels))
        nn = self.neighbours(x, 10)
        result['nn10_same_ref'] = float((ref[nn] == ref[:, None]).mean())
        nn = self.neighbours(x, 10, exclude_same_ref=True)
        votes = typ[nn]
        pred = np.array([np.bincount(v, minlength=26).argmax() for v in votes])
        result['lro_type_acc'] = float((pred == typ).mean())
        result['lro_type_acc_lv345'] = float((pred == typ)[lev >= 3].mean())
        result['lro_type_acc_by_type'] = [float((pred == typ)[typ == t].mean()) for t in range(1, 26)]
        return {k: (float(v) if not isinstance(v, list) else v) for k, v in result.items()}


def zscore(x):
    sd = x.std(0)
    sd[sd == 0] = 1
    return (x - x.mean(0)) / sd


def prompt_features(emb, text, texts, feature_set):
    index = {t: i for i, t in enumerate(texts)}
    if feature_set == 'multi':
        cos = emb @ text[[index[t] for t in MULTI_CLASS]].T
        return cos - cos.mean(1, keepdims=True)
    if feature_set == 'embedding':
        return emb.copy()
    pairs = PROMPT_SETS[feature_set]
    pos = text[[index[p] for p, _ in pairs]]
    neg = text[[index[n] for _, n in pairs]]
    return emb @ (pos - neg).T


def paper_probability(emb, text, texts):
    index = {t: i for i, t in enumerate(texts)}
    cols = []
    for p, n in PROMPT_SETS['paper']:
        logits = 100 * emb @ text[[index[p], index[n]]].T
        logits -= logits.max(1, keepdims=True)
        e = np.exp(logits)
        cols.append(e[:, 0] / e.sum(1))
    return np.column_stack(cols)


def remove_content(f, mode, ref, content_nn=None, content_pcs=None):
    if mode == 'none':
        return f
    if mode == 'oracle':
        means = np.zeros((ref.max() + 1, f.shape[1]))
        np.add.at(means, ref, f)
        return f - means[ref] / np.bincount(ref, minlength=ref.max() + 1)[ref, None]
    if mode.startswith('knn'):
        return f - f[content_nn[mode]].mean(1)
    if mode == 'ridge':
        from sklearn.linear_model import Ridge
        return f - Ridge(alpha=10.0).fit(content_pcs, f).predict(content_pcs)
    if mode == 'ridge_lro':
        # Predict each image's content-driven component from a model that never saw
        # its source image (9 folds grouped by source), as for unique-content data.
        from sklearn.linear_model import Ridge
        from sklearn.model_selection import GroupKFold
        predicted = np.empty_like(f)
        for train, test in GroupKFold(n_splits=9).split(f, groups=ref):
            predicted[test] = Ridge(alpha=10.0).fit(content_pcs[train], f[train]).predict(content_pcs[test])
        return f - predicted
    raise ValueError(mode)


def finish(f, feature_set):
    if feature_set == 'embedding' or feature_set.startswith('layer'):
        from sklearn.decomposition import PCA
        return PCA(32, random_state=0).fit_transform(f)
    return zscore(f)


def evaluate(args):
    from sklearn.decomposition import PCA

    with np.load(args.cache) as cache:
        names, texts, text = cache['names'], cache['texts'].tolist(), cache['text']
        views = {'resize224': cache['resize224'], 'crops': cache['crops'], 'content': cache['content']}
        layer_views = {view: cache[f'layers_{view}'].astype(np.float32) for view in ('resize224', 'crops')
                       if f'layers_{view}' in cache}
        layer_ids = cache['layer_ids'].tolist() if 'layer_ids' in cache else []
    views['crops'] = views['crops'].mean(1)
    views['crops'] /= np.linalg.norm(views['crops'], axis=1, keepdims=True)
    ref, typ, lev = labels_from_names(names)
    ev = Evaluator(ref, typ, lev, args.device)
    report = dict(cache=str(args.cache), n=int(len(names)), rows=[], content_view={})

    # Content-view neighbourhoods (label-free except the evaluation-only restriction
    # 'knn_other', which forbids neighbours sharing the source image to mimic
    # authentic datasets where every image has unique content).
    content = views['content']
    content_nn = {}
    for k in args.knn:
        content_nn[f'knn_any{k}'] = ev.neighbours(content, k, metric='cosine')
        content_nn[f'knn_other{k}'] = ev.neighbours(content, k, exclude_same_ref=True, metric='cosine')
    nn10 = ev.neighbours(content, 10, metric='cosine')
    report['content_view'] = dict(
        nn10_same_ref=float((ref[nn10] == ref[:, None]).mean()),
        nn10_same_type_given_same_ref=float(((typ[nn10] == typ[:, None]) & (ref[nn10] == ref[:, None])).sum()
                                            / max(1, (ref[nn10] == ref[:, None]).sum())))
    content_pcs = zscore(PCA(64, random_state=0).fit_transform(content))
    print('content view:', report['content_view'], flush=True)

    if args.reference_features and args.reference_features.exists():
        with np.load(args.reference_features) as cached:
            index = {n: i for i, n in enumerate(cached['names'].tolist())}
            reference = cached['x']
        if set(index) == set(names.tolist()):
            reference = reference[[index[n] for n in names.tolist()]]
            ours = paper_probability(views['resize224'], text, texts)
            report['baseline_max_abs_diff_vs_reference'] = float(np.abs(ours - reference).max())
            print('max |local - reference| paper probability:', report['baseline_max_abs_diff_vs_reference'])
            row = dict(name='reference/paper-prob/none', view='resize224', features='paper-prob (server)',
                       removal='none', dims=5)
            row.update(ev.evaluate(reference))
            report['rows'].append(row)
            print_row(row)

    def run(view, feature_set, removal, raw_prob=False):
        if raw_prob:
            f = paper_probability(views[view], text, texts)
            x = f if removal == 'none' else zscore(remove_content(f, removal, ref, content_nn, content_pcs))
        else:
            if feature_set.startswith('layer'):
                f = layer_views[view][:, layer_ids.index(int(feature_set[5:]))].copy()
            else:
                f = prompt_features(views[view], text, texts, feature_set)
            x = finish(remove_content(f, removal, ref, content_nn, content_pcs), feature_set)
        row = dict(name=f'{view}/{feature_set}{"-prob" if raw_prob else ""}/{removal}', view=view,
                   features=feature_set + ('-prob' if raw_prob else ''), removal=removal, dims=int(x.shape[1]))
        row.update(ev.evaluate(x))
        report['rows'].append(row)
        print_row(row)

    run('resize224', 'paper', 'none', raw_prob=True)
    removals = ['none', 'oracle', *(f'knn_any{k}' for k in args.knn), *(f'knn_other{k}' for k in args.knn),
                'ridge', 'ridge_lro']
    feature_sets = ['paper', 'clipiqa', 'extended', 'multi', 'embedding', *(f'layer{i}' for i in layer_ids)]
    for view in ('resize224', 'crops'):
        for feature_set in feature_sets:
            for removal in removals:
                run(view, feature_set, removal)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'ablation.json').write_text(json.dumps(report, indent=1) + '\n')
    print(f'Saved {args.out / "ablation.json"}')


def details(args):
    """Detailed comparison of the paper module and the proposed module."""
    with np.load(args.cache) as cache:
        names, texts, text = cache['names'], cache['texts'].tolist(), cache['text']
        resize224, content = cache['resize224'], cache['content']
        crops = cache['crops'].mean(1)
        layer3 = cache['layers_crops'][:, 0].astype(np.float32)
    crops /= np.linalg.norm(crops, axis=1, keepdims=True)
    ref, typ, lev = labels_from_names(names)
    ev = Evaluator(ref, typ, lev, args.device)
    from sklearn.metrics import adjusted_mutual_info_score as ami

    index = {t: i for i, t in enumerate(texts)}
    class_text = text[[index[t] for t in MULTI_CLASS]]
    logits = 100 * crops @ class_text.T
    logits -= logits.max(1, keepdims=True)
    softmax = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    candidates = {
        'paper (SC-IQA): resize224 + 5 pair prob': paper_probability(resize224, text, texts),
        'proposed: crops + multi-class prompts (z)': dm.distortion_features(crops, class_text),
        'variant: crops + multi-class softmax prob (z)': zscore(softmax),
        'variant: proposed + layer-3 tokens PCA16 (z)': dm.distortion_features(crops, class_text, layer3),
    }
    report = {}
    for name, x in candidates.items():
        row = ev.evaluate(x)
        labels = ev.clusters(x, 7)
        same_level_other_ref = pair_count(typ * 1000 + lev * 100 + labels) / pair_count(typ * 10 + lev)
        row['k7_same_type_same_level_other_ref'] = same_level_other_ref
        seeds = [ev.clusters(x, 7, seed) for seed in range(5)]
        row['k7_ami_type_seeds'] = [float(ami(typ, s)) for s in seeds]
        row['k7_ami_ref_seeds'] = [float(ami(ref, s)) for s in seeds]
        row['k7_ami_type_by_level'] = [float(ami(typ[lev == l], labels[lev == l])) for l in range(1, 6)]
        report[name] = row
        print(f'\n== {name}')
        for key in ('k7_same_ref', 'k7_same_type', 'k7_same_type_same_level_other_ref', 'k7_random',
                    'k7_ref_lift', 'k7_type_lift', 'k7_ami_ref', 'k7_ami_type', 'k25_ami_ref',
                    'k25_ami_type', 'nn10_same_ref', 'lro_type_acc', 'lro_type_acc_lv345'):
            print(f'  {key:<36}{row[key]:.4f}')
        print('  k7 AMI type, seeds 0-4      ', ' '.join(f'{v:.3f}' for v in row['k7_ami_type_seeds']))
        print('  k7 AMI ref,  seeds 0-4      ', ' '.join(f'{v:.3f}' for v in row['k7_ami_ref_seeds']))
        print('  k7 AMI type by level 1..5   ', ' '.join(f'{v:.3f}' for v in row['k7_ami_type_by_level']))
    base, new = (report[k]['lro_type_acc_by_type'] for k in list(candidates)[:2])
    print('\nLeave-reference-out 10-NN type accuracy by distortion (paper -> proposed):')
    for t, name in enumerate(TYPE_NAMES):
        print(f'  {t + 1:02d} {name:<24}{base[t]:6.3f} -> {new[t]:6.3f}')
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'details.json').write_text(json.dumps(report, indent=1) + '\n')


COLUMNS = ('k7_same_ref', 'k7_same_type', 'k7_ref_lift', 'k7_type_lift', 'k7_ami_ref', 'k7_ami_type',
           'k25_ami_type', 'nn10_same_ref', 'lro_type_acc', 'lro_type_acc_lv345')


def print_row(row):
    print(f"{row['name']:<42}" + ''.join(f'{row[c]:8.3f}' for c in COLUMNS), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('extract')
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--clip-file', type=Path, required=True)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--workers', type=int, default=4)
    p = sub.add_parser('evaluate')
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--reference-features', type=Path, default=ROOT / 'results/kadid_clusters/features.npz')
    p.add_argument('--knn', type=int, nargs='+', default=[30])
    p.add_argument('--device', default='cuda:0')
    p = sub.add_parser('details')
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    if args.command == 'evaluate':
        print(' '.join(f'{c:>8}' for c in ('', *COLUMNS)), flush=True)
    dict(extract=extract, evaluate=evaluate, details=details)[args.command](args)


if __name__ == '__main__':
    main()
