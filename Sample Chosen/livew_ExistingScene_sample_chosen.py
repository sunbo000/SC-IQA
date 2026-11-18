"""Select existing-scene images independently of optional label alignment."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import scipy.io as sio
import numpy as np
import torch
import torch.nn as nn
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from clip import clip


# ================= Model =================
class MyModel(nn.Module):
    def __init__(self, model1, head):
        super().__init__()
        self.model = model1
        self.head = head

    def forward(self, X, classname):
        text = torch.cat([clip.tokenize(f"{a} quality photo") for a in classname]).to(X.device)

        image_features = self.model.encode_image(X)
        text_features = self.model.encode_text(text)

        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        probs = (100.0 * image_features @ text_features.T).softmax(dim=-1)
        probs = probs[:, 0:1]

        op1 = (4 / (torch.exp((self.head[0, 0] - probs) / torch.abs(self.head[0, 1])) + 1)) + 1
        op2 = (4 / (torch.exp((self.head[1, 0] - probs) / torch.abs(self.head[1, 1])) + 1)) + 1
        return op1, op2


# ================= Sample Selection =================
def select_existing_scene_samples(livew_imgfeature=None, ind_train=None,
                                  koniq10k_imgfeature=None):
    """Keep the released dot-product/top-three/unique selection algorithm.

    With no arguments, read the original MAT inputs from the working directory
    for legacy callers. The CLI below requires a fresh raw-image selector output
    and never accepts the repository's author MAT as its target input.
    Returned source indices always refer to the supplied feature row order.
    """
    if livew_imgfeature is None:
        livew_imgfeature = sio.loadmat('livew_imgfeature_224.mat')['img_feature']
    if ind_train is None:
        ind_train = sio.loadmat('livew_NewScene_sample_chosen_result.mat')['train_ind'].ravel()
    if koniq10k_imgfeature is None:
        koniq10k_imgfeature = sio.loadmat('koniq_imgfeature_224.mat')['img_feature']
    ind_train = np.asarray(ind_train).ravel()
    if (ind_train.dtype.kind not in 'iu' or len(np.unique(ind_train)) != len(ind_train)
            or np.any(ind_train < 0) or np.any(ind_train >= len(livew_imgfeature))):
        raise ValueError('Invalid LIVEW training indices')
    livew_imgfeature = livew_imgfeature[ind_train]
    livew_imgfeature = livew_imgfeature.reshape(livew_imgfeature.shape[0], -1)
    koniq10k_imgfeature = koniq10k_imgfeature.reshape(koniq10k_imgfeature.shape[0], -1)
    if (livew_imgfeature.shape[1] != koniq10k_imgfeature.shape[1]
            or len(koniq10k_imgfeature) < 3
            or not np.all(np.isfinite(livew_imgfeature))
            or not np.all(np.isfinite(koniq10k_imgfeature))):
        raise ValueError('Invalid image feature arrays')

    sim = livew_imgfeature @ koniq10k_imgfeature.T

    top = np.argsort(-sim, axis=1)[:, :3] #depends on the dataset
    train_ind = np.unique(top.reshape(-1), axis=0)

    all_idx = np.arange(len(koniq10k_imgfeature))
    test_ind = np.setdiff1d(all_idx, train_ind)

    return sim, train_ind.reshape(-1, 1), test_ind.reshape(-1, 1)


# ================= Label Alignment =================
def align_koniq_labels(device, checkpoint='livew_koniq10k_align_model_weight.pth',
                       koniq_data='koniq10k_data_244.mat'):
    model1, _ = clip.load("ViT-B/32", device=device)
    model = MyModel(model1, head=nn.Parameter(torch.randn((2, 2))))

    model.load_state_dict(torch.load(
        checkpoint,
        map_location=device
    ))

    prs = model.head.data.cpu().numpy()

    Y = sio.loadmat(str(koniq_data))['Y'].T

    Yr = prs[1, 0] - abs(prs[1, 1]) * np.log((5 - Y) / (Y - 1))
    Yalign = (4 / (np.exp((prs[0, 0] - Yr) / np.abs(prs[0, 1])) + 1)) + 1

    return Yalign


def digest_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def validate_feature_config(feature_file, config_file, kind):
    """Require the metadata emitted by the raw-image FP32 generators."""
    if not config_file.is_file():
        raise ValueError('{} requires sibling config.json'.format(kind))
    with config_file.open(encoding='utf-8') as stream:
        config = json.load(stream)
    output_hashes = config.get('output_sha256', config.get('outputs', {}))
    expected = output_hashes.get(feature_file.name)
    if expected is None or expected != digest_file(feature_file):
        raise ValueError('{} does not match its config.json output hash'.format(feature_file))
    precision = config.get('precision', config.get('image_feature_precision', ''))
    precision = str(precision).lower()
    if 'fp32' not in precision and 'model.float' not in precision:
        raise ValueError('{} is not marked as a raw-image FP32 feature output'.format(feature_file))
    return config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--livew-dir', type=Path, default=Path.cwd())
    parser.add_argument('--koniq-features', type=Path, required=True,
                        help='Fresh FP32 NPY or MAT img_feature from data_preprocess.py')
    parser.add_argument('--source-manifest', type=Path,
                        help='Defaults to source_manifest.csv next to KonIQ features')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--align-labels', action='store_true',
                        help='Also run label alignment; requires its original checkpoint')
    parser.add_argument('--alignment-checkpoint', type=Path,
                        default=Path('livew_koniq10k_align_model_weight.pth'))
    parser.add_argument('--koniq-data', type=Path, default=Path('koniq10k_data_244.mat'))
    args = parser.parse_args(argv)
    livew_dir, source_file, out = (p.resolve() for p in
                                  (args.livew_dir, args.koniq_features, args.out))
    if out.exists() or args.out.is_symlink():
        parser.error('--out must be a fresh directory')
    if args.align_labels and not args.alignment_checkpoint.is_file():
        parser.error('--align-labels requires the original alignment checkpoint')
    target_file = livew_dir / 'livew_imgfeature_224.mat'
    split_file = livew_dir / 'livew_NewScene_sample_chosen_result.mat'
    target_config = validate_feature_config(
        target_file, livew_dir / 'config.json', 'LIVEW target features')
    if not target_config.get('does_not_read_author_selection', False):
        parser.error('LIVEW target must be a fresh raw-image selection output, not author MAT files')
    if target_config.get('outputs', {}).get(split_file.name) != digest_file(split_file):
        parser.error('LIVEW selection does not match its raw-image generation config')
    source_config = validate_feature_config(
        source_file, source_file.parent / 'config.json', 'KonIQ source features')
    target = sio.loadmat(str(target_file))['img_feature']
    queries = sio.loadmat(str(split_file))['train_ind'].ravel()
    source = (np.load(str(source_file), allow_pickle=False)
              if source_file.suffix == '.npy'
              else sio.loadmat(str(source_file))['img_feature'])
    if target.shape != (1169, 512) or source.shape != (10073, 512) or len(queries) != 292:
        parser.error('Expected complete LIVEW 1169/292 and KonIQ 10073 by 512 feature arrays')
    if target.dtype != np.float32 or source.dtype != np.float32:
        parser.error('Expected float32 arrays; regenerate pixels with the FP32 encoder, not a cast of old caches')
    manifest_file = (args.source_manifest or source_file.parent / 'source_manifest.csv').resolve()
    if source_config.get('output_sha256', {}).get('source_manifest.csv') != digest_file(manifest_file):
        parser.error('Source manifest does not match its raw-image generation config')
    with manifest_file.open(newline='', encoding='utf-8-sig') as stream:
        manifest = list(csv.DictReader(stream))
    if (len(manifest) != len(source)
            or any(int(r['row_index']) != i for i, r in enumerate(manifest))
            or len({r['image_name'] for r in manifest}) != len(source)):
        parser.error('Source manifest must identify every feature row once, in order')
    sim, train_ind, test_ind = select_existing_scene_samples(target, queries, source)
    out.mkdir(parents=True, exist_ok=False)
    result = out / 'livew_ExistingScene_sample_chosen.mat'
    sio.savemat(str(result), {
        'sim': sim,
        'train_ind': train_ind,
        'test_ind': test_ind
    })
    selected = set(train_ind.ravel().tolist())
    selection_csv = out / 'source_selection.csv'
    with selection_csv.open('x', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['row_index', 'image_name', 'selected'])
        writer.writerows((i, r['image_name'], int(i in selected))
                         for i, r in enumerate(manifest))
    metadata = {
        'scope': 'Existing-scene selection only; no author split or similarities used as inputs',
        'algorithm': 'Released np.argsort(-target @ source.T) row top3, then np.unique',
        'source_order': 'Input feature manifest; official KonIQ CSV in data_preprocess.py output',
        'index_semantics': 'Zero-based row index in the supplied source_manifest.csv',
        'target_feature_config_sha256': digest_file(livew_dir / 'config.json'),
        'source_feature_config_sha256': digest_file(source_file.parent / 'config.json'),
        'target_query_indices': queries.tolist(), 'top_k': 3,
        'source_count': len(source), 'selected_count': len(train_ind),
        'complement_count': len(test_ind), 'similarity_dtype': str(sim.dtype),
        'input_sha256': {str(p): digest_file(p) for p in
                         (target_file, split_file, source_file, manifest_file)},
        'script_sha256': digest_file(Path(__file__)),
        'label_alignment_requested': args.align_labels,
        'output_sha256': {p.name: digest_file(p) for p in (result, selection_csv)},
    }
    if args.align_labels:
        aligned = align_koniq_labels(torch.device('cuda'), args.alignment_checkpoint,
                                    args.koniq_data)
        alignment_file = out / 'livew_ExistingScene_alignment.mat'
        sio.savemat(str(alignment_file), {'koniq_Yalign': aligned})
        metadata['output_sha256'][alignment_file.name] = digest_file(alignment_file)
    (out / 'config.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print('Selected {} / {} KonIQ images; complement {}. Outputs: {}'.format(
        len(train_ind), len(source), len(test_ind), out), flush=True)
    return sim, train_ind, test_ind


if __name__ == '__main__':
    main()

