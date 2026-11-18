"""Image preparation and explicit FP32 CLIP features for sample selection."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import scipy.io as sio
import numpy as np
import cv2
import torch
from clip import clip
import torch.utils.data
from torch.utils.data import Dataset as Dataset
from torch.utils.data import DataLoader as DataLoader
import torchvision.transforms.functional as tf
from torch.cuda.amp import autocast as autocast


CLIP_SHA256 = '40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af'
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


class MyData(Dataset):
    def __init__(self, images, labels):
        self.images = torch.from_numpy(images)
        self.labels = torch.FloatTensor(labels)

    def __len__(self):
        return (self.images).shape[0]

    def __getitem__(self, index):
        return self.images[index], self.labels[index]


def process_images_and_save_mat():

    all_data = sio.loadmat('E:\Database\LIVEW\LIVEW_mos')
    names = np.array(all_data['LIVEW_name'])
    imgs_lenth = len(names)
    labels = np.array(all_data['LIVEW_mos'])[:, 0]

    img_path = 'E:\Database\LIVEW\Images'

    imgs = np.zeros((imgs_lenth, 3, 224, 224), dtype=np.uint8)
    for i in np.arange(0, imgs_lenth):
        if i < 7:
            img = cv2.cvtColor(cv2.imread(img_path + '\\' + names[i, 0][0][28:], 1), cv2.COLOR_BGR2RGB)
        else:
            img = cv2.cvtColor(cv2.imread(img_path + '\\' + names[i][0][0][13:], 1), cv2.COLOR_BGR2RGB)

        imgs[i] = cv2.resize(img, (224, 224), interpolation=cv2.INTER_CUBIC).transpose(2, 0, 1)

    sio.savemat('livew_data_224.mat', {'X': imgs, 'Y': labels})
    return imgs, labels


def extract_clip_features(model, predict_loader, device):
    """Encode RGB uint8 batches with the validated FP32 image path.

    This re-encodes pixels using FP32 model parameters. Casting a feature cache
    produced by half-precision inference to float32 is not an equivalent input.
    The returned tensor stays on ``device``, as in the original public helper.
    """
    model.float().eval()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    image_features_list = []

    with torch.no_grad(), autocast(enabled=False):
        for data, _ in predict_loader:
            data = data.to(device=device, dtype=torch.float32)
            data = tf.normalize(data / 255.0, CLIP_MEAN, CLIP_STD)
            image_features = model.encode_image(data)
            image_features /= image_features.norm(dim=-1, keepdim=True)
            image_features_list.append(image_features)

    if not image_features_list:
        raise ValueError('Cannot extract features from an empty loader.')
    return torch.cat(image_features_list, dim=0)


class ImageFileDataset(Dataset):
    """Read official CSV-ordered KonIQ images without a whole-image MAT cache."""

    def __init__(self, image_dir, names):
        self.image_dir = Path(image_dir)
        self.names = names

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        path = self.image_dir / self.names[index]
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError('Cannot decode KonIQ image: {}'.format(path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (224, 224), interpolation=cv2.INTER_CUBIC)
        return torch.from_numpy(image.transpose(2, 0, 1).copy()), 0


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='Extract FP32 CLIP features from all 10,073 official KonIQ images.')
    parser.add_argument('--koniq-dir', type=Path, required=True)
    parser.add_argument('--clip-file', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True,
                        help='New output directory; existing paths are never overwritten.')
    parser.add_argument('--batch-size', type=int, default=128)
    args = parser.parse_args(argv)
    root = args.koniq_dir.expanduser().resolve()
    weight = args.clip_file.expanduser().resolve()
    out = args.out.expanduser()
    if out.exists() or out.is_symlink():
        parser.error('--out must be a fresh directory.')
    out = out.resolve()
    if args.batch_size < 1:
        parser.error('--batch-size must be positive.')
    if not torch.cuda.is_available():
        parser.error('The validated numerical path requires a CUDA-compatible device.')
    if sha256_file(weight) != CLIP_SHA256:
        parser.error('--clip-file does not match the validated ViT-B/32 checkpoint SHA-256.')

    csv_path = root / 'koniq10k_scores_and_distributions.csv'
    with csv_path.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    names = [row['image_name'] for row in rows]
    if (len(names) != 10073 or len(set(names)) != 10073
            or any(not name or Path(name).name != name for name in names)):
        parser.error('Expected 10,073 distinct image filenames in the official CSV.')
    image_dir = root / '512x384'
    missing = [name for name in names if not (image_dir / name).is_file()]
    if missing:
        parser.error('Missing {} official images; first: {}'.format(len(missing), missing[0]))

    device = torch.device('cuda:0')
    torch.manual_seed(82)
    torch.cuda.manual_seed_all(82)
    np.random.seed(82)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    out.mkdir(parents=True, exist_ok=False)
    print('Encoding 10,073 raw KonIQ images in official CSV order with FP32 CLIP', flush=True)
    model, _ = clip.load(str(weight), device=device)
    loader = DataLoader(ImageFileDataset(image_dir, names), batch_size=args.batch_size,
                        shuffle=False, num_workers=0, pin_memory=True)
    features = extract_clip_features(model, loader, device).cpu().numpy()
    if features.shape != (10073, 512) or features.dtype != np.float32 or not np.isfinite(features).all():
        raise ValueError('Invalid FP32 feature output shape, dtype or values.')
    np.save(str(out / 'image_features_fp32.npy'), features, allow_pickle=False)
    sio.savemat(str(out / 'koniq_imgfeature_224.mat'), {'img_feature': features})
    with (out / 'source_manifest.csv').open('x', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('row_index', 'image_name', 'image_path'))
        writer.writerows((i, name, str(Path('512x384') / name)) for i, name in enumerate(names))
    config = {
        'scope': 'Raw-image KonIQ feature generation; no author selection or feature cache read.',
        'source_order': 'official CSV row order',
        'source_count': len(names),
        'feature_shape': list(features.shape),
        'dtype': str(features.dtype),
        'precision': 'model.float(); autocast disabled for normalization, image encoding and L2 normalization',
        'preprocessing': 'OpenCV RGB bicubic direct 224x224; divide255; CLIP mean/std; L2 features',
        'batch_size': args.batch_size,
        'koniq_dir': str(root),
        'clip_file': str(weight),
        'torch': torch.__version__,
        'numpy': np.__version__,
        'opencv': cv2.__version__,
        'cuda': torch.version.cuda,
        'device': torch.cuda.get_device_name(0),
        'cuda_matmul_allow_tf32': False,
        'cudnn_benchmark': False,
        'input_sha256': {
            str(csv_path): sha256_file(csv_path),
            str(weight): CLIP_SHA256,
        },
        'script_sha256': sha256_file(Path(__file__)),
        'output_sha256': {name: sha256_file(out / name) for name in
                          ('image_features_fp32.npy', 'koniq_imgfeature_224.mat', 'source_manifest.csv')},
    }
    with (out / 'config.json').open('x', encoding='utf-8') as stream:
        json.dump(config, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print('Saved {} FP32 vectors: {}'.format(len(features), out), flush=True)


if __name__ == '__main__':
    main()
