"""Select LIVEW new-scene samples with the recovered numerical configuration.

The published 292/877 member sets are reproduced on the validated PPU environment.
This is a numerical reconstruction, not authentication of the author's original
hardware, intermediate arrays, or complete ranking. Author selection files are
never inputs to this generator.
"""

import argparse
import csv
import gc
import hashlib
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.io import loadmat, savemat
from scipy.stats import rankdata
from sklearn.cluster import KMeans
import sklearn
import torch
from torch.cuda.amp import autocast
from torch.utils.data import DataLoader, TensorDataset
import torchvision.transforms.functional as tvf

# Use the same repository CLIP implementation for direct execution and imports.
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(REPO_ROOT))
from clip import clip
from selection_philox import cuda_mask


CLIP_SHA256 = "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
PROMPTS = [
    ["the photo features a {} distribution of light and shadow".format(v)
     for v in ("good", "poor")],
    ["{} photo".format(v) for v in ("sharp", "blurry")],
    ["the noise {} the overall quality of this photo".format(v)
     for v in ("enhances", "reduces")],
    ["{} photo".format(v) for v in ("colorful", "dull")],
    ["{} contrast photo".format(v) for v in ("good", "poor")],
    ["{} quality photo".format(v) for v in ("high", "low")],
]
OUTPUT_FILES = (
    "livew_NewScene_sample_chosen_result.mat",
    "livew_imgfeature_224.mat",
    "image_features_fp32.npy",
    "normalized_text_vectors.npz",
    "intermediates.npz",
    "image_selection.csv",
    "config.json",
)


def digest_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_livew_images(dataset):
    """Read every image in official metadata order, without using MOS or splits."""
    dataset = Path(dataset)
    names_file = dataset / "Data/AllImages_release.mat"
    names = np.atleast_1d(loadmat(str(names_file), squeeze_me=True)["AllImages_release"])
    if len(names) != 1169:
        raise ValueError("The recovered LIVEW protocol requires all 1169 images")
    images = np.empty((len(names), 3, 224, 224), dtype=np.uint8)
    paths = []
    for index, name in enumerate(names):
        path = dataset / "Images" / str(name)
        if not path.is_file():
            path = dataset / "Images/trainingImages" / str(name)
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Cannot read image: {}".format(path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        images[index] = cv2.resize(
            image, (224, 224), interpolation=cv2.INTER_CUBIC
        ).transpose(2, 0, 1)
        paths.append(str(path.relative_to(dataset)))
    return images, paths, names_file


def extract_image_features(images, clip_file, device="cuda:0"):
    """Encode uint8 NCHW images with FP32 CLIP and FP32 L2 normalization.

    Converting an old FP16 feature cache to float32 is not equivalent to running
    this function from pixels. Batch size 128 is part of the validated path.
    """
    model, _ = clip.load(str(Path(clip_file).resolve()), device=device)
    model.float().eval()
    parts = []
    loader = DataLoader(
        TensorDataset(torch.from_numpy(images)), batch_size=128, shuffle=False
    )
    with torch.no_grad(), autocast(enabled=False):
        for (batch,) in loader:
            image = tvf.normalize(batch.to(device) / 255.0, CLIP_MEAN, CLIP_STD)
            feature = model.encode_image(image)
            feature /= feature.norm(dim=-1, keepdim=True)
            parts.append(feature.cpu().numpy())
    return np.concatenate(parts).astype("float32")


def encode_text_features(model, device="cuda:0"):
    """Original mixed CLIP/AMP text encoding and in-place normalization.

    Because image vectors are cached, only text-branch masks affect predictions.
    Each masked branch starts from the original parameters. A per-tensor reset
    and the explicit 240-block CUDA Philox geometry remove device-dependent
    torch.rand launch geometry from mask generation.
    """
    tokens = [clip.tokenize(pair).to(device) for pair in PROMPTS]

    def encode(token):
        with torch.no_grad(), autocast():
            text = model.encode_text(token)
            text /= text.norm(dim=-1, keepdim=True)
        return text

    text_features = [encode(token) for token in tokens]
    parameters = {
        name: parameter for name, parameter in model.named_parameters()
        if name.startswith("transformer.resblocks.")
        and any("resblocks.{}.mlp".format(i) in name for i in range(7, 12))
    }
    originals = {name: parameter.detach().clone()
                 for name, parameter in parameters.items()}
    mask_hashes = {}
    for blocks in ((7, 8, 9), (10, 11)):
        with torch.no_grad():
            for name, parameter in parameters.items():
                parameter.copy_(originals[name])
            for name, parameter in parameters.items():
                if any("resblocks.{}.mlp".format(i) in name for i in blocks):
                    mask = cuda_mask(
                        parameter.numel(), seed=93, probability=0.5,
                        sm_count=30, max_threads_per_sm=2048,
                    )
                    mask_hashes[name] = hashlib.sha256(mask.tobytes()).hexdigest()
                    parameter.mul_(
                        torch.from_numpy(mask.copy()).to(parameter.device).view_as(parameter)
                    )
        text_features.append(encode(tokens[5]))
    return text_features, mask_hashes


def predict_probabilities(features, text_features, device="cuda:0"):
    """FP32 dot, scale afterwards, FP16 softmax input/output outside AMP."""
    values = []
    with torch.no_grad(), autocast(enabled=False):
        for text in text_features:
            parts = []
            for start in range(0, len(features), 512):
                image = torch.as_tensor(features[start:start + 512], device=device).float()
                logits = 100 * (image @ text.float().T)
                # FP16 describes the input and returned tensor, not every
                # internal accumulator used by the backend softmax kernel.
                probability = logits.half().softmax(dim=-1)[:, 0].float()
                parts.append(probability.cpu().numpy())
            values.append(np.concatenate(parts))
    return np.column_stack(values[:5]), np.column_stack(values[5:])


def min2max(values):
    return np.max(values) - values


def standard(values):
    norm = np.linalg.norm(values, axis=0)
    norm[norm == 0] = 1
    return values / norm


def topsis(values, weights):
    maximum, minimum = values.max(axis=0), values.min(axis=0)
    positive = np.sqrt(((values - maximum) ** 2 * weights).sum(axis=1))
    negative = np.sqrt(((values - minimum) ** 2 * weights).sum(axis=1))
    return negative / (positive + negative)


def run_selection(dataset, clip_file, out, require_fresh_output=True):
    """Generate a selection from raw LIVEW images and return its arrays.

    Existing author/result files are never overwritten. ``False`` permits a
    caller such as the preparation demo to share an output directory containing
    other files, but none of OUTPUT_FILES may already exist there.
    """
    dataset, clip_file, out = (Path(path).resolve() for path in (dataset, clip_file, out))
    if out == REPO_ROOT:
        raise ValueError("Use a separate output directory to preserve the author MAT files")
    if require_fresh_output and out.exists():
        raise ValueError("--out must be a fresh directory")
    if out.exists() and not out.is_dir():
        raise ValueError("Output path is not a directory")
    for name in OUTPUT_FILES:
        if (out / name).exists():
            raise FileExistsError("Refusing to overwrite {}".format(out / name))
    if digest_file(clip_file) != CLIP_SHA256:
        raise ValueError("CLIP file SHA differs from the recovered configuration")
    if not torch.cuda.is_available():
        raise RuntimeError("This validated numerical configuration requires CUDA-compatible PPU")
    random.seed(82)
    np.random.seed(82)
    torch.manual_seed(82)
    torch.cuda.manual_seed_all(82)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    out.mkdir(parents=True, exist_ok=not require_fresh_output)

    images, paths, names_file = read_livew_images(dataset)
    pixel_sha = hashlib.sha256(images.tobytes()).hexdigest()
    print("Extracting FP32 CLIP image features from {} raw images".format(len(images)), flush=True)
    features = extract_image_features(images, clip_file)
    np.save(str(out / "image_features_fp32.npy"), features)
    savemat(str(out / "livew_imgfeature_224.mat"), {"img_feature": features})
    del images
    gc.collect()
    torch.cuda.empty_cache()

    print("Computing mixed-precision text features and cap240 CUDA masks", flush=True)
    model, _ = clip.load(str(clip_file), device="cuda:0")
    model.eval()
    text_features, mask_hashes = encode_text_features(model)
    distortions, quality = predict_probabilities(features, text_features)
    estimator = KMeans(
        n_clusters=7, random_state=82, n_init=10, init="k-means++",
        max_iter=300, tol=1e-4, algorithm="auto",
    )
    labels = estimator.fit_predict(distortions)
    centroids = estimator.cluster_centers_
    distances = np.linalg.norm(distortions - centroids[labels], axis=1, keepdims=True)
    uncertainty = np.std(quality, axis=1, keepdims=True)
    score = topsis(standard(np.hstack((min2max(distances), uncertainty))), np.array([0.05, 0.95]))
    order = np.argsort(rankdata(-score, method="min"))
    split = int(len(order) * 0.25)
    train, test = order[:split], order[split:]

    savemat(str(out / "livew_NewScene_sample_chosen_result.mat"), {
        "train_ind": train[:, None], "test_ind": test[:, None],
    })
    np.savez_compressed(
        str(out / "intermediates.npz"), distortions=distortions, quality=quality,
        clusters=labels, centroids=centroids, distances=distances, std=uncertainty,
        score=score, train_ind=train, test_ind=test,
    )
    np.savez_compressed(str(out / "normalized_text_vectors.npz"), **{
        "v" + str(i): text.cpu().numpy() for i, text in enumerate(text_features)
    })
    ranks = np.empty(len(order), int)
    ranks[order] = np.arange(1, len(order) + 1)
    train_mask = np.zeros(len(order), bool)
    train_mask[train] = True
    with (out / "image_selection.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "row_index", "image_path", "split", "rank", "cluster",
            "centroid_distance", "uncertainty", "topsis_score",
        ])
        for index, path in enumerate(paths):
            writer.writerow([
                index, path, "train" if train_mask[index] else "test", ranks[index],
                labels[index], distances[index, 0], uncertainty[index, 0], score[index],
            ])
    config = {
        "status": "generated",
        "scope": "Numerical reconstruction of LIVEW member sets; full original ranking/history is not claimed.",
        "does_not_read_author_selection": True,
        "count": len(paths), "train_count": len(train), "test_count": len(test),
        "repo": str(REPO_ROOT), "dataset": str(dataset), "clip_file": str(clip_file),
        "clip_sha256": CLIP_SHA256, "metadata_sha256": digest_file(names_file),
        "pixel_sha256": pixel_sha,
        "numpy": np.__version__, "sklearn": sklearn.__version__,
        "torch": torch.__version__, "cv2": cv2.__version__,
        "cuda": torch.version.cuda, "device": torch.cuda.get_device_name(0),
        "image_feature_precision": "FP32;128batch;RGBcvbicubic224;CLIPnorm;L2",
        "text_precision": "Original mixed CLIP;AMP encode and inplace normalized back tohalf",
        "mask": {
            "seed": 93, "probability": 0.5, "sm_count_equivalent": 30,
            "threads_per_sm_equivalent": 2048, "grid_cap": 240,
            "implementation": "PyTorch1.8.1 CUDA10.2 Philox-compatible; effective text-only cached-image branch",
            "hashes": mask_hashes,
        },
        "probability": "FP32 normalizedfeature/text dot,scale100,castlogitsFP16,FP16softmax,probabilitiescastFP32beforestd",
        "kmeans": estimator.get_params(), "topsis_weights": [0.05, 0.95], "fraction": 0.25,
        "script_sha256": digest_file(Path(__file__)),
        "philox_script_sha256": digest_file(SCRIPT_DIR / "selection_philox.py"),
        "outputs": {name: digest_file(out / name) for name in OUTPUT_FILES if name != "config.json"},
    }
    (out / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    print("Generated {} train / {} test; no author selection file read.".format(len(train), len(test)), flush=True)
    return {
        "labels": labels, "centroids": centroids, "distances": distances,
        "alldist": distortions, "quality": quality, "std": uncertainty,
        "score": score, "order": order, "split": split, "features": features,
        "image_paths": paths, "config": config,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path,
                        default=Path("/keyan/dataset/LIVEW/ChallengeDB_release"))
    parser.add_argument("--clip-file", type=Path,
                        default=Path("/tmp/subject_agiqa_weights/ViT-B-32.pt"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    return run_selection(args.dataset, args.clip_file, args.out)


if __name__ == "__main__":
    main()
