"""LIVEW new-scene selection with the v2 data-distortion-distribution module.

Only the clustering input changes. The model-prediction-difficulty path (masked text
encoders -> quality std), the 224x224 FP32 image features used by the existing-scene
module, K-means (k=7, seed 82), centroid distances, TOPSIS and the 25 % split are the
functions of ``livew_NewScene_sample_chosen.py`` called in the same order, and the
outputs have the same names and format, so ``livew_ExistingScene_sample_chosen.py`` and
the training scripts read them unchanged.

    --distortion paper      original 5-d prompt-pair probabilities (control; same split
                            as the original script on the same machine)
    --distortion v2         native-resolution crops + 16 distortion-class prompts
    --distortion v2_tokens  v2 + 16-d PCA of the block-3 patch tokens

    --selection topsis      original global TOPSIS ranking (default)
    --selection stratified  experimental: the 25 % quota is split over the 7 distortion
                            clusters in proportion to their size, TOPSIS order within each

See Sample Chosen/distortion_module_v2.py and results/kadid_distortion_module/report.md.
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
from scipy.io import savemat
from scipy.stats import rankdata
from sklearn.cluster import KMeans
import sklearn
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path[:0] = [str(REPO_ROOT), str(SCRIPT_DIR), str(REPO_ROOT / "Sample Chosen")]
from clip import clip
import distortion_module_v2 as dm
import livew_NewScene_sample_chosen as base

OUTPUT_FILES = base.OUTPUT_FILES


def kmeans_algorithm():
    """The original "auto" where it still exists (identical result on that machine)."""
    major, minor = (int(v) for v in sklearn.__version__.split(".")[:2])
    return "auto" if (major, minor) < (1, 3) else "lloyd"


def iter_raw_images(dataset, paths):
    """Full-resolution RGB images in the same order as ``base.read_livew_images``."""
    for path in paths:
        image = cv2.imread(str(dataset / path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Cannot read image: {}".format(dataset / path))
        yield cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def stratified_order(order, labels, split):
    """Pick ``split`` images: per-cluster quotas by largest remainder, TOPSIS order inside."""
    clusters, sizes = np.unique(labels, return_counts=True)
    exact = split * sizes / sizes.sum()
    quota = np.floor(exact).astype(int)
    for index in np.argsort(-(exact - quota), kind="stable")[:split - quota.sum()]:
        quota[index] += 1
    remaining = dict(zip(clusters.tolist(), quota.tolist()))
    chosen = []
    for index in order:
        if remaining[labels[index]] > 0:
            remaining[labels[index]] -= 1
            chosen.append(index)
    chosen = np.asarray(chosen)
    rest = order[~np.isin(order, chosen)]
    return np.concatenate([chosen, rest]), dict(zip(clusters.tolist(), quota.tolist()))


def v2_distortions(dataset, paths, clip_file, device, with_tokens):
    """v2 features from a fresh FP32 model (the base text path leaves masks applied)."""
    model, _ = clip.load(str(clip_file), device=device)
    model.float().eval()
    class_text = dm.encode_class_prompts(model, device, clip)
    crops, tokens = dm.encode_crops(iter_raw_images(dataset, paths), model, device,
                                    with_tokens=with_tokens)
    del model
    gc.collect()
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    return dm.distortion_features(crops, class_text, tokens), crops, class_text, tokens


def run_selection(dataset, clip_file, out, distortion="v2", selection="topsis",
                  weights=(0.05, 0.95), fraction=0.25, device="cuda:0"):
    dataset, clip_file, out = (Path(path).resolve() for path in (dataset, clip_file, out))
    if out == REPO_ROOT or out == SCRIPT_DIR:
        raise ValueError("Use a separate output directory to preserve the author MAT files")
    if out.exists():
        raise ValueError("--out must be a fresh directory")
    if base.digest_file(clip_file) != base.CLIP_SHA256:
        raise ValueError("CLIP file SHA differs from the recovered configuration")
    cuda = str(device).startswith("cuda")
    if cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    if not cuda:
        print("WARNING: the quality-std path is only validated on CUDA/PPU; "
              "a CPU run is for smoke tests", flush=True)
    random.seed(82)
    np.random.seed(82)
    torch.manual_seed(82)
    if cuda:
        torch.cuda.manual_seed_all(82)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
    weights = np.asarray(weights, dtype=float)
    out.mkdir(parents=True)

    # ---- unchanged SC-IQA path: 224 features + model-prediction difficulty ----
    images, paths, names_file = base.read_livew_images(dataset)
    pixel_sha = hashlib.sha256(images.tobytes()).hexdigest()
    print("Extracting FP32 CLIP 224 features from {} raw images".format(len(images)), flush=True)
    features = base.extract_image_features(images, clip_file, device=device)
    np.save(str(out / "image_features_fp32.npy"), features)
    savemat(str(out / "livew_imgfeature_224.mat"), {"img_feature": features})
    del images
    gc.collect()
    print("Computing masked text features and quality uncertainty", flush=True)
    model, _ = clip.load(str(clip_file), device=device)
    model.eval()
    text_features, mask_hashes = base.encode_text_features(model, device=device)
    paper_distortions, quality = base.predict_probabilities(features, text_features, device=device)
    del model
    gc.collect()
    if cuda:
        torch.cuda.empty_cache()

    # ---- data distortion distribution: the only replaced component ----
    extras = {"paper_distortions": paper_distortions}
    if distortion == "paper":
        distortions = paper_distortions
    else:
        print("Encoding native-resolution crops for the v2 distortion module", flush=True)
        distortions, crops, class_text, tokens = v2_distortions(
            dataset, paths, clip_file, device, distortion == "v2_tokens")
        extras.update(crop_embeddings=crops, class_text=class_text)
        if tokens is not None:
            extras["block3_tokens"] = tokens

    estimator = KMeans(n_clusters=7, random_state=82, n_init=10, init="k-means++",
                       max_iter=300, tol=1e-4, algorithm=kmeans_algorithm())
    labels = estimator.fit_predict(distortions)
    centroids = estimator.cluster_centers_
    distances = np.linalg.norm(distortions - centroids[labels], axis=1, keepdims=True)
    uncertainty = np.std(quality, axis=1, keepdims=True)
    score = base.topsis(base.standard(np.hstack((base.min2max(distances), uncertainty))), weights)
    order = np.argsort(rankdata(-score, method="min"))
    split = int(len(order) * fraction)
    quotas = None
    if selection == "stratified":
        order, quotas = stratified_order(order, labels, split)
    train, test = order[:split], order[split:]

    savemat(str(out / "livew_NewScene_sample_chosen_result.mat"), {
        "train_ind": train[:, None], "test_ind": test[:, None],
    })
    np.savez_compressed(
        str(out / "intermediates.npz"), distortions=distortions, quality=quality,
        clusters=labels, centroids=centroids, distances=distances, std=uncertainty,
        score=score, train_ind=train, test_ind=test, **extras,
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
        writer.writerow(["row_index", "image_path", "split", "rank", "cluster",
                         "centroid_distance", "uncertainty", "topsis_score"])
        for index, path in enumerate(paths):
            writer.writerow([index, path, "train" if train_mask[index] else "test", ranks[index],
                             labels[index], distances[index, 0], uncertainty[index, 0],
                             score[index]])
    cluster_sizes = np.bincount(labels, minlength=7)
    config = {
        "status": "generated",
        "scope": "SC-IQA LIVEW new-scene selection with a replaceable distortion module.",
        "does_not_read_author_selection": True,
        "count": len(paths), "train_count": len(train), "test_count": len(test),
        "repo": str(REPO_ROOT), "dataset": str(dataset), "clip_file": str(clip_file),
        "clip_sha256": base.CLIP_SHA256, "metadata_sha256": base.digest_file(names_file),
        "pixel_sha256": pixel_sha,
        "numpy": np.__version__, "sklearn": sklearn.__version__,
        "torch": torch.__version__, "cv2": cv2.__version__,
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(0) if cuda else str(device),
        "image_feature_precision": "FP32;128batch;RGBcvbicubic224;CLIPnorm;L2",
        "mask": {"seed": 93, "probability": 0.5, "sm_count_equivalent": 30,
                 "threads_per_sm_equivalent": 2048, "hashes": mask_hashes},
        "distortion_module": {
            "name": distortion,
            "description": {
                "paper": "resize224 CLIP + softmax(100 cos) over 5 antonym prompt pairs",
                "v2": "native 224 grid crops, mean CLIP embedding, centred cos to 16 "
                      "distortion-class prompts, z-score",
                "v2_tokens": "v2 + z(PCA16(block-3 mean patch token))",
            }[distortion],
            "class_prompts": list(dm.MULTI_CLASS) if distortion != "paper" else None,
            "dims": int(distortions.shape[1]),
        },
        "selection": selection, "stratified_quotas": quotas,
        "cluster_sizes": cluster_sizes.tolist(),
        "train_per_cluster": np.bincount(labels[train], minlength=7).tolist(),
        "kmeans": estimator.get_params(), "topsis_weights": weights.tolist(),
        "fraction": fraction,
        "script_sha256": base.digest_file(Path(__file__)),
        "base_script_sha256": base.digest_file(Path(base.__file__)),
        "distortion_module_sha256": base.digest_file(Path(dm.__file__)),
        "philox_script_sha256": base.digest_file(Path(base.__file__).with_name("selection_philox.py")),
        "outputs": {name: base.digest_file(out / name)
                    for name in OUTPUT_FILES if name != "config.json"},
    }
    (out / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print("distortion={} selection={}: {} train / {} test; clusters {}; train per cluster {}".format(
        distortion, selection, len(train), len(test), cluster_sizes.tolist(),
        config["train_per_cluster"]), flush=True)
    return config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path,
                        default=Path("/keyan/dataset/LIVEW/ChallengeDB_release"))
    parser.add_argument("--clip-file", type=Path,
                        default=Path("/tmp/subject_agiqa_weights/ViT-B-32.pt"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--distortion", choices=("paper", "v2", "v2_tokens"), default="v2")
    parser.add_argument("--selection", choices=("topsis", "stratified"), default="topsis")
    parser.add_argument("--weights", type=float, nargs=2, default=(0.05, 0.95),
                        metavar=("DISTANCE", "UNCERTAINTY"))
    parser.add_argument("--fraction", type=float, default=0.25)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)
    return run_selection(args.dataset, args.clip_file, args.out, args.distortion,
                         args.selection, args.weights, args.fraction, args.device)


if __name__ == "__main__":
    main()
