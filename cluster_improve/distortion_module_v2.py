"""Data-distortion-distribution module, version 2, for SC-IQA new-scene selection.

Paper module (v1)
    whole image resized to 224x224 -> CLIP ViT-B/32 image embedding -> softmax(100 * cos)
    over 5 antonym prompt pairs -> 5 probabilities -> K-means.

On KADID-10k (experiments/kadid_distortion_module.py) the v1 features follow the source
image more than the distortion: 4 of 5 dimensions are dominated by image content, 65 % of
the sharpness values saturate at 0 or 1, and the noise / lighting / contrast prompts barely
respond to noise, brightness or contrast distortions. Downsampling the whole image to 224
also removes much of the pixel-level evidence of noise, compression and pixelation.

This module (v2)
    1. native-resolution 224x224 crops on an even grid (no downsampling), CLIP embedding of
       each crop, mean of the L2-normalised crop embeddings;
    2. cosine similarity to 16 distortion-class prompts, centred across the classes
       (cos_i - mean_j cos_j), i.e. a zero-shot "which distortion" profile instead of five
       independent binary probabilities, without the x100 softmax saturation;
    3. per-dimension z-score over the unlabeled new-scene pool (transductive, label-free).
    Optional: append a 16-d PCA of the mean patch token after vision block 3, a low-level
    texture descriptor that is stronger for distortion type but is not text aligned.

The output replaces ``distortions`` in the SC-IQA pipeline; K-means, centroid distances and
TOPSIS are unchanged.
"""

import numpy as np

SIZE = 224
TOKEN_LAYER = 3
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

# Generic IQA degradation taxonomy (fixed before the KADID experiment; not tuned on KADID).
MULTI_CLASS = (
    'a high quality photo', 'a blurry photo', 'a photo with motion blur', 'a noisy photo',
    'a grainy photo', 'a photo with JPEG compression artifacts', 'a pixelated photo',
    'an overexposed photo', 'an underexposed photo', 'a low contrast photo',
    'an oversaturated photo', 'a desaturated photo', 'a photo with a color cast',
    'a photo with color banding', 'an oversharpened photo', 'a photo with jagged distorted edges',
)


def grid_positions(length, size=SIZE):
    """Evenly spaced crop offsets that cover ``length`` with the fewest crops."""
    count = max(1, int(np.ceil(length / size)))
    return np.linspace(0, length - size, count).round().astype(int).tolist()


def native_crops(rgb, size=SIZE):
    """All grid crops of an RGB uint8 HxWx3 image at native resolution, (n, size, size, 3).

    Images whose shorter side is below ``size`` are first upscaled to that side length.
    """
    height, width = rgb.shape[:2]
    if min(height, width) < size:
        import cv2
        scale = size / min(height, width)
        rgb = cv2.resize(rgb, (max(size, round(width * scale)), max(size, round(height * scale))),
                         interpolation=cv2.INTER_CUBIC)
    return np.stack([rgb[y:y + size, x:x + size]
                     for y in grid_positions(rgb.shape[0], size)
                     for x in grid_positions(rgb.shape[1], size)])


def encode_crops(images, model, device, with_tokens=False, max_batch=64):
    """Mean CLIP embedding of the native-resolution crops of every image.

    ``images`` is an iterable of RGB uint8 HxWx3 arrays of any size; ``model`` is a CLIP
    model in FP32 eval mode. Returns (N, 512) float32 L2-normalised embeddings and, with
    ``with_tokens``, the (N, 768) block-3 mean patch token averaged over crops (else None).
    """
    import torch

    mean = torch.tensor(CLIP_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(CLIP_STD, device=device).view(1, 3, 1, 1)
    captured = {}
    hook = None
    if with_tokens:
        hook = model.visual.transformer.resblocks[TOKEN_LAYER - 1].register_forward_hook(
            lambda module, inputs, output: captured.__setitem__('tokens', output[1:].mean(0)))
    embeddings, tokens = [], []
    try:
        with torch.no_grad():
            for rgb in images:
                crops = torch.from_numpy(native_crops(rgb)).permute(0, 3, 1, 2)
                parts, token_parts = [], []
                for start in range(0, len(crops), max_batch):
                    x = (crops[start:start + max_batch].to(device).float() / 255. - mean) / std
                    parts.append(torch.nn.functional.normalize(model.encode_image(x).float(), dim=-1))
                    if with_tokens:
                        token_parts.append(captured['tokens'].float())
                emb = torch.nn.functional.normalize(torch.cat(parts).mean(0), dim=-1)
                embeddings.append(emb.cpu().numpy())
                if with_tokens:
                    tokens.append(torch.cat(token_parts).mean(0).cpu().numpy())
    finally:
        if hook is not None:
            hook.remove()
    return (np.stack(embeddings).astype(np.float32),
            np.stack(tokens).astype(np.float32) if with_tokens else None)


def encode_class_prompts(model, device, clip_module):
    """L2-normalised FP32 text embeddings of MULTI_CLASS, (16, 512)."""
    import torch
    with torch.no_grad():
        text = model.encode_text(clip_module.tokenize(list(MULTI_CLASS)).to(device)).float()
    return torch.nn.functional.normalize(text, dim=-1).cpu().numpy()


def zscore(x):
    sd = x.std(0)
    sd[sd == 0] = 1
    return (x - x.mean(0)) / sd


def distortion_features(crop_embeddings, class_text, tokens=None, token_dims=16):
    """Distortion-distribution features for clustering, (N, 16) or (N, 16 + token_dims)."""
    cos = np.asarray(crop_embeddings, np.float64) @ np.asarray(class_text, np.float64).T
    features = zscore(cos - cos.mean(1, keepdims=True))
    if tokens is None:
        return features
    from sklearn.decomposition import PCA
    low_level = PCA(token_dims, random_state=0).fit_transform(np.asarray(tokens, np.float64))
    return np.hstack([features, zscore(low_level)])
