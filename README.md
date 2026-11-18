# SC-IQA
This repository provides the official implementation of **Few-label blind image quality assessment via samples chosen from new and existing scenes**  ([Pattern Recognition, 2026](https://doi.org/10.1016/j.patcog.2025.112747)).

<img width="508.5" height="359.25" alt="image" src="https://github.com/user-attachments/assets/814c43a2-2478-44ba-8216-cad0ae983060" />

---

## Environment
- Pytorch: 1.8.1
- CUDA: 10.2
- Python: 3.7

---

## Data Preparation:
To enable efficient computation in subsequent experiments, the images and corresponding labels of each dataset are stored in `.mat` files. In addition, image features extracted in advance using the CLIP image encoder are also saved.  
By running the provided `data_preprocess.py` script, all the above data preprocessing steps can be completed automatically.


---

## Sample Chosen:
The LIVEW database is used here as an example. After completing the following steps, the selected samples in both the new and existing scenes, as well as the aligned labels, will be obtained and saved in `.mat` format.

### 1. New Scene
The indices of samples selected in the new scene can be obtained by running the script `livew_NewScene_sample_chosen.py` in the ***Sample Chosen*** folder. This script consists of three components: data distortion distribution, model prediction difficulty, and TOPSIS-based fusion.

### 2. Existing Scene
The samples selected for the existing scene can be obtained by running the script `livew_ExistingScene_sample_chosen.py` in the ***Sample Chosen*** folder. This script consists of two main components: similarity-based sample selection and label alignment via nonlinear mapping.

### Recovered LIVEW selection configuration

The local reconstruction now encodes images in FP32, preserves the original
mixed-precision text encoder, explicitly replays the 240-block Philox masks
(seed 93, probability 0.5), computes FP32 dot products before scaling by 100,
uses FP16 softmax inputs/outputs outside AMP, and restores TOPSIS weights
`[0.05, 0.95]`. KMeans uses seed 82 and `n_init=10`.

On the validated PPU environment, the new-scene selection recovers all 292 LIVEW
training members and all 877 test members. The order inside those arrays differs
from the published MAT. This is a numerical reconstruction; it does not identify
the author's original hardware or all intermediate values.

Run the following from this checkout. Each stage requires a new output directory.
The checkpoint is the original CLIP ViT-B/32 file, whose SHA-256 is checked by the
generators. The commands below use the validated local Python 3.8 environment.

```bash
export LD_LIBRARY_PATH=/usr/local/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
SC_IQA_RUN=/tmp/sc_iqa_selection_recovered

/usr/local/bin/python3.8 -u 'Sample Chosen/livew_NewScene_sample_chosen.py' \
  --dataset /keyan/dataset/LIVEW/ChallengeDB_release \
  --clip-file /tmp/subject_agiqa_weights/ViT-B-32.pt \
  --out "$SC_IQA_RUN/livew"

/usr/local/bin/python3.8 -u data_preprocess.py \
  --koniq-dir /keyan/dataset/KonIQ-10k \
  --clip-file /tmp/subject_agiqa_weights/ViT-B-32.pt \
  --out "$SC_IQA_RUN/koniq"

/usr/local/bin/python3.8 -u 'Sample Chosen/livew_ExistingScene_sample_chosen.py' \
  --livew-dir "$SC_IQA_RUN/livew" \
  --koniq-features "$SC_IQA_RUN/koniq/image_features_fp32.npy" \
  --out "$SC_IQA_RUN/existing"
```

The KonIQ stage reads all 10,073 raw images in official scores-CSV order and
writes a filename manifest. Existing-scene selection retains the released
algorithm: image-vector dot product, top three sources for each selected LIVEW
image, then a unique union. It runs independently of label alignment; the latter
requires `--align-labels` and the original alignment checkpoint.

The full raw-image test selected **669 KonIQ images**, compared with **621** in
the published MAT, with **395 images in common** after matching filenames.
Thus new-scene membership is recovered, while existing-scene membership is still
different. Generated source indices refer to official CSV order; the author's
source columns use a different order, so raw source indices cannot be compared
directly. The repository's three original MAT files remain reference artifacts.

---

## Training:
The training code is provided in the script `livew_training.py`.  
The alignment weights can be downloaded from: [Alignment weights](https://www.alipan.com/s/SsPs2NWyeSi). Please use the 7-Zip application to unzip the downloaded file.

---

## Testing:
The pre-trained models can be downloaded from: [Pre-trained models](https://www.alipan.com/s/SQKD92HtufH). Please place the downloaded files in the same directory as the code and then run `livew_testing.py`.

---

## Citation
If you find this work useful, please cite:

```bibtex
@article{CHENG2026112747,
title = {Few-label blind image quality assessment via samples chosen from new and existing scenes},
journal = {Pattern Recognition},
volume = {172},
pages = {112747},
year = {2026},
issn = {0031-3203},
doi = {https://doi.org/10.1016/j.patcog.2025.112747},
url = {https://www.sciencedirect.com/science/article/pii/S0031320325014104},
author = {Deqiang Cheng and Zihao Li and Tianshu Song and Qiqi Kou and Leida Li},
}
