"""
livew_training_step0.py
SC-IQA 第一步：在旧场景 (KonIQ-10k) 的"选中样本 + 对齐后标签"上微调 CLIP。

对应仓库 livew_training.py 中被注释掉的 "Old Date" 分支（step0）。
step0 结束后得到 livew_training_step0_best.pth，需改名为 koniq2livew_step0_best.pth，
供 livew_training.py (step1, 新场景 LIVEC) 加载。

训练设置沿用 livew_training.py：
  CLIP ViT-B/32 全参数微调（含文本编码器）、SGD(lr=1e-3, 无动量)、MSE、
  batch 192、100 epoch、244x244 图随机裁 224、提示词 "high/low quality photo"。
"""
import time

import numpy as np
import scipy.io as sio
import scipy.stats
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from clip import clip  # 使用仓库自带的 clip 目录

# ------------------------------ 配置 ------------------------------
KONIQ_DATA = "koniq10k_data_244.mat"                    # 键 X: (N,3,244,244) uint8
KONIQ_ALIGN = "livew_ExistingScene_alignment.mat"       # 键 koniq_Yalign: 对齐后标签，范围 [1,5]
KONIQ_SPLIT = "livew_ExistingScene_sample_chosen.mat"   # 键 train_ind / test_ind

INIT_WEIGHTS = None   # None = 从原始 CLIP 开始（我的推断，未验证）；也可填某个 .pth 路径
SAVE_BEST = "livew_training_step0_best.pth"   # 验证 PLCC 最高时保存
SAVE_NOW = "livew_training_step0_now.pth"     # 验证 SRCC 最高时保存（沿用原脚本的命名）

EPOCHS = 100
BATCH_TRAIN = 192
BATCH_TEST = 256
LR = 1e-3
APPLY_LR_DECAY = False  # False = 与已发布脚本的实际行为一致（学习率恒为 1e-3）
SEED = 0
CLASSNAME = ["high", "low"]

MEAN = (0.485, 0.456, 0.406)  # 与原脚本一致：训练/测试用 ImageNet 均值方差
STD = (0.229, 0.224, 0.225)


# ------------------------------ 数据 ------------------------------
class MyData(Dataset):
    def __init__(self, images, labels):
        self.images = images
        self.labels = torch.FloatTensor(labels)

    def __len__(self):
        return self.images.shape[0]

    def __getitem__(self, index):
        return torch.from_numpy(self.images[index]), self.labels[index]


def load_existing_scene():
    X = sio.loadmat(KONIQ_DATA)["X"]
    Y = np.asarray(sio.loadmat(KONIQ_ALIGN)["koniq_Yalign"], dtype=np.float32).reshape(-1, 1)
    split = sio.loadmat(KONIQ_SPLIT)
    ind_train = split["train_ind"].ravel().astype(np.int64)
    ind_test = split["test_ind"].ravel().astype(np.int64)

    # 基本检查：图像数与标签数必须一致，下标必须落在范围内（0 基）
    assert X.shape[0] == Y.shape[0], f"图像数 {X.shape[0]} 与对齐标签数 {Y.shape[0]} 不一致"
    assert ind_train.min() >= 0 and ind_train.max() < X.shape[0], "train_ind 越界（是否为 1 基下标？）"
    assert ind_test.min() >= 0 and ind_test.max() < X.shape[0], "test_ind 越界（是否为 1 基下标？）"
    print(f"KonIQ: N={X.shape[0]}, train={len(ind_train)}, test={len(ind_test)}, "
          f"aligned label range=[{Y.min():.3f}, {Y.max():.3f}]")

    train = MyData(X[ind_train], Y[ind_train])
    test = MyData(X[ind_test], Y[ind_test])
    del X
    return train, test


# ------------------------------ 模型前向 ------------------------------
def normalize(x):
    mean = torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=x.device).view(1, 3, 1, 1)
    return (x / 255.0 - mean) / std


def predict(model, x, text):
    """返回 P("high quality photo")，温度系数 100，范围 (0,1)。"""
    img = model.encode_image(x)
    txt = model.encode_text(text)
    img = img / img.norm(dim=-1, keepdim=True)
    txt = txt / txt.norm(dim=-1, keepdim=True)
    return (100.0 * img @ txt.T).softmax(dim=-1)[:, 0]


def train_epoch(loader, model, loss_fn, optimizer, device, epoch):
    model.train()
    text = clip.tokenize([f"{c} quality photo" for c in CLASSNAME]).to(device)
    total_loss, preds, labels = 0.0, [], []
    for idx, (x, y) in enumerate(loader):
        optimizer.zero_grad()

        # 与原脚本一致：每个 batch 固定种子，整个 batch 共用一个随机裁剪偏移
        torch.random.manual_seed(len(loader) * epoch + idx)
        rd = torch.randint(20, (3,))
        r0, r1 = int(rd[0]), int(rd[1])
        x = x.to(device).float()[:, :, r0:r0 + 224, r1:r1 + 224]
        if r1 < 10:  # 约 50% 概率水平翻转
            x = torch.flip(x, dims=[3])
        x = normalize(x)

        y = (y.to(device).float() - 1.0) / 4.0   # [1,5] -> [0,1]
        pred = predict(model, x, text)
        loss = loss_fn(pred.unsqueeze(1), y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        preds.append(pred.detach().cpu().numpy())
        labels.append(y[:, 0].cpu().numpy())

    plcc, _ = scipy.stats.pearsonr(np.concatenate(preds), np.concatenate(labels))
    print(f"train loss: {total_loss / len(loader):.6f}  [train plcc] {plcc:.4f}")


def evaluate(loader, model, device):
    model.eval()
    text = clip.tokenize([f"{c} quality photo" for c in CLASSNAME]).to(device)
    preds, labels = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device).float()[:, :, 10:10 + 224, 10:10 + 224]  # 中心裁剪
            x = normalize(x)
            y = (y.float().numpy() - 1.0) / 4.0
            preds.append(predict(model, x, text).cpu().numpy())
            labels.append(y[:, 0])
    preds, labels = np.concatenate(preds), np.concatenate(labels)
    plcc, _ = scipy.stats.pearsonr(preds, labels)
    srcc, _ = scipy.stats.spearmanr(preds, labels)
    print(f"[test plcc] {plcc:.4f}  [test srcc] {srcc:.4f}")
    return plcc, srcc


# ------------------------------ 主流程 ------------------------------
if __name__ == "__main__":
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cuda:0")

    model, _ = clip.load("ViT-B/32", device=device)
    model.float()
    if INIT_WEIGHTS is not None:
        model.load_state_dict(torch.load(INIT_WEIGHTS, map_location=device))

    train_set, test_set = load_existing_scene()
    train_loader = DataLoader(train_set, batch_size=BATCH_TRAIN, shuffle=True, pin_memory=True, num_workers=0)
    test_loader = DataLoader(test_set, batch_size=BATCH_TEST, shuffle=False, pin_memory=True, num_workers=0)

    loss_fn = nn.MSELoss()
    lr = LR
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)  # 对 CLIP 全部参数微调

    best_plcc, best_srcc = 0.0, 0.0
    best_plcc_epoch, best_srcc_epoch = 0, 0
    consecutive_below_best = 0

    for i in range(EPOCHS):
        start = time.time()

        if APPLY_LR_DECAY:
            # 原脚本想要实现的调度（但原脚本没有把新学习率写回优化器）
            if i == 14:
                lr *= 0.3
            if i > 34 and lr > 5e-8 and consecutive_below_best >= 2:
                lr *= 0.5
                consecutive_below_best = 0
            for g in optimizer.param_groups:
                g["lr"] = lr

        print(f"----- Epoch {i + 1} ----- lr: {optimizer.param_groups[0]['lr']}")
        train_epoch(train_loader, model, loss_fn, optimizer, device, i)
        plcc, srcc = evaluate(test_loader, model, device)

        if plcc > best_plcc:
            best_plcc, best_plcc_epoch = plcc, i + 1
            torch.save(model.state_dict(), SAVE_BEST)
            consecutive_below_best = 0
        else:
            consecutive_below_best += 1

        if srcc > best_srcc:
            best_srcc, best_srcc_epoch = srcc, i + 1
            torch.save(model.state_dict(), SAVE_NOW)

        print(f"[epoch time] {time.time() - start:.1f}s")

    print(f"best plcc @ epoch {best_plcc_epoch}: {best_plcc:.4f}; "
          f"best srcc @ epoch {best_srcc_epoch}: {best_srcc:.4f}")
    print(f"下一步: cp {SAVE_BEST} koniq2livew_step0_best.pth  然后运行 livew_training.py")
