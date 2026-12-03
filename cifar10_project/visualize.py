"""可视化:训练曲线 / 误分类样本 / Grad-CAM 热力图。

用法:
    python visualize.py --run outputs/simple_cnn_basic                    # 曲线 + 误分类样本
    python visualize.py --run outputs/resnet18_pretrained_basic --gradcam # 额外生成 Grad-CAM
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets
from tqdm import tqdm

from data import CIFAR_MEAN, CIFAR_STD, build_eval_transform
from models import build_model

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

_MEAN = torch.tensor(CIFAR_MEAN).view(3, 1, 1)
_STD = torch.tensor(CIFAR_STD).view(3, 1, 1)


def denorm(img_tensor):
    """反归一化,便于把张量画回正常图像。"""
    return (img_tensor * _STD + _MEAN).clamp(0, 1)


def load_model_and_testset(run_dir, data_root):
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(config["model"], pretrained=False, image_size=config["image_size"])
    model.load_state_dict(torch.load(run_dir / "best.pth", map_location=device))
    model.to(device).eval()
    test_ds = datasets.CIFAR10(data_root, train=False,
                               transform=build_eval_transform(config["image_size"]))
    return model, device, test_ds, config["class_names"]


def plot_curves(run_dir):
    rows = list(csv.DictReader(open(run_dir / "log.csv", encoding="utf-8")))
    epochs = [int(r["epoch"]) for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key, title in ((axes[0], "loss", "Loss"), (axes[1], "acc", "Accuracy")):
        ax.plot(epochs, [float(r[f"train_{key}"]) for r in rows], label="train")
        ax.plot(epochs, [float(r[f"val_{key}"]) for r in rows], label="val")
        ax.set_xlabel("epoch")
        ax.set_title(title)
        ax.legend()
        ax.grid(alpha=0.3)
    fig.suptitle(str(run_dir))
    fig.tight_layout()
    fig.savefig(run_dir / "curves.png", dpi=150)
    plt.close(fig)
    print(f"已保存 {run_dir / 'curves.png'}")


@torch.no_grad()
def plot_misclassified(model, device, test_ds, names, run_dir, n=25):
    loader = DataLoader(test_ds, batch_size=256, shuffle=False)
    errors = []
    for x, y in tqdm(loader, desc="扫描测试集", leave=False):
        pred = model(x.to(device)).argmax(1).cpu()
        for i in (pred != y).nonzero().flatten().tolist():
            if len(errors) >= n:
                break
            errors.append((x[i], names[pred[i]], names[y[i]]))
        if len(errors) >= n:
            break
    if not errors:
        print("测试集上没有找到误分类样本")
        return

    cols = 5
    rows = (len(errors) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(12, 2.6 * rows))
    for ax, (img, pred, true) in zip(axes.flat, errors):
        ax.imshow(denorm(img).permute(1, 2, 0).numpy())
        ax.set_title(f"pred {pred}\ntrue {true}", fontsize=8, color="crimson")
        ax.axis("off")
    for ax in axes.flat[len(errors):]:
        ax.axis("off")
    fig.suptitle("误分类样本(测试集)")
    fig.tight_layout()
    fig.savefig(run_dir / "misclassified.png", dpi=150)
    plt.close(fig)
    print(f"已保存 {run_dir / 'misclassified.png'}")


class GradCAM:
    """标准 Grad-CAM:对 model.gradcam_layer 的输出计算类别梯度加权激活图。"""

    def __init__(self, model):
        self.model = model
        self.act, self.grad = None, None
        model.gradcam_layer.register_forward_hook(self._save_act)
        model.gradcam_layer.register_full_backward_hook(self._save_grad)

    def _save_act(self, module, inp, out):
        self.act = out.detach()

    def _save_grad(self, module, grad_in, grad_out):
        self.grad = grad_out[0].detach()

    def __call__(self, x, class_idx=None):
        self.model.zero_grad()
        out = self.model(x)
        if class_idx is None:
            class_idx = out.argmax(1)
        out.gather(1, class_idx.view(-1, 1)).sum().backward()
        w = self.grad.mean(dim=(2, 3), keepdim=True)     # 通道权重 = 梯度全局平均
        cam = F.relu((w * self.act).sum(1))              # 加权求和 + ReLU
        cam = cam / cam.flatten(1).max(1).values.clamp(min=1e-8).view(-1, 1, 1)
        return cam                                       # (N, h, w),取值 [0, 1]


def plot_gradcam(model, device, test_ds, names, run_dir, n=8):
    cam_tool = GradCAM(model)
    x = torch.stack([test_ds[i][0] for i in range(n)]).to(device)
    y = torch.tensor([test_ds[i][1] for i in range(n)])
    with torch.no_grad():
        preds = model(x).argmax(1).cpu()

    cams = cam_tool(x)  # (N, h, w)
    cams = F.interpolate(cams.unsqueeze(1).cpu(), size=x.shape[2:],
                         mode="bilinear").squeeze(1)

    fig, axes = plt.subplots(2, n, figsize=(2.2 * n, 5))
    for i in range(n):
        img = denorm(x[i].cpu()).permute(1, 2, 0).numpy()
        axes[0, i].imshow(img)
        mark = "对" if preds[i] == y[i] else "错"
        axes[0, i].set_title(f"{names[preds[i]]}({mark})", fontsize=9)
        axes[1, i].imshow(img)
        axes[1, i].imshow(cams[i].numpy(), cmap="jet", alpha=0.5)
        for ax in (axes[0, i], axes[1, i]):
            ax.axis("off")
    fig.suptitle("Grad-CAM:上排为原图与预测,下排为模型关注区域热力图")
    fig.tight_layout()
    fig.savefig(run_dir / "gradcam.png", dpi=150)
    plt.close(fig)
    print(f"已保存 {run_dir / 'gradcam.png'}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, help="训练输出目录")
    p.add_argument("--gradcam", action="store_true", help="同时生成 Grad-CAM 热力图")
    p.add_argument("--data-root", default="./data")
    args = p.parse_args()

    run_dir = Path(args.run)
    plot_curves(run_dir)
    model, device, test_ds, names = load_model_and_testset(run_dir, args.data_root)
    plot_misclassified(model, device, test_ds, names, run_dir)
    if args.gradcam:
        plot_gradcam(model, device, test_ds, names, run_dir)


if __name__ == "__main__":
    main()
