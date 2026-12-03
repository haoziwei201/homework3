"""在测试集上评估:总体/每类准确率 + 混淆矩阵。

用法:python evaluate.py --run outputs/simple_cnn_basic

注意:测试集只在实验最终评估一次;训练过程中的调参请看验证集指标。
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets
from tqdm import tqdm

from data import build_eval_transform
from models import build_model

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, help="训练输出目录,如 outputs/simple_cnn_basic")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--data-root", default="./data")
    return p.parse_args()


@torch.no_grad()
def predict_all(model, loader, device):
    model.eval()
    preds, labels = [], []
    for x, y in tqdm(loader, desc="test", leave=False):
        preds.append(model(x.to(device)).argmax(1).cpu())
        labels.append(y)
    return torch.cat(preds).numpy(), torch.cat(labels).numpy()


def plot_confusion_matrix(cm, class_names, path):
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_names)), class_names, rotation=45, ha="right")
    ax.set_yticks(range(len(class_names)), class_names)
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("预测类别")
    ax.set_ylabel("真实类别")
    ax.set_title("混淆矩阵(测试集)")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_per_class_accuracy(per_class, class_names, path):
    fig, ax = plt.subplots(figsize=(9, 4))
    colors = plt.cm.RdYlGn(np.array(per_class) / 1.0)
    ax.bar(class_names, per_class, color=colors)
    for i, v in enumerate(per_class):
        ax.text(i, v + 0.015, f"{v:.2%}", ha="center", fontsize=8)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("准确率")
    ax.set_title("每类准确率(测试集)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    args = parse_args()
    run_dir = Path(args.run)
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build_model(config["model"], pretrained=False, image_size=config["image_size"])
    model.load_state_dict(torch.load(run_dir / "best.pth", map_location=device))
    model.to(device)

    test_ds = datasets.CIFAR10(args.data_root, train=False,
                               transform=build_eval_transform(config["image_size"]))
    loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=2, pin_memory=True)
    preds, labels = predict_all(model, loader, device)

    names = config["class_names"]
    acc = float((preds == labels).mean())
    per_class = np.array([float((preds[labels == k] == k).mean()) for k in range(len(names))])

    cm = np.zeros((len(names), len(names)), dtype=int)
    for true, pred in zip(labels, preds):
        cm[true, pred] += 1

    plot_confusion_matrix(cm, names, run_dir / "confusion_matrix.png")
    plot_per_class_accuracy(per_class, names, run_dir / "per_class_accuracy.png")

    result = {"test_acc": acc,
              "per_class_acc": {n: float(a) for n, a in zip(names, per_class)},
              "confusion_matrix": cm.tolist(),
              "best_val_acc": config.get("best_val_acc")}
    (run_dir / "test_result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n测试集总体准确率:{acc:.4f}")
    for name, a in zip(names, per_class):
        print(f"  {name:<12} {a:.4f}")
    print(f"结果已保存:{run_dir / 'test_result.json'}")


if __name__ == "__main__":
    main()
