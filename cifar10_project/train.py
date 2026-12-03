"""CIFAR-10 训练脚本。

用法示例(完整实验列表见 README.md):
    python train.py --model simple_cnn --aug basic
    python train.py --model resnet18_pretrained --aug basic

特性:固定随机种子、混合精度(AMP)、cosine 学习率调度、label smoothing、
早停(按验证准确率)、按验证准确率保存最优 checkpoint、逐轮指标写入 log.csv。
"""
import argparse
import csv
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from data import get_dataloaders
from models import build_model

# 各模型默认超参。image_size=224 表示先 Resize 再输入,匹配 ImageNet 预训练结构
MODEL_DEFAULTS = {
    "simple_cnn": dict(image_size=32, epochs=60, batch_size=128, lr=0.05, wd=5e-4),
    "resnet18_scratch": dict(image_size=32, epochs=60, batch_size=128, lr=0.05, wd=5e-4),
    "resnet18_pretrained": dict(image_size=224, epochs=15, batch_size=128, lr=0.01, wd=1e-4),
}


def parse_args():
    p = argparse.ArgumentParser(description="CIFAR-10 训练脚本")
    p.add_argument("--model", required=True, choices=list(MODEL_DEFAULTS))
    p.add_argument("--aug", default="basic", choices=["none", "basic", "strong"],
                   help="数据增强:none=无 / basic=裁剪+翻转 / strong=basic+RandAugment+随机擦除")
    p.add_argument("--epochs", type=int, default=None, help="不填则用模型默认值")
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--wd", type=float, default=None, help="weight decay")
    p.add_argument("--image-size", type=int, default=None)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--patience", type=int, default=10,
                   help="早停:验证准确率连续 N 轮不提升则停止")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--data-root", default="./data")
    p.add_argument("--out", default="./outputs")
    p.add_argument("--fresh", action="store_true",
                   help="忽略已有 checkpoint 从头训练(默认检测到 checkpoint 自动断点续训)")
    args = p.parse_args()

    defaults = MODEL_DEFAULTS[args.model]
    for key in ("epochs", "batch_size", "lr", "wd", "image_size"):
        if getattr(args, key) is None:
            setattr(args, key, defaults[key])
    return args


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None, desc=""):
    """跑一轮。optimizer 为 None 表示验证。返回 (平均 loss, 准确率)。"""
    training = optimizer is not None
    model.train() if training else model.eval()
    total_loss, correct, total = 0.0, 0, 0
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for x, y in tqdm(loader, desc=desc, leave=False):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, enabled=scaler is not None):
                    logits = model(x)
                    loss = criterion(logits, y)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(x)
                loss = criterion(logits, y)
            total_loss += loss.item() * y.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            total += y.size(0)
    return total_loss / total, correct / total


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run_dir = Path(args.out) / f"{args.model}_{args.aug}"
    run_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, _, classes = get_dataloaders(
        data_root=args.data_root, image_size=args.image_size, aug=args.aug,
        batch_size=args.batch_size, num_workers=args.num_workers, seed=args.seed)
    print(f"[数据] 类别: {classes}")
    print(f"[数据] 训练 {len(train_loader.dataset)} 张 / 验证 {len(val_loader.dataset)} 张")

    model = build_model(args.model, pretrained=args.model == "resnet18_pretrained",
                        image_size=args.image_size).to(device)
    print(f"[模型] {args.model},参数量 {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M,设备 {device}")

    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr,
                                momentum=0.9, weight_decay=args.wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")

    # ---- 断点续训:检测到 checkpoint 则恢复全部状态,从下一轮继续 ----
    ckpt_path = run_dir / "checkpoint.pth"
    start_epoch, best_acc, bad_epochs, resumed = 1, 0.0, 0, False
    if ckpt_path.is_file() and not args.fresh:
        state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        start_epoch = state["epoch"] + 1
        best_acc = state["best_acc"]
        bad_epochs = state["bad_epochs"]
        random.setstate(state["rng_python"])
        np.random.set_state(state["rng_numpy"])
        torch.set_rng_state(state["rng_torch"])
        if state.get("rng_cuda") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["rng_cuda"])
        resumed = True
        if start_epoch > args.epochs:
            print(f"该运行已训练至 epoch {state['epoch']},不少于设定的 {args.epochs} 轮,无需继续。")
            return
        print(f"[断点续训] 从 epoch {start_epoch} 继续(历史最佳 val_acc {best_acc:.4f})")

    # 先写一份初始 config,即使训练被中断,evaluate/visualize 也能用已有 best.pth 工作
    config = {**vars(args), "class_names": classes}
    (run_dir / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")

    log_path = run_dir / "log.csv"
    with open(log_path, "a" if resumed else "w", newline="", encoding="utf-8") as f:
        if not resumed:
            csv.writer(f).writerow(
                ["epoch", "lr", "train_loss", "train_acc", "val_loss", "val_acc", "seconds"])

    def save_checkpoint(epoch):
        """原子化保存续训所需全部状态(先写临时文件再替换,中断不会损坏旧 checkpoint)。"""
        ckpt = {"epoch": epoch,
                "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                "best_acc": best_acc, "bad_epochs": bad_epochs,
                "rng_python": random.getstate(), "rng_numpy": np.random.get_state(),
                "rng_torch": torch.get_rng_state(),
                "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}
        try:
            tmp = ckpt_path.with_suffix(".tmp")
            torch.save(ckpt, tmp)
            os.replace(tmp, ckpt_path)
        except OSError as e:  # 如 OneDrive 同步短暂占用文件,不中断训练
            print(f"[警告] checkpoint 写入失败({e}),本轮状态未保存,继续训练")

    epoch = start_epoch - 1
    try:
        for epoch in range(start_epoch, args.epochs + 1):
            t0 = time.time()
            tr_loss, tr_acc = run_epoch(model, train_loader, criterion, device,
                                        optimizer=optimizer, scaler=scaler, desc=f"train {epoch}")
            va_loss, va_acc = run_epoch(model, val_loader, criterion, device,
                                        desc=f"val {epoch}")
            lr_now = optimizer.param_groups[0]["lr"]
            scheduler.step()
            seconds = time.time() - t0

            star = ""
            if va_acc > best_acc:
                best_acc, bad_epochs = va_acc, 0
                torch.save(model.state_dict(), run_dir / "best.pth")
                star = "  <- best"
            else:
                bad_epochs += 1
            print(f"epoch {epoch:3d} | lr {lr_now:.4f} | train {tr_loss:.3f}/{tr_acc:.4f} "
                  f"| val {va_loss:.3f}/{va_acc:.4f} | {seconds:.0f}s{star}")

            with open(log_path, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([epoch, f"{lr_now:.5f}", f"{tr_loss:.4f}",
                                        f"{tr_acc:.4f}", f"{va_loss:.4f}",
                                        f"{va_acc:.4f}", f"{seconds:.1f}"])

            save_checkpoint(epoch)

            if bad_epochs >= args.patience:
                print(f"早停:验证准确率已连续 {args.patience} 轮未提升")
                break
    except KeyboardInterrupt:
        print(f"\n[中断] 训练在 epoch {epoch} 被打断。checkpoint 已保存,"
              f"重新运行同一命令即可从 epoch {epoch + 1} 继续。")
        return

    # 正常结束(跑满轮数或早停):清理中间 checkpoint,写最终产物
    ckpt_path.unlink(missing_ok=True)
    torch.save(model.state_dict(), run_dir / "last.pth")
    config["best_val_acc"] = best_acc
    (run_dir / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"完成。最佳验证准确率 {best_acc:.4f},产物目录:{run_dir}")


if __name__ == "__main__":
    main()
