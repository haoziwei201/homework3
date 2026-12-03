"""数据加载:CIFAR-10 数据准备、训练/验证集划分与数据增强策略。"""
import hashlib
import tarfile
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

# CIFAR-10 三个通道的均值/标准差(由训练集统计得到)
CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)

# 官方归档文件的 md5,用于校验手动下载的 tar.gz 完整性
CIFAR_TGZ_MD5 = "c58f30108f718f92721af3b95e74349a"


def build_train_transform(image_size: int, aug: str):
    """训练集增强。aug 取值:
    - none:   不做增强
    - basic:  RandomCrop(padding=4) + 水平翻转
    - strong: basic + RandAugment + 随机擦除(RandomErasing)
    """
    ops = []
    if image_size != 32:
        ops.append(transforms.Resize((image_size, image_size)))
    if aug in ("basic", "strong"):
        if image_size == 32:
            ops.append(transforms.RandomCrop(32, padding=4))
        ops.append(transforms.RandomHorizontalFlip())
    if aug == "strong":
        ops.append(transforms.RandAugment(num_ops=2, magnitude=10))
    ops += [transforms.ToTensor(), transforms.Normalize(CIFAR_MEAN, CIFAR_STD)]
    if aug == "strong":
        ops.append(transforms.RandomErasing(p=0.25))  # 作用于张量,须放在 ToTensor 之后
    return transforms.Compose(ops)


def build_eval_transform(image_size: int):
    """验证/测试集:只做 Resize + 归一化,不做随机增强。"""
    ops = []
    if image_size != 32:
        ops.append(transforms.Resize((image_size, image_size)))
    ops += [transforms.ToTensor(), transforms.Normalize(CIFAR_MEAN, CIFAR_STD)]
    return transforms.Compose(ops)


def _file_md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _ensure_extracted(data_root):
    """若数据集尚未解压,则校验本地 tar.gz 的 md5 后解压(全程不联网)。"""
    root = Path(data_root)
    archive = root / "cifar-10-python.tar.gz"
    if (root / "cifar-10-batches-py" / "data_batch_1").is_file():
        return  # 已解压
    if not archive.is_file():
        raise RuntimeError(
            f"在 {root} 下未找到 CIFAR-10 数据。请把手动下载的 "
            f"cifar-10-python.tar.gz 放到该目录后重跑。"
        )
    if _file_md5(archive) != CIFAR_TGZ_MD5:
        raise RuntimeError(f"{archive} 的 md5 与官方值不符,文件可能不完整,请重新下载。")
    print(f"[数据] 首次运行:从 {archive.name} 解压数据集...")
    with tarfile.open(archive) as t:
        try:
            t.extractall(root, filter="data")
        except TypeError:  # Python < 3.12 无 filter 参数
            t.extractall(root)


def _cifar(data_root, train, transform=None):
    """加载数据集(不联网下载)。"""
    _ensure_extracted(data_root)
    try:
        return datasets.CIFAR10(data_root, train=train, transform=transform, download=False)
    except RuntimeError as e:
        raise RuntimeError(
            f"在 {data_root} 下未找到可用的 CIFAR-10 数据。请把手动下载的 "
            f"cifar-10-python.tar.gz 放到该目录后重跑(脚本会自动校验并解压)。"
        ) from e


def get_dataloaders(data_root="./data", image_size=32, aug="basic", batch_size=128,
                    num_workers=2, val_ratio=0.1, seed=42):
    """返回 (train_loader, val_loader, test_loader, class_names)。

    - 从 50k 训练集中按固定种子划分 45k 训练 / 5k 验证,保证各实验划分一致、可公平对比
    - 随机增强只作用于训练子集;验证/测试集统一用 eval 变换
    """
    base = _cifar(data_root, train=True)  # 获取类别名
    train_aug_ds = _cifar(data_root, train=True,
                          transform=build_train_transform(image_size, aug))
    train_eval_ds = _cifar(data_root, train=True,
                           transform=build_eval_transform(image_size))
    test_ds = _cifar(data_root, train=False,
                     transform=build_eval_transform(image_size))

    n_val = int(len(base) * val_ratio)
    perm = torch.randperm(len(base), generator=torch.Generator().manual_seed(seed)).tolist()
    val_idx, train_idx = perm[:n_val], perm[n_val:]
    train_set = Subset(train_aug_ds, train_idx)
    val_set = Subset(train_eval_ds, val_idx)

    common = dict(num_workers=num_workers, pin_memory=True,
                  persistent_workers=num_workers > 0)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, **common)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, **common)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, **common)
    return train_loader, val_loader, test_loader, base.classes
