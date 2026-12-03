# CIFAR-10 图像分类实验

当代人工智能作业三:图像分类模型的设计与实现。

自建 CNN 基线 + ResNet-18(从零训练 / ImageNet 预训练微调)对比,含数据增强消融、
混淆矩阵、误分类分析与 Grad-CAM 可解释性分析。

## 1. 环境准备

- Python 3.10+,NVIDIA GPU + CUDA 版 PyTorch
- GPU 版 PyTorch 单独安装(不要直接 `pip install torch`,那是 CPU 版):

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

- 其余依赖:

```bash
pip install -r requirements.txt
```

- 验证 GPU 可用:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
# 期望输出类似:2.11.0+cu128 True
```

本实验实际运行环境(供参考):Windows 11 + Python 3.11.9 + PyTorch 2.11.0+cu128
+ torchvision 0.26.0,单张 NVIDIA GeForce RTX 4060 Laptop GPU(8GB 显存)。
六组实验(训练 + 测试集评估 + 全部图表生成)在该环境下总耗时约 2.5 小时,
其中 32x32 输入的各组约 5~11 分钟/组,224x224 的预训练微调组约 14~103 分钟/组。

## 2. 数据集(手动下载,脚本不联网下载数据)

把手动下载的 `cifar-10-python.tar.gz` 放到 `cifar10_project/data/` 目录下即可,
首次运行时脚本会自动解压并校验完整性(无需手动解压)。

注意:与数据集无关,首次训练 `resnet18_pretrained` 时会自动下载 ImageNet 预训练权重
(约 45MB,来自 torchvision 官方源),之后缓存本地。

## 3. 复现实验

所有命令在项目目录(`cifar10_project/`)下执行,建议用 cmd 或 PowerShell。

### 3.0 一键跑全部实验(推荐)

```bash
python run_experiments.py
```

按"先核心后消融"的顺序自动完成六组实验的训练 → 测试集评估 → 可视化,并实时写日志到
`outputs/run_all.log`。

**断点重跑(重要)**:脚本支持两级断点,进程因断电、误关窗口等原因中断后,
**重新运行同一条命令即可自动接着跑,不会丢失已有进度**:

- 实验级:已完成的实验(存在 `last.pth`)自动跳过;
- 轮次级:被中断的实验根据 `checkpoint.pth`(每轮结束原子化保存模型/优化器/调度器等
  全部状态)从断点的下一轮继续训练,已训练的轮数与最佳权重不会作废。

### 3.1 训练(六组对比实验,对应报告中的对比/消融表)

| # | 实验 | 命令 | 说明 |
|---|------|------|------|
| 1 | 自建 CNN · 无增强 | `python train.py --model simple_cnn --aug none` | 增强消融对照组 |
| 2 | 自建 CNN · 基础增强 | `python train.py --model simple_cnn --aug basic` | 主基线(基础要求) |
| 3 | 自建 CNN · 强增强 | `python train.py --model simple_cnn --aug strong` | 增强消融 |
| 4 | ResNet-18 从零训练 | `python train.py --model resnet18_scratch --aug basic` | 架构对比 |
| 5 | ResNet-18 预训练微调 | `python train.py --model resnet18_pretrained --aug basic` | 性能主力 |
| 6 | ResNet-18 预训练 · 强增强 | `python train.py --model resnet18_pretrained --aug strong` | 消融 |

说明:
- 训练/验证集 = 45k/5k,固定种子 42,各实验划分完全一致,可公平对比
- 训练过程含 AMP 混合精度、cosine 学习率调度、label smoothing 0.1、早停(patience=10)
- 超参均有命令行开关可覆盖,如 `--epochs 30 --lr 0.02`

### 3.2 测试集评估(混淆矩阵 + 每类准确率)

```bash
python evaluate.py --run outputs/simple_cnn_basic
```

### 3.3 可视化(训练曲线 + 误分类样本 + Grad-CAM)

```bash
python visualize.py --run outputs/simple_cnn_basic
python visualize.py --run outputs/resnet18_pretrained_basic --gradcam   # Grad-CAM 建议用预训练模型
```

## 4. 产物说明

每个实验的结果在 `outputs/<模型>_<增强>/` 下:

| 文件 | 内容 |
|------|------|
| `log.csv` | 逐轮 train/val 的 loss 与准确率(画训练曲线用) |
| `best.pth` / `last.pth` | 最优(按验证准确率)/ 最后一轮的模型权重 |
| `config.json` | 本次实验全部超参(保证可复现) |
| `checkpoint.pth` | 续训用中间状态(仅训练中途被中断时存在,正常完成会自动删除) |
| `confusion_matrix.png` | 测试集混淆矩阵 |
| `per_class_accuracy.png` | 测试集每类准确率 |
| `test_result.json` | 测试集总体/每类准确率、混淆矩阵原始数据 |
| `curves.png` | loss / accuracy 训练曲线 |
| `misclassified.png` | 25 张误分类样本(含预测与真实标签) |
| `gradcam.png` | Grad-CAM 关注区域热力图 |

## 5. 目录结构

```
cifar10_project/
├── data.py                # 数据下载、划分与增强策略
├── models/
│   ├── simple_cnn.py      # 自设计 VGG 风格 CNN(含 BN + Dropout)
│   └── resnet_finetune.py # ResNet-18(预训练微调 / 从零训练)
├── train.py               # 训练入口(自动断点续训)
├── evaluate.py            # 测试集评估(混淆矩阵、每类准确率)
├── visualize.py           # 曲线 / 误分类样本 / Grad-CAM
├── run_experiments.py     # 一键跑全部实验(支持断点重跑)
├── requirements.txt
└── outputs/               # 实验产物(运行后生成)
```

## 6. 常见问题

- **显存不足(OOM)**:`--batch-size 64` 减半;预训练模型在 224 分辨率下显存占用约 4-5GB
- **首次运行较慢**:需下载 CIFAR-10 与 ImageNet 预训练权重,之后会缓存
- **Windows 下 DataLoader 报错**:确认用 `python train.py` 直接运行(脚本已做多进程保护)
- **结果不可复现检查**:确认每次实验都用默认 `--seed 42`
