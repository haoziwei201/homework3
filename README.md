# 当代人工智能作业三:CIFAR-10 图像分类模型的设计与实现

自建 CNN 基线 + ResNet-18(从零训练 / ImageNet 预训练微调)对比实验,含数据增强消融、
混淆矩阵与误分类分析、Grad-CAM 可解释性分析。最优配置(ResNet-18 预训练微调 + 强增强)
在测试集上达到 **96.46%** 准确率。

## 目录结构

| 路径 | 内容 |
|------|------|
| `作业三实验报告.pdf` | 实验报告(最终交付) |
| `cifar10_project/` | 全部实验代码,运行说明见 [cifar10_project/README.md](cifar10_project/README.md) |
| `cifar10_project/outputs/` | 六组实验产物:逐轮日志(log.csv)、超参快照(config.json)、测试集指标(test_result.json)、混淆矩阵/训练曲线/每类准确率/误分类样本/Grad-CAM 图表 |
| `generate_report3.py` | 报告 PDF 生成脚本:从 `outputs/` 实时读取数据生成上述报告,重跑可复现 |
| `作业三内容整理.md` | 作业要求整理笔记 |

注:数据集与模型权重未入库(`.gitignore` 排除),放置/下载方法与单组实验命令见
cifar10_project/README.md。

## 快速开始

```bash
# 1) 安装 GPU 版 PyTorch(务必用官方 CUDA 源,直接 pip install torch 是 CPU 版)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r cifar10_project/requirements.txt

# 2) 把手动下载的 cifar-10-python.tar.gz 放入 cifar10_project/data/

# 3) 一键复现六组实验(自动完成训练、测试集评估与全部图表)
cd cifar10_project
python run_experiments.py     # 中断后重跑同一命令即可断点续训
```

## 实验结果总览

| 实验 | 测试集准确率 |
|------|:---:|
| 自建 CNN · 无增强 | 87.31% |
| 自建 CNN · 基础增强 | 91.80% |
| 自建 CNN · 强增强 | 92.52% |
| ResNet-18 从零训练 | 87.56% |
| ResNet-18 预训练微调 | 96.34% |
| ResNet-18 预训练 · 强增强 | **96.46%** |

完整分析(增强消融、架构对比、迁移学习、误差结构、Grad-CAM)见实验报告 PDF。
