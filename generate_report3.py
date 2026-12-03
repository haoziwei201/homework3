# -*- coding: utf-8 -*-
"""汇总 cifar10_project 六组实验的产物(log.csv / config.json / test_result.json / 图),
按 generate_report.py(实验二报告)的版式框架,生成作业三实验报告 PDF 草稿。
所有表格数值与图表均由脚本从 outputs/ 实时读取计算,重跑可复现。
评分标准覆盖:代码实现与训练规范(README)、模型原理与实验设置说明、
结果分析与可视化(曲线/混淆矩阵/每类准确率)、误分类分析、Grad-CAM 可解释性、独立思考。"""
import csv
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.pdfmetrics import registerFontFamily
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (CondPageBreak, HRFlowable, Image,
                                KeepTogether, Paragraph,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

HERE = Path(__file__).resolve().parent
PROJ = HERE / "cifar10_project"
OUTS = PROJ / "outputs"
OUT_PDF = HERE / "作业三实验报告.pdf"

if not PROJ.is_dir():
    raise SystemExit(f"未找到实验工程目录:{PROJ}\n请确认本脚本与 cifar10_project/ 位于同一目录。")

# 按文件路径显式加载模型定义,不注入 sys.path:
# - 从任何工作目录运行都能定位模块(不依赖当前目录/搜索路径);
# - 编辑器静态检查也不会再报 models 导入告警。
import importlib.util


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_simple_cnn_mod = _load_module("report_simple_cnn", PROJ / "models" / "simple_cnn.py")
_resnet_mod = _load_module("report_resnet_finetune", PROJ / "models" / "resnet_finetune.py")

# ━━ Color Palette (与实验一/二报告一致) ━━
ACCENT = colors.HexColor('#5a37c4')
TEXT_PRIMARY = colors.HexColor('#191b1c')
TEXT_MUTED = colors.HexColor('#80878c')
BG_SURFACE = colors.HexColor('#dae0e3')
TABLE_HEADER_COLOR = ACCENT
TABLE_ROW_ODD = BG_SURFACE

# ---------------- 字体 ----------------
pdfmetrics.registerFont(TTFont('SimHei', r'C:\Windows\Fonts\simhei.ttf'))
registerFontFamily('SimHei', normal='SimHei', bold='SimHei')

# ======================================================================
# 一、从实验产物实时读取全部数据
# ======================================================================
RUNS = ["simple_cnn_none", "simple_cnn_basic", "simple_cnn_strong",
        "resnet18_scratch_basic", "resnet18_pretrained_basic",
        "resnet18_pretrained_strong"]
LABEL = {"simple_cnn_none": "自建CNN · 无增强", "simple_cnn_basic": "自建CNN · 基础增强",
         "simple_cnn_strong": "自建CNN · 强增强", "resnet18_scratch_basic": "ResNet-18 从零训练",
         "resnet18_pretrained_basic": "ResNet-18 预训练微调",
         "resnet18_pretrained_strong": "ResNet-18 预训练 · 强增强"}

D = {}  # 每组实验:config / log 行 / 测试结果
for run in RUNS:
    d = OUTS / run
    cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
    rows = list(csv.DictReader(open(d / "log.csv", encoding="utf-8")))
    res = json.loads((d / "test_result.json").read_text(encoding="utf-8"))
    D[run] = {"cfg": cfg, "log": rows, "res": res}
print("六组实验数据读取完成")

# 参数量(现场构建模型统计;结构分派与 cifar10_project/models/__init__.py 的 build_model
# 一致:scratch 用 32x32 适配首卷积,pretrained 用 224 标准结构)
PARAMS = {}
_models = {
    "simple_cnn": _simple_cnn_mod.SimpleCNN(num_classes=10),
    "resnet18_scratch": _resnet_mod.resnet18(10, pretrained=False, adapt_small_input=True),
    "resnet18_pretrained": _resnet_mod.resnet18(10, pretrained=True),
}
for _name, _m in _models.items():
    PARAMS[_name] = sum(p.numel() for p in _m.parameters()) / 1e6
print("参数量统计完成")

acc = {r: D[r]["res"]["test_acc"] for r in RUNS}          # 测试准确率
best_run = max(RUNS, key=lambda r: acc[r])
NAMES = D[best_run]["cfg"]["class_names"]
n_err = round(10000 * (1 - acc[best_run]))                # 最优模型测试集错误总数


def log_stat(run):
    rows = D[run]["log"]
    best = max(rows, key=lambda r: float(r["val_acc"]))
    return {"epochs": len(rows), "best_ep": int(best["epoch"]),
            "min": sum(float(r["seconds"]) for r in rows) / 60,
            "tr_end": float(rows[-1]["train_acc"]), "va_end": float(rows[-1]["val_acc"])}


cm_best = D[best_run]["res"]["confusion_matrix"]
pairs = sorted(((cm_best[i][j], NAMES[i], NAMES[j]) for i in range(10) for j in range(10)
                if i != j), reverse=True)
cat_dog = cm_best[3] [5] + cm_best[5][3]                   # cat→dog + dog→cat
pc_best = D[best_run]["res"]["per_class_acc"]
pc_cnn = D["simple_cnn_basic"]["res"]["per_class_acc"]
delta_pc = sorted(((pc_best[c] - pc_cnn[c], c) for c in NAMES))
print("统计量计算完成")

# ======================================================================
# 二、图表(保存到内存缓冲, 直接嵌入 PDF)
# ======================================================================
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

fig_bufs = {}


def save_fig(fig, name):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    fig_bufs[name] = buf


# 图1 六组实验测试准确率对比
fig, ax = plt.subplots(figsize=(6.6, 3.0))
xs = range(len(RUNS))
cols = ['#80878c'] * 3 + ['#5a37c4'] * 3
bars = ax.bar(xs, [acc[r] * 100 for r in RUNS], 0.62, color=cols)
for b, r in zip(bars, RUNS):
    ax.annotate(f"{acc[r]*100:.2f}", (b.get_x() + b.get_width() / 2, b.get_height()),
                textcoords="offset points", xytext=(0, 3), ha="center", fontsize=8)
ax.set_xticks(list(xs))
ax.set_xticklabels([LABEL[r] for r in RUNS], rotation=18, ha="right", fontsize=7.2)
ax.set_ylim(80, 100)
ax.set_ylabel("测试集准确率 (%)")
ax.set_title("六组实验测试集准确率对比(灰:自建CNN / 紫:ResNet-18)", fontsize=9)
ax.grid(alpha=0.3, axis="y")
save_fig(fig, "fig_main")

# 图2 基线 simple_cnn_basic 训练曲线(loss / accuracy)
rows = D["simple_cnn_basic"]["log"]
eps = [int(r["epoch"]) for r in rows]
fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.7))
for ax_, key, title in ((axes[0], "loss", "Loss"), (axes[1], "acc", "Accuracy")):
    ax_.plot(eps, [float(r[f"train_{key}"]) for r in rows], label="train")
    ax_.plot(eps, [float(r[f"val_{key}"]) for r in rows], label="val")
    ax_.set_xlabel("epoch")
    ax_.set_title(title, fontsize=9)
    ax_.legend(fontsize=8)
    ax_.grid(alpha=0.3)
fig.suptitle("自建CNN(基础增强)训练过程曲线", fontsize=9.5)
fig.tight_layout()
save_fig(fig, "fig_curves")

# 图3 左:增强消融(自建CNN) / 右:ResNet 三种用法 —— 验证准确率曲线
fig, (axL, axR) = plt.subplots(1, 2, figsize=(7.6, 2.8))
for run, lab in [("simple_cnn_none", "无增强"), ("simple_cnn_basic", "基础增强"),
                 ("simple_cnn_strong", "强增强")]:
    rows = D[run]["log"]
    axL.plot([int(r["epoch"]) for r in rows], [float(r["val_acc"]) for r in rows], label=lab)
axL.set_xlabel("epoch")
axL.set_ylabel("验证准确率")
axL.set_title("自建CNN:数据增强消融", fontsize=9)
axL.legend(fontsize=8)
axL.grid(alpha=0.3)
for run, lab in [("resnet18_scratch_basic", "从零训练"), ("resnet18_pretrained_basic", "预训练微调"),
                 ("resnet18_pretrained_strong", "预训练 · 强增强")]:
    rows = D[run]["log"]
    axR.plot([int(r["epoch"]) for r in rows], [float(r["val_acc"]) for r in rows], label=lab)
axR.set_xlabel("epoch")
axR.set_title("ResNet-18:预训练 vs 从零(前5轮放大见文中数值)", fontsize=9)
axR.legend(fontsize=8, loc="lower right")
axR.grid(alpha=0.3)
fig.tight_layout()
save_fig(fig, "fig_ablation")

# 图4 最优模型混淆矩阵
import numpy as np  # noqa: E402
cm_np = np.array(cm_best)
fig, ax = plt.subplots(figsize=(5.4, 4.6))
im = ax.imshow(cm_np, cmap="Blues")
ax.set_xticks(range(10), NAMES, rotation=45, ha="right", fontsize=8)
ax.set_yticks(range(10), NAMES, fontsize=8)
for i in range(10):
    for j in range(10):
        ax.text(j, i, cm_np[i, j], ha="center", va="center", fontsize=6.5,
                color="white" if cm_np[i, j] > cm_np.max() / 2 else "black")
ax.set_xlabel("预测类别")
ax.set_ylabel("真实类别")
ax.set_title(f"混淆矩阵({LABEL[best_run]},测试集)", fontsize=9.5)
fig.colorbar(im, shrink=0.85)
fig.tight_layout()
save_fig(fig, "fig_cm")

# 图5 每类准确率:自建CNN基线 vs 最优模型
fig, ax = plt.subplots(figsize=(7.4, 2.9))
xs = range(10)
w = 0.38
b1 = ax.bar([x - w / 2 for x in xs], [pc_cnn[c] * 100 for c in NAMES], w,
            color='#80878c', label="自建CNN · 基础增强")
b2 = ax.bar([x + w / 2 for x in xs], [pc_best[c] * 100 for c in NAMES], w,
            color='#5a37c4', label=LABEL[best_run])
for bars in (b1, b2):
    for b in bars:
        ax.annotate(f"{b.get_height():.1f}", (b.get_x() + b.get_width() / 2, b.get_height()),
                    textcoords="offset points", xytext=(0, 2), ha="center", fontsize=6.5)
ax.set_xticks(list(xs))
ax.set_xticklabels(NAMES, fontsize=8)
ax.set_ylim(60, 102)
ax.set_ylabel("每类准确率 (%)")
ax.set_title("每类准确率对比:预训练微调带来的提升分布", fontsize=9)
ax.legend(fontsize=8)
ax.grid(alpha=0.3, axis="y")
save_fig(fig, "fig_perclass")
print("图表完成")

# ======================================================================
# 三、版式(与实验一/二报告模板一致)
# ======================================================================
MARGIN = 1.7 * cm
PAGE_W, PAGE_H = A4
AVAIL_W = PAGE_W - 2 * MARGIN

S_TITLE = ParagraphStyle('T', fontName='SimHei', fontSize=13.5, leading=18,
                         alignment=TA_CENTER, textColor=TEXT_PRIMARY, spaceAfter=1.5)
S_META = ParagraphStyle('M', fontName='SimHei', fontSize=8.5, leading=12,
                        alignment=TA_CENTER, textColor=TEXT_MUTED)
S_H1 = ParagraphStyle('H1', fontName='SimHei', fontSize=11, leading=14,
                      textColor=TEXT_PRIMARY, spaceBefore=3, spaceAfter=2)
S_BODY = ParagraphStyle('B', fontName='SimHei', fontSize=9.0, leading=12.3,
                        alignment=TA_LEFT, wordWrap='CJK', firstLineIndent=18,
                        textColor=TEXT_PRIMARY, spaceAfter=1.5)
S_BODY_NI = ParagraphStyle('BNI', parent=S_BODY, firstLineIndent=0)
S_CAP = ParagraphStyle('C', fontName='SimHei', fontSize=8, leading=10.5,
                       alignment=TA_CENTER, textColor=TEXT_MUTED, spaceBefore=1.5)
S_TH = ParagraphStyle('TH', fontName='SimHei', fontSize=8.4, leading=11,
                      alignment=TA_CENTER, textColor=colors.white)
S_TD = ParagraphStyle('TD', fontName='SimHei', fontSize=8.4, leading=11,
                      alignment=TA_CENTER, textColor=TEXT_PRIMARY)
S_CODE = ParagraphStyle('CODE', fontName='SimHei', fontSize=7.6, leading=10.4,
                        alignment=TA_LEFT, textColor=TEXT_PRIMARY)

story = []


def h1(num, text):
    avail_h = PAGE_H - 1.5 * cm - 1.35 * cm
    story.append(CondPageBreak(avail_h * 0.12))
    p = Paragraph(f'<b>{num}  {text}</b>', S_H1)
    rule = HRFlowable(width='100%', thickness=1, color=ACCENT, spaceBefore=0, spaceAfter=2.5)
    story.append(KeepTogether([p, rule]))


def body(text, indent=True):
    story.append(Paragraph(text, S_BODY if indent else S_BODY_NI))


def img_flow(buf, max_w, max_h=None):
    im = PILImage.open(buf)
    ow, oh = im.size
    r = min(max_w / ow, (max_h or 1e9) / oh, 1.0)
    buf.seek(0)
    return Image(buf, width=ow * r, height=oh * r)


def img_file(path, max_w, max_h=None):
    return img_flow(io.BytesIO(Path(path).read_bytes()), max_w, max_h)


def fig_block(name, caption, max_w, max_h=None):
    story.append(KeepTogether([img_flow(fig_bufs[name], max_w, max_h),
                               Paragraph(caption, S_CAP), Spacer(1, 3)]))


def make_table(header, rows, ratios, caption=None):
    widths = [r * AVAIL_W * 0.96 for r in ratios]
    data = [[Paragraph(f'<b>{h}</b>', S_TH) for h in header]]
    for row in rows:
        data.append([Paragraph(str(c), S_TD) for c in row])
    t = Table(data, colWidths=widths, hAlign='CENTER')
    style = [('BACKGROUND', (0, 0), (-1, 0), TABLE_HEADER_COLOR),
             ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
             ('GRID', (0, 0), (-1, -1), 0.4, TEXT_MUTED),
             ('TOPPADDING', (0, 0), (-1, -1), 1.5),
             ('BOTTOMPADDING', (0, 0), (-1, -1), 1.5),
             ('LEFTPADDING', (0, 0), (-1, -1), 4),
             ('RIGHTPADDING', (0, 0), (-1, -1), 4)]
    for i in range(1, len(data)):
        style.append(('BACKGROUND', (0, i), (-1, i),
                      colors.white if i % 2 == 1 else TABLE_ROW_ODD))
    t.setStyle(TableStyle(style))
    inner = [t]
    if caption:
        inner += [Paragraph(caption, S_CAP)]
    return [Spacer(1, 1.5), KeepTogether(inner), Spacer(1, 2.5)]


def code_block(lines, caption=None):
    data = [[Paragraph(ln.replace(' ', '&nbsp;'), S_CODE)] for ln in lines]
    t = Table(data, colWidths=[AVAIL_W * 0.96], hAlign='CENTER')
    t.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, -1), BG_SURFACE),
                           ('LEFTPADDING', (0, 0), (-1, -1), 8),
                           ('RIGHTPADDING', (0, 0), (-1, -1), 6),
                           ('TOPPADDING', (0, 0), (-1, -1), 1.2),
                           ('BOTTOMPADDING', (0, 0), (-1, -1), 1.2)]))
    out = [Spacer(1, 1.5), t]
    if caption:
        out += [Paragraph(caption, S_CAP)]
    out += [Spacer(1, 2.5)]
    return out


def header_footer(canv, doc):
    canv.saveState()
    canv.setFont('SimHei', 7.5)
    canv.setFillColor(TEXT_MUTED)
    canv.drawString(MARGIN, PAGE_H - 1.05 * cm, '当代人工智能 · 作业三实验报告')
    canv.setStrokeColor(ACCENT)
    canv.setLineWidth(1.2)
    canv.line(MARGIN, PAGE_H - 1.18 * cm, PAGE_W - MARGIN, PAGE_H - 1.18 * cm)
    canv.setFont('SimHei', 7.5)
    canv.drawRightString(PAGE_W - MARGIN, 0.85 * cm, f'第 {doc.page} 页')
    canv.restoreState()


pct = lambda v: f"{v*100:.2f}%"

# ================= 标题块 =================
story.append(Paragraph('<b>实验报告:图像分类模型的设计与实现</b>', S_TITLE))
story.append(Spacer(1, 2))
story.append(Paragraph('实现内容： github仓库：', S_META))
story.append(HRFlowable(width='100%', thickness=1.3, color=ACCENT, spaceBefore=4, spaceAfter=2))

# ================= 1 实验设置 =================
h1('1', '实验设置与数据集处理')
body('实验数据集 CIFAR-10 含 60,000 张 32x32 彩色图(共 10 类,每类 6,000 张),官方划分情况为 50,000 训练 / 10,000 测试。'
     '本实验将 50,000 训练集按固定种子(seed=42)划分为 <b>45,000 训练 / 5,000 验证</b>,训练集用于更新参数,'
     '验证集用于早停与模型选择,测试集仅在每组实验训练完成后评估一次,全程不参与调参。'
     '在本实验中,所有的实验使用完全相同的数据集划分,保证组间可比。')
body('预处理:ToTensor 将像素缩放到 [0,1] 后,所有数据集按训练集三通道真实统计量归一化'
     '(mean=0.4914/0.4822/0.4465,std=0.2470/0.2435/0.2616),没有采用实验 PDF 示例中的通用 (0.5,0.5,0.5),新的归一化更贴合真实数据分布。'
     '数据增强仅作用于训练子集,验证/测试一律使用无随机的确定变换。三档数据增强策略见表 1。'
     '工程上,训练脚本每轮将模型与优化器状态原子化写入 checkpoint,进程意外中断后重跑同一命令可从断点续训,'
     '保证长实验可增量恢复;全部超参写入 config.json,结果可复现。')
story.extend(make_table(
    ['档位', '组成(按作用顺序)', '说明'],
    [['无', '无', '消融对照组,衡量增强本身的收益'],
     ['基础', 'RandomCrop(32, padding=4) + RandomHorizontalFlip(p=0.5)', 'CIFAR-10 最常用的标准增强'],
     ['强', 'basic + RandAugment(2,10) + RandomErasing(p=0.25)', 'RandAugment 作用于图像,放在 ToTensor 之前;随机擦除 RandomErasing 作用于张量,放在 ToTensor 之后']],
    [0.12, 0.46, 0.42],
    '表 1　三档数据增强策略'))

# ================= 2 模型设计 =================
h1('2', '模型设计')
body(f'模型上,我们按照实验要求自设 CNN 模型,采用一个输入为 32×32 的小型 VGG 风格 CNN:分三个阶段,每阶段用两层 3×3 卷积 + BN + ReLU 提取特征,再用 2×2 最大池化把空间尺寸从 32 降到 16、8、4;最后用全局平均池化把 4×4 特征压成向量,经过 Dropout(0.5) 后接全连接层分类。BN 负责让训练更稳更快,Dropout 负责防止全连接层过拟合。'
     f'共 {PARAMS["simple_cnn"]:.2f}M 参数,结构如下:')
story.extend(code_block([
    "self.features = nn.Sequential(",
    "    ConvBlock(3, 64),   ConvBlock(64, 64),   nn.MaxPool2d(2),   # 32→16",
    "    ConvBlock(64, 128), ConvBlock(128, 128), nn.MaxPool2d(2),   # 16→8",
    "    ConvBlock(128, 256), ConvBlock(256, 256), nn.MaxPool2d(2),  # 8→4",
    ")",
    "self.classifier = nn.Sequential(nn.Dropout(0.5), nn.Linear(256, 10))",
    "# ConvBlock = 3x3 卷积(bias=False) + BatchNorm2d + ReLU;末端 GAP 后进分类头"],
    '摘录 1　SimpleCNN 结构定义(models/simple_cnn.py)'))
body(f'实验采用<b>ResNet-18</b>残差网络,其把每两层卷积组成一个"残差块",块的输入经恒等捷径直接跨块相加,'
     f'梯度可沿捷径无损直达浅层,缓解了深层网络的退化问题——使 {PARAMS["resnet18_scratch"]:.2f}M '
     f'参数的网络也能稳定训练。本实验以两种方式使用这种残差网络:'
     f'(1) <b>从零训练</b>(架构对比):改网络去适应小图——保持 32x32 输入,把 7x7/stride-2 首卷积换成 '
     f'3x3/stride-1 并去掉 maxpool;若沿用标准下采样,进入第一个残差阶段前特征图就只剩 8x8,'
     f'空间细节流失过快。(2) <b>ImageNet 预训练微调</b>(迁移学习):改图去适应网络——输入上采样到 '
     f'224x224、保留标准结构,与预训练时的物体尺度保持一致以便复用全部卷积权重,换成 10 类分类头后'
     f'整体微调。两条路线的分类头都随机重新初始化,类别判定从零学起。')
# ================= 3 训练与优化策略 =================
h1('3', '训练与优化策略')
body('实验训练框架:SGD(momentum=0.9)+ cosine 学习率退火 + label smoothing 0.1(抑制过度自信、'
     '改善校准),CUDA 上启用 AMP 混合精度提效;按验证准确率早停(patience=10)并保存最优 checkpoint。'
     '各模型默认超参见表 2(参数均可用命令行覆盖)。所有实验除模型和增强方式两个研究变量外,'
     '其余设置完全一致,保证变量可控,形成对比实验。')
body('表 2 的超参按"初始权重里有没有知识"分为两套。从零训练的两个模型采用 CIFAR 系列工作'
     '长期验证的标准配方(大学习率 0.05、强正则 5e-4、60 轮),因为随机初始化的权重不含任何'
     '视觉先验,所有特征都要从零学起,需要大步长探索、强正则防过拟合、充足轮数供特征生长。'
     '预训练微调组则整体缩小:学习率 0.01、weight decay 1e-4、15 轮——因为 ImageNet 预训练权重'
     '已是学好的成品,微调只需小步精修新接的 10 类分类头,大步长会把已学特征冲毁,强正则会破坏'
     '本就泛化良好的权重,且 15 轮内即收敛,多训只是浪费算力。两套配方内部各自完全一致,'
     '因此同组内的增强消融是严格受控对比。')
story.extend(make_table(
    ['模型', '输入尺寸', '轮数上限', '学习率', 'weight decay', 'batch'],
    [['自建 CNN / ResNet-18 从零', '32x32', '60', '0.05', '5e-4', '128'],
     ['ResNet-18 预训练微调', '224x224', '15', '0.01', '1e-4', '128']],
    [0.34, 0.14, 0.14, 0.12, 0.14, 0.12],
    '表 2　各模型默认超参(优化器/退火/早停设置两组一致)'))

# ================= 4 实验结果与对比分析 =================
h1('4', '实验结果与对比分析')
body('六组实验的结果汇总于表 3 与图 1。最优配置为 <b>ResNet-18 预训练微调 + 强增强'
     f'(测试集准确率 {pct(acc[best_run])})</b>;自建 CNN 基线+基础增强为 {pct(acc["simple_cnn_basic"])}。'
     '接下来从以下三个维度展开分析。')
main_rows = []
for r in RUNS:
    s = log_stat(r)
    model = "自建 CNN" if r.startswith("simple") else "ResNet-18"
    aug = {"none": "无", "basic": "基础", "strong": "强"}[r.rsplit("_", 1)[-1]]
    if r.startswith("resnet18_pretrained"):
        model += "(预训练, 224)"
    elif r.startswith("resnet18"):
        model += "(从零, 32)"
    main_rows.append([model, aug,
                      f"{PARAMS['simple_cnn' if r.startswith('simple') else ('resnet18_pretrained' if 'pretrained' in r else 'resnet18_scratch')]:.2f}M",
                      s["epochs"], s["best_ep"], pct(D[r]["res"]["best_val_acc"]),
                      f"{s['tr_end']:.2%}",
                      f'<b>{pct(acc[r])}</b>', f"{s['min']:.0f}分"])
story.extend(make_table(
    ['模型', '增强', '参数量', '实跑轮数', '最佳轮', '最佳验证acc', '末轮train acc', '测试acc', '训练时长'],
    main_rows,
    [0.21, 0.08, 0.10, 0.11, 0.09, 0.13, 0.13, 0.12, 0.10],
    '表 3　六组实验主结果(实跑轮数<上限即触发早停;测试acc加粗)'))
fig_block("fig_main", '图 1　六组实验测试集准确率对比', 11.5 * cm, 6.2 * cm)

body(f'<b>(a) 数据增强消融</b>(自建 CNN 三档):无增强到基础增强提升 '
     f'<b>{(acc["simple_cnn_basic"]-acc["simple_cnn_none"])*100:+.2f} 个百分点</b>,'
     f'基础增强到强增强再 +{(acc["simple_cnn_strong"]-acc["simple_cnn_basic"])*100:.2f} 个百分点,收益递减。'
     f'关于过拟合诊断(见表 3 末轮 train acc 列,曲线见图 2 和图 3 左图)的情况,无增强组训练准确率自第 37 轮起保持 100%(表 3 中为 100.00%)而验证仅 {pct(D["simple_cnn_none"]["res"]["best_val_acc"])},'
     f'是典型的记忆式过拟合;强增强组反而出现训练准确率({log_stat("simple_cnn_strong")["tr_end"]:.1%})'
     f'低于验证准确率的现象——RandAugment 与随机擦除让每轮训练视图比干净验证集更难分类,'
     f'这不是欠拟合,而是强正则下模型仍持续吸收有效信号(最佳轮出现在第 60 轮,尚未饱和,随着训练轮次的增加,效果可能还会更好)。')
fig_block("fig_curves", '图 2　自建 CNN(基础增强)的 loss / accuracy 训练曲线', 13.2 * cm, 5.2 * cm)
body(f'<b>(b) 架构对比</b>:ResNet-18 从零训练({pct(acc["resnet18_scratch_basic"])})反而低于 '
     f'自建 CNN({pct(acc["simple_cnn_basic"])}),差 '
     f'{(acc["simple_cnn_basic"]-acc["resnet18_scratch_basic"])*100:.1f} 个百分点。'
     f'ResNet-18 从零训练的模型 26 轮即早停(最佳第 16 轮)且训练准确率仅 {log_stat("resnet18_scratch_basic")["tr_end"]:.1%}:'
     f'11M 参数的残差网络在 45k 张 32x32 图上收敛明显更慢,60 轮预算内远未到容量上限。'
     f'原因有两条。'
     f'其一,学习率对深层网络相对过大。从零训练的两个模型共用同一学习率 0.05,这对 '
     f'1.15M 参数的自建 CNN 是合适的;但 ResNet-18 有 11M 参数、结构更深,训练后期需要'
     f'更小的步长才能把权重进一步打磨到位,0.05 就显得过大。后果直接体现在验证曲线上（图3右图）:自 '
     f'第 16 轮起,从零 ResNet 的验证准确率在 85~88% 之间来回波动,连续 10 轮无法突破'
     f'第 16 轮的水平,而同配方的自建 CNN 同期已稳定在 92% 左右。这说明它不是学不会,'
     f'而是已接近当前配方能达到的最优却停不稳。'
     f'其二,小数据与低分辨率喂不饱大容量。CIFAR-10 每类仅约 4,500 张训练图,且 32x32 '
     f'输入经 ResNet 的多级下采样后,末端特征图只剩 1x1,可利用的空间细节有限,11M 参数'
     f'的网络在这种输入下需要更多、更详细的训练数据才能学到同等质量的特征,而在本实验中,模型在后面的几轮无法获取更多的有效信息,出现了上文所说的停不稳的情况。')

body(f'<b>(c) 迁移学习</b>:同一个 ResNet-18,加载 ImageNet 预训练权重微调后达 '
     f'{pct(acc["resnet18_pretrained_basic"])}/{pct(acc["resnet18_pretrained_strong"])},'
     f'比从零训练高出约 {(acc["resnet18_pretrained_strong"]-acc["resnet18_scratch_basic"])*100:.1f} 个百分点,'
     f'且 15 轮内即收敛(见图 3 右图)。'
     f'尽管 32x32 上采样到 224 并不增加真实信息,ImageNet 学到的边缘/纹理/部件级特征仍显著优于随机初始化,'
     f'验证了迁移学习对小数据集任务的巨大价值。强增强组最佳轮恰为最后一轮(15),提示继续增加轮数还可能有提升空间。')
fig_block("fig_ablation", '图 3　验证准确率曲线:左为增强消融,右为 ResNet-18 三种用法', 13.2 * cm, 5.4 * cm)

# ================= 5 误差分析 =================
h1('5', '误差分析:混淆矩阵、每类准确率与误分类样本')
body(f'最优模型({LABEL[best_run]})在测试集上共错 {n_err} 张。图 4 给出混淆矩阵,'
     f'表 4 列出错误最多的混淆对:cat 与 dog 双向互混共 {cat_dog} 张,约占全部错误的 {cat_dog/n_err*100:.0f}%,'
     f'其次 truck/automobile 互混 {cm_best[9][1]+cm_best[1][9]} 张、airplane→ship {cm_best[0][8]} 张。'
     f'这些均为语义近邻类的情况,错误呈高度结构化分布'
     f'而非随机噪声,模型失误集中在类别的边界上。')
fig_block("fig_cm", '图 4　最优模型混淆矩阵(对角线为主,cat 行/列的泄漏最明显)', 8.4 * cm, 7.6 * cm)
story.extend(make_table(
    ['混淆对(真实→预测)', '错分数', '占全部错误'],
    [[f'{t} → {p}', n, f"{n/n_err*100:.1f}%"] for n, t, p in pairs[:6]],
    [0.44, 0.26, 0.30],
    '表 4　错误最多的混淆对(前 6)'))
body(f'每类准确率(图 5):最优模型最弱的 cat({pc_best["cat"]:.1%})与 dog({pc_best["dog"]:.1%})'
     f'恰是混淆最集中的两类,准确率也是最低的,最强的 ship/frog 达 {pc_best["frog"]:.1%};'
     f'与自建 CNN 基线相比,提升最大的是 {delta_pc[-1][1]}({delta_pc[-1][0]*100:+.1f} 个百分点),'
     f'最小的是 {delta_pc[0][1]}({delta_pc[0][0]*100:+.1f}),这说明预训练特征对细粒度区分(动物类)帮助最大,'
     f'而对结构差异本就明显的类(ship/frog 已接近上限)提升有限。')
fig_block("fig_perclass", '图 5　每类准确率对比(灰:自建 CNN 基线;紫:最优模型)', 13.2 * cm, 5.6 * cm)
body('误分类样本(图 6)肉眼核验:绝大多数错误样本本身就是低分辨率下的歧义图——猫狗姿势多变且常被遮挡、'
     '部分车辆类样本视角极端甚至人眼也难以判别。这说明模型错误与人类感知瓶颈高度一致,'
     '并非低级失误;进一步提升的空间主要在语义细粒度区分,而非基础特征提取。')
story.append(KeepTogether([
    img_file(OUTS / best_run / "misclassified.png", 12.6 * cm, 15.6 * cm),
    Paragraph('图 6　最优模型的 25 张误分类样本(pred 为预测,true 为真实)', S_CAP),
    Spacer(1, 3)]))

# ================= 6 可解释性分析 =================
h1('6', '可解释性分析:Grad-CAM')
body('Grad-CAM 对最后卷积层的特征图按"类别得分对特征的梯度全局平均"加权求和并 ReLU,'
     '得到模型判定该类时依赖的空间区域。图 7 为最优模型在测试集前 8 张图上的热力图:'
     '无论预测对错,高亮区域均稳定落在物体主体上(猫的脸与躯干、船体中部的上层建筑),'
     '而非背景或角落,说明模型确实以目标物体本身为依据做决策,与人类判别区域一致。'
     '对比同批样本下自建 CNN 的 Grad-CAM(图 8):'
     '其热力虽覆盖主体但更弥散、边界更模糊,印证了预训练特征更聚焦、判别性更强——'
     '可解释性分析从定性角度再次支持了第 4 节的结论。')
story.append(KeepTogether([
    img_file(OUTS / best_run / "gradcam.png", 14.5 * cm, 4.6 * cm),
    Paragraph('图 7　最优模型的 Grad-CAM 热力图:上排原图与预测(对=预测正确),下排叠加的关注区域', S_CAP),
    Spacer(1, 3)]))
story.append(KeepTogether([
    img_file(OUTS / "simple_cnn_basic" / "gradcam.png", 14.5 * cm, 4.6 * cm),
    Paragraph('图 8　自建 CNN(基础增强)的 Grad-CAM(与图 7 同批样本):热力覆盖主体但更弥散、边界更模糊', S_CAP),
    Spacer(1, 3)]))

# ================= 7 总结与独立思考 =================
h1('7', '总结与独立思考')
body('关于实验,有四点核心认识。其一,数据增强是最便宜的准确率提升手段:标准增强即换来 '
     f'{(acc["simple_cnn_basic"]-acc["simple_cnn_none"])*100:.1f} 个百分点,但收益递减,'
     '更强的增强需要配合更长训练才能兑现。其二,迁移学习收益很大:同一 ResNet-18,预训练微调比从零训练高约 '
     f'{(acc["resnet18_pretrained_strong"]-acc["resnet18_scratch_basic"])*100:.1f} 个百分点——'
     'ImageNet 特征几乎是小数据任务的"免费午餐"。其三,容量要与数据和训练时长匹配:'
     '11M 参数的 ResNet-18 从零训练在 45k 样本、60 轮预算内不敌 1.15M 的自建 CNN,'
     '早停时的低训练准确率表明它是"没学完"而非"学不动"。其四,错误高度结构化:'
     'cat、dog 一对混淆即占约四分之一错误,且误样本多为人眼歧义图,说明瓶颈在语义细粒度而非特征提取。')
body('而对于本实验,仍有改进方向:最优模型第 15 轮仍在提升,可加大预训练微调轮数与更强的增强组合;'
     '引入 mixup/cutmix 等样本级混合增强;针对易混类使用类别加权损失或更高输入分辨率;'
     '可解释性方面可将 Grad-CAM 系统化到全部错误样本,检验是否存在依赖背景的捷径学习。', indent=False)

# ---------------- 构建 ----------------
doc = SimpleDocTemplate(str(OUT_PDF), pagesize=A4,
                        leftMargin=MARGIN, rightMargin=MARGIN,
                        topMargin=1.5 * cm, bottomMargin=1.35 * cm,
                        title='作业三实验报告:CIFAR-10 图像分类模型的设计与实现',
                        author='Z.ai', creator='Z.ai',
                        subject='当代人工智能 作业三 图像分类')
doc.build(story, onFirstPage=header_footer, onLaterPages=header_footer)
print('PDF 生成完成:', OUT_PDF)

from pypdf import PdfReader
print('页数:', len(PdfReader(str(OUT_PDF)).pages))
