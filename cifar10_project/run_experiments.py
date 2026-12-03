"""一键跑全部六组正式实验:训练 → 测试集评估 → 可视化(曲线/误分类/Grad-CAM)。

支持两级断点重跑,中断后重新运行本脚本即可接着跑:
- 实验级:已完成的实验(存在 last.pth 且 config.json 含 best_val_acc)自动跳过;
- 轮次级:train.py 检测到 checkpoint.pth 会自动从上次中断的 epoch 继续训练。

用法(在 cifar10_project/ 目录下):
    python run_experiments.py
"""
import json
import subprocess
import sys
import time
from pathlib import Path

# 顺序:先跑最核心的基线与性能主力,若中途中断也能尽早拿到关键结果
EXPERIMENTS = [
    ("simple_cnn", "basic"),           # 主基线(作业基础要求)
    ("resnet18_pretrained", "basic"),  # 性能主力(预训练微调)
    ("simple_cnn", "none"),            # 增强消融:无增强
    ("simple_cnn", "strong"),          # 增强消融:强增强
    ("resnet18_scratch", "basic"),     # 架构对比:从零训练
    ("resnet18_pretrained", "strong"), # 消融:预训练 + 强增强
]

OUT = Path(__file__).parent / "outputs"


def sh(cmd):
    print(f"\n$ {' '.join(str(c) for c in cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def is_done(run_dir: Path) -> bool:
    """训练是否已正常结束(区别于被中断的半成品)。"""
    cfg = run_dir / "config.json"
    if not (run_dir / "last.pth").is_file() or not cfg.is_file():
        return False
    try:
        return "best_val_acc" in json.loads(cfg.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return False


def main():
    OUT.mkdir(exist_ok=True)
    failed, done = [], []
    t0 = time.time()
    for i, (model, aug) in enumerate(EXPERIMENTS, 1):
        run_dir = OUT / f"{model}_{aug}"
        print(f"\n========== [{i}/{len(EXPERIMENTS)}] {run_dir.name} ==========", flush=True)
        if is_done(run_dir):
            print(f"[跳过] {run_dir.name} 已完成,仅补跑评估/可视化(如缺失)", flush=True)
        else:
            try:
                sh([sys.executable, "-u", "train.py", "--model", model, "--aug", aug])
            except subprocess.CalledProcessError:
                failed.append(f"{run_dir.name}(训练)")
                print(f"[失败] {run_dir.name} 训练异常,checkpoint 已保留;"
                      f"先继续后面的实验,重跑本脚本可续跑", flush=True)
                continue
        try:
            sh([sys.executable, "-u", "evaluate.py", "--run", str(run_dir)])
            sh([sys.executable, "-u", "visualize.py", "--run", str(run_dir), "--gradcam"])
            done.append(run_dir.name)
        except subprocess.CalledProcessError:
            failed.append(f"{run_dir.name}(评估/可视化)")

    print(f"\n========== 汇总 ==========")
    print(f"总耗时 {(time.time() - t0) / 3600:.2f} 小时;完成 {len(done)} 组:{done}")
    if failed:
        print("以下环节失败,重新运行本脚本会自动续跑:")
        for name in failed:
            print(f"  - {name}")
        sys.exit(1)


if __name__ == "__main__":
    main()
