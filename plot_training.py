"""
从 student_study 训练生成的 training_history.json 绘制 loss 曲线。

示例：
  python plot_training.py --history ./qwen_lora_ml/training_history.json
  python plot_training.py --history ./qwen_lora_general/training_history.json --smooth 32
"""
import argparse
import json
import os

import matplotlib.pyplot as plt
from matplotlib import rcParams

rcParams['font.family'] = 'SimHei'
rcParams['axes.unicode_minus'] = False


def moving_average(values, window):
    if window <= 1 or len(values) < window:
        return values
    out = []
    for i in range(len(values)):
        start = max(0, i - window + 1)
        chunk = values[start : i + 1]
        out.append(sum(chunk) / len(chunk))
    return out


def parse_args():
    p = argparse.ArgumentParser(description="绘制 training_history.json 中的训练曲线")
    p.add_argument(
        "--history",
        type=str,
        default="./qwen_lora_ml/training_history.json",
        help="student_study 保存的 training_history.json 路径",
    )
    p.add_argument(
        "--out",
        type=str,
        default=None,
        help="输出图片路径（默认与 history 同目录下的 training_curves.png）",
    )
    p.add_argument(
        "--smooth",
        type=int,
        default=0,
        help="对逐步 loss 做滑动平均窗口（0 表示不平滑）",
    )
    return p.parse_args()


def main():
    args = parse_args()
    if not os.path.isfile(args.history):
        raise FileNotFoundError(f"找不到历史文件: {args.history}")

    with open(args.history, "r", encoding="utf-8") as f:
        data = json.load(f)

    steps = data.get("step_losses") or []
    epochs_summary = data.get("epoch_avg_losses") or []

    if not steps:
        raise ValueError("JSON 中缺少 step_losses 或为空，请先完整跑一遍训练")

    xs = [s["global_step"] for s in steps]
    ys = [s["loss"] for s in steps]

    out_path = args.out
    if not out_path:
        out_path = os.path.join(os.path.dirname(os.path.abspath(args.history)), "training_curves.png")

    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=False)

    ax0 = axes[0]
    ax0.plot(xs, ys, alpha=0.35, linewidth=0.8, label="逐步 loss（每个 micro-batch）")
    if args.smooth > 1:
        sm = moving_average(ys, args.smooth)
        ax0.plot(xs, sm, color="C0", linewidth=1.5, label=f"滑动平均 (window={args.smooth})")
    ax0.set_ylabel("Loss")
    ax0.set_title("训练过程：逐步 Loss")
    ax0.legend(loc="upper right")
    ax0.grid(True, alpha=0.3)

    ax1 = axes[1]
    if epochs_summary:
        ex = [e["epoch"] for e in epochs_summary]
        ey = [e["avg_loss"] for e in epochs_summary]
        ax1.bar(ex, ey, color="C2", alpha=0.85, width=0.5)
        ax1.set_xticks(ex)
        for i, v in enumerate(ey):
            ax1.text(ex[i], v, f"{v:.4f}", ha="center", va="bottom", fontsize=9)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("平均 Loss")
    ax1.set_title("每个 Epoch 平均 Loss")
    ax1.grid(True, axis="y", alpha=0.3)

    meta = []
    if "lr" in data:
        meta.append(f"lr={data['lr']}")
    if "epochs" in data:
        meta.append(f"epochs={data['epochs']}")
    if "micro_batch_size" in data and "gradient_accumulation_steps" in data:
        meta.append(
            f"batch×accum={data['micro_batch_size']}×{data['gradient_accumulation_steps']}"
        )
    if meta:
        fig.suptitle(" | ".join(meta), fontsize=10, y=1.02)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存: {out_path}")


if __name__ == "__main__":
    main()
