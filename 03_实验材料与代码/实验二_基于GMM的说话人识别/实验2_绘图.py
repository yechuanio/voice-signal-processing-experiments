# -*- coding: utf-8 -*-
"""
根据 实验结果/summary.json 与 实验结果/随机种子稳定性检查.csv 绘制实验报告插图。
输出（实验结果/）：
  图1_混淆矩阵_K4.png
  图2_对数似然得分热力图_K4.png
  图3_识别率随高斯分量数变化.png
"""
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
OUT = HERE / "实验结果"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["savefig.facecolor"] = "white"

BLUE = "#1F4E79"
RED = "#C0392B"
GRAY = "#7F7F7F"
LIGHT = "#D9D9D9"


def format_int(x):
    return f"{x:,}"


def plot_confusion(summary):
    b = summary["baseline"]
    cm = np.array(b["confusion_matrix"])
    speakers = summary["meta"]["speakers"]
    n = len(speakers)

    fig, ax = plt.subplots(figsize=(6.4, 5.3), dpi=300)
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max() + 0.8)

    # 单元格分隔线
    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.tick_params(which="minor", length=0)

    row_sum = cm.sum(axis=1)
    for i in range(n):
        for j in range(n):
            v = int(cm[i, j])
            if v == 0:
                ax.text(j, i, "0", ha="center", va="center", fontsize=11, color="#9E9E9E")
            else:
                color = "white" if v >= 3 else "#1A1A1A"
                ax.text(j, i, f"{v}\n({v / row_sum[i] * 100:.0f}%)", ha="center", va="center",
                        fontsize=12.5, color=color, fontweight="bold", linespacing=1.15)
                if i != j:  # 误判格用红框标出
                    ax.add_patch(Rectangle((j - 0.5 + 0.04, i - 0.5 + 0.04), 0.92, 0.92,
                                           fill=False, edgecolor=RED, linewidth=2.0))

    ax.set_xticks(range(n))
    ax.set_xticklabels([f"{s}" for s in speakers], fontsize=11)
    ax.set_yticks(range(n))
    ax.set_yticklabels([f"{s}（{cm[i, i]}/{row_sum[i]}）" for i, s in enumerate(speakers)], fontsize=11)
    ax.set_xlabel("预测说话人（模型）", fontsize=12, labelpad=8)
    ax.set_ylabel("真实说话人（测试语音）", fontsize=12, labelpad=8)
    ax.set_title("K=4 时的混淆矩阵（整体识别率 17/18 = 94.44%）", fontsize=13, pad=12)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.035, ticks=[0, 1, 2, 3, 4])
    cbar.set_label("样本数（条）", fontsize=10.5)
    cbar.ax.tick_params(labelsize=9)

    ax.text(0.5, -0.17, "格内为样本数（括号内为该真实说话人的召回率）；红框为误判",
            transform=ax.transAxes, ha="center", va="top", fontsize=9.5, color="#595959")
    fig.tight_layout()
    fig.savefig(OUT / "图1_混淆矩阵_K4.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_score_heatmap(summary):
    rows = summary["baseline"]["test_rows"]
    speakers = summary["meta"]["speakers"]
    n_row, n_col = len(rows), len(speakers)
    ll = np.array([r["total_ll"] for r in rows])                 # 总对数似然
    frames = np.array([r["frames"] for r in rows])
    rel = (ll - ll.max(axis=1, keepdims=True)) / frames[:, None]  # 帧平均相对分差（≤0）

    fig, ax = plt.subplots(figsize=(6.9, 8.6), dpi=300)
    vmin = -3.0
    im = ax.imshow(np.clip(rel, vmin, 0), cmap="Blues", vmin=vmin, vmax=0, aspect="auto")

    for i in range(n_row):
        best = int(np.argmax(ll[i]))
        for j in range(n_col):
            color = "white" if rel[i, j] > -0.55 else "#1A1A1A"
            ax.text(j, i, f"{ll[i, j]:.1f}", ha="center", va="center",
                    fontsize=7.6, color=color)
            if j == best:
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False,
                                       edgecolor="#111111", linewidth=1.5))

    # 行标签
    ylabels = []
    for r in rows:
        label = f"{r['file'].replace('__nn.wav', '')}（{r['true_speaker']}）"
        if not r["correct"]:
            label += "  误判"
        ylabels.append(label)
    ax.set_yticks(range(n_row))
    ax.set_yticklabels(ylabels, fontsize=8.4)
    for i, r in enumerate(rows):
        if not r["correct"]:
            ax.get_yticklabels()[i].set_color(RED)
            ax.get_yticklabels()[i].set_fontweight("bold")

    ax.set_xticks(range(n_col))
    ax.set_xticklabels([f"{s} 模型" for s in speakers], fontsize=9.2)
    ax.xaxis.tick_top()
    ax.tick_params(axis="both", length=2)

    # 说话人分组线
    bounds = [3.5, 7.5, 11.5, 15.5]
    for y in bounds:
        ax.axhline(y, color="#595959", linewidth=0.8, linestyle="--", alpha=0.8)
    ax.set_ylim(n_row - 0.5, -0.5)

    ax.set_title("K=4 时 18 条测试音频在 5 个模型上的总对数似然得分", fontsize=11.5, pad=30)

    cbar = fig.colorbar(im, ax=ax, fraction=0.036, pad=0.03)
    cbar.set_label("相对该行最高分的帧平均对数似然差（nat/帧，截断于 −3）", fontsize=8.8)
    cbar.ax.tick_params(labelsize=8)

    fig.tight_layout()
    fig.savefig(OUT / "图2_对数似然得分热力图_K4.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def load_stability():
    p = OUT / "随机种子稳定性检查.csv"
    ks, means, stds = [], [], []
    with open(p, encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ks.append(int(row["n_components"]))
            means.append(float(row["平均识别率"]) * 100)
            stds.append(float(row["标准差"]) * 100)
    return ks, means, stds


def plot_accuracy_sweep(summary):
    sweep = summary["sweep"]
    ks = [r["n_components"] for r in sweep]
    acc = [r["overall_accuracy"] * 100 for r in sweep]
    params = [r["n_parameters_per_model"] for r in sweep]
    correct = [r["n_correct"] for r in sweep]
    _, seed_mean, seed_std = load_stability()

    fig, ax = plt.subplots(figsize=(6.9, 4.1), dpi=300)
    x = np.arange(len(ks))

    ax.grid(axis="y", color="#D0D0D0", linewidth=0.7, linestyle="--", alpha=0.8, zorder=0)

    # 多随机种子均值 ± 标准差
    ax.errorbar(x, seed_mean, yerr=seed_std, fmt="s--", color=GRAY, markerfacecolor="white",
                markersize=5.5, linewidth=1.2, elinewidth=1.1, capsize=3,
                label="5 组随机种子均值 ± 标准差", zorder=2)

    # 主实验
    ax.plot(x, acc, "-o", color=BLUE, linewidth=2.0, markersize=7.5, markerfacecolor="white",
            markeredgewidth=1.8, label="主实验（random_state=42）", zorder=3)

    # 标注数值
    offsets = [(0, 14), (0, 14), (0, 14), (0, 14), (0, 14), (0, -34)]
    for i in range(len(ks)):
        ax.annotate(f"{acc[i]:.2f}%\n({correct[i]}/18)", (x[i], acc[i]),
                    textcoords="offset points", xytext=offsets[i], ha="center",
                    fontsize=8.6, color=BLUE, fontweight="bold", linespacing=1.1)

    # 任务书基线 K=4
    i4 = ks.index(4)
    ax.scatter([x[i4]], [acc[i4]], marker="*", s=170, color=RED, zorder=5,
               label="任务书基线 K=4")

    ax.set_xticks(x)
    ax.set_xticklabels([f"{k}\n{params[i]}" for i, k in enumerate(ks)], fontsize=9.5)
    ax.set_xlabel("高斯分量数 n_components（下方数字为每个模型的参数量）", fontsize=10.5, labelpad=6)
    ax.set_ylabel("整体识别率（%）", fontsize=10.5)
    ax.set_ylim(35, 110)
    ax.set_yticks(range(40, 101, 10))
    ax.tick_params(axis="y", labelsize=9)
    ax.set_title("整体识别率随高斯分量数 n_components 的变化", fontsize=12, pad=10)
    ax.legend(loc="lower left", fontsize=8.3, frameon=True, framealpha=0.92,
              edgecolor="#BFBFBF", ncol=1)

    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)

    fig.tight_layout()
    fig.savefig(OUT / "图3_识别率随高斯分量数变化.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    summary = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    plot_confusion(summary)
    plot_score_heatmap(summary)
    plot_accuracy_sweep(summary)
    print("figures saved to", OUT)


if __name__ == "__main__":
    main()