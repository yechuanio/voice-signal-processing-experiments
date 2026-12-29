# -*- coding: utf-8 -*-
"""生成实验二报告所需图表（全部数值读取 results/ 下的运行结果）。"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 9.5
plt.rcParams["axes.titlesize"] = 10.5
plt.rcParams["axes.labelsize"] = 9.5
plt.rcParams["xtick.labelsize"] = 8.8
plt.rcParams["ytick.labelsize"] = 8.8
plt.rcParams["legend.fontsize"] = 8.5
plt.rcParams["savefig.dpi"] = 220
plt.rcParams["savefig.bbox"] = "tight"

BASE = Path(__file__).resolve().parents[1]
RES = BASE / "results"
FIG = BASE / "figures"
SPEAKERS = ["S1", "S2", "S3", "S4", "S5"]
BLUE = "#3B6EA5"
ORANGE = "#D9772B"
RED = "#C0392B"


def short_name(fname: str) -> str:
    return fname.replace("__nn.wav", "")


def fig1_confusion_matrix():
    cm = np.load(RES / "baseline_cm.npy")
    fig, ax = plt.subplots(figsize=(5.9, 4.9))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=4.6)
    for i in range(5):
        for j in range(5):
            v = int(cm[i, j])
            color = "white" if v >= 3 else ("black" if v > 0 else "#808080")
            ax.text(j, i, str(v), ha="center", va="center", fontsize=12,
                    color=color, fontweight="bold" if v > 0 else "normal")
    ax.set_xticks(range(5)); ax.set_yticks(range(5))
    ax.set_xticklabels([f"S{i+1}（预测）" for i in range(5)])
    ax.set_yticklabels([f"S{i+1}（真实）" for i in range(5)])
    ax.set_xlabel("预测说话人")
    ax.set_ylabel("真实说话人")
    ax.set_title("基线 GMM（k=4）5 说话人混淆矩阵（16/18，88.89%）", pad=10)
    ax.set_xticks(np.arange(-0.5, 5, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 5, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("测试样本数")
    cbar.set_ticks([0, 1, 2, 3, 4])
    fig.savefig(FIG / "fig1_confusion_matrix.png")
    plt.close(fig)


def fig2_ll_heatmap():
    df = pd.read_csv(RES / "test_likelihoods.csv")
    cols = [f"meanLL_{s}" for s in SPEAKERS]
    mat = df[cols].to_numpy()
    n = len(df)
    fig, ax = plt.subplots(figsize=(6.9, 7.4))
    vmin, vmax = -35.5, -23.5
    im = ax.imshow(mat, cmap="YlOrRd", aspect="auto", vmin=vmin, vmax=vmax)
    for i in range(n):
        best = int(np.argmax(mat[i]))
        for j in range(5):
            val = mat[i, j]
            frac = (val - vmin) / (vmax - vmin)
            color = "white" if frac > 0.62 else "black"
            ax.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=7.3, color=color)
        ax.add_patch(Rectangle((best - 0.5, i - 0.5), 1, 1, fill=False, edgecolor="#1B9E77", lw=1.9))
    ax.set_xticks(range(5))
    ax.set_xticklabels([f"{s} 模型" for s in SPEAKERS])
    ax.set_yticks(range(n))
    labels = []
    for _, r in df.iterrows():
        ok = " 对" if r["是否正确"] else " 错"
        labels.append(f"{short_name(r['文件'])}  [{r['真实说话人']}]{ok}")
    ax.set_yticklabels(labels)
    for tick, (_, r) in zip(ax.get_yticklabels(), df.iterrows()):
        if not r["是否正确"]:
            tick.set_color(RED)
            tick.set_fontweight("bold")
    ax.set_xlabel("说话人 GMM 模型")
    ax.set_ylabel("测试音频（方括号内为真实说话人）")
    ax.set_title("每条测试音频在 5 个 GMM 上的每帧平均对数似然（nats/帧）", pad=10)
    # 绿色框：该行得分最高的模型（即判决结果）
    ax.add_patch(Rectangle((0, 0), 0, 0, fill=False, edgecolor="#1B9E77", lw=1.9, label="该行最大得分（判决）"))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.085), ncol=1, frameon=False, fontsize=8.5)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("每帧平均对数似然（越大越好）")
    ax.set_xticks(np.arange(-0.5, 5, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.2)
    ax.tick_params(which="minor", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.savefig(FIG / "fig2_ll_heatmap.png")
    plt.close(fig)


def fig3_confidence():
    df = pd.read_csv(RES / "test_likelihoods.csv").sort_values("后验概率(每帧LL)", ascending=True).reset_index(drop=True)
    labels = [short_name(f) + ("（错判）" if not ok else "") for f, ok in zip(df["文件"], df["是否正确"])]
    colors = [RED if not ok else BLUE for ok in df["是否正确"]]
    y = np.arange(len(df))

    fig, axes = plt.subplots(1, 2, figsize=(7.6, 5.9), sharey=True,
                             gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.08})
    ax = axes[0]
    vals = df["后验概率(每帧LL)"].to_numpy()
    ax.barh(y, vals, color=colors, height=0.68)
    for yi, v in zip(y, vals):
        ax.text(v + 0.012, yi, f"{v:.3f}", va="center", ha="left", fontsize=7.6)
    ax.axvline(0.5, color="#666666", ls="--", lw=1.0)
    ax.text(0.505, -0.9, "0.5", fontsize=7.8, color="#444444")
    ax.set_xlim(0, 1.03)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    for tick, ok in zip(ax.get_yticklabels(), df["是否正确"]):
        if not ok:
            tick.set_color(RED); tick.set_fontweight("bold")
    ax.set_xlabel("第一名说话人的后验概率")
    ax.set_title("（a）每帧平均对数似然 softmax 后验", pad=8)
    ax.grid(axis="x", ls=":", lw=0.6, color="#BBBBBB")
    ax.set_axisbelow(True)

    ax2 = axes[1]
    vals2 = df["后验概率(总LL)"].to_numpy()
    ax2.hlines(y, 0.9984, vals2, color="#CCCCCC", lw=1.0, zorder=1)
    ax2.scatter(vals2, y, c=colors, s=34, zorder=3, edgecolor="white", linewidth=0.5)
    ax2.set_xlim(0.9984, 1.00018)
    ax2.set_xticks([0.9985, 0.9990, 0.9995, 1.0000])
    ax2.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.4f}"))
    ax2.axvline(1.0, color="#888888", ls=":", lw=0.9)
    # 标注
    i_err = int(np.where(df["文件"].str.startswith("TX5_1"))[0][0])
    ax2.annotate(f"TX5_1 = {vals2[i_err]:.4f}（错判）", xy=(vals2[i_err], i_err + 0.1),
                 xytext=(0.99847, 2.1), fontsize=7.6, color=RED, va="center",
                 arrowprops=dict(arrowstyle="->", color=RED, lw=0.9))
    i_ok = 0
    ax2.annotate("其余 17 条均为 1.0000\n（包括错判的 TX5_2）", xy=(1.0, 8.0),
                 xytext=(0.99862, 11.0), fontsize=7.8, color="#333333",
                 arrowprops=dict(arrowstyle="->", color="#555555", lw=0.8))
    ax2.set_xlabel("第一名说话人的后验概率（横轴局部放大）")
    ax2.set_title("（b）总对数似然 softmax 后验", pad=8)
    ax2.grid(axis="x", ls=":", lw=0.6, color="#BBBBBB")
    ax2.tick_params(axis="y", left=False, labelleft=False)
    for s in ["top", "right"]:
        ax2.spines[s].set_visible(False)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False) if s == "left" and False else None
    fig.subplots_adjust(left=0.19, right=0.985, top=0.92, bottom=0.11)
    fig.savefig(FIG / "fig3_confidence.png")
    plt.close(fig)


def fig4_sweep_curve():
    sw = pd.read_csv(RES / "sweep_summary.csv")
    ks = sw["分量数k"].astype(int).tolist()
    x = np.arange(len(ks))
    acc = sw["识别率均值"].to_numpy() * 100
    std = sw["识别率标准差"].to_numpy() * 100
    tr = sw["训练每帧平均LL"].to_numpy()

    fig, ax = plt.subplots(figsize=(6.9, 4.9))
    ax.axvspan(2.5, 5.5, color="#F6E3E0", alpha=0.55, zorder=0)
    ax.text(4.0, 36.3, "过拟合区", ha="center", va="bottom", color=RED, fontsize=9.5)
    err = ax.errorbar(x, acc, yerr=std, fmt="-o", color=BLUE, capsize=3.5, lw=1.8,
                      ms=6.2, mfc="white", mew=1.6, label="测试识别率（均值±标准差）", zorder=3)
    for xi, a, s in zip(x, acc, std):
        ax.text(xi, a + s + 2.2, f"{a:.2f}", ha="center", va="bottom", fontsize=8.2, color=BLUE)
    ax.set_xticks(x); ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel("高斯分量数 K（n_components）")
    ax.set_ylabel("测试集识别率 / %")
    ax.set_ylim(35, 104)
    ax.grid(axis="y", ls=":", lw=0.6, color="#BBBBBB")
    ax.set_axisbelow(True)

    ax2 = ax.twinx()
    tr_line = ax2.plot(x, tr, "--s", color=ORANGE, lw=1.7, ms=5.2, mfc="white", mew=1.4,
                       label="训练集每帧平均对数似然（右轴）")
    for xi, v in zip(x, tr):
        ax2.text(xi, v - 0.95, f"{v:.2f}", ha="center", va="top", fontsize=7.8, color="#9A4F12")
    ax2.set_ylabel("训练集每帧平均对数似然（nats/帧）")
    ax2.set_ylim(-33.0, -8.0)
    handles = [err, tr_line[0]]
    labels = ["测试识别率（均值±标准差）", "训练集每帧平均对数似然（右轴）"]
    ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.155), ncol=2, frameon=False)
    ax.set_title("高斯分量数对识别率与训练拟合程度的影响（10 次随机初始化）", pad=9)
    fig.tight_layout()
    fig.savefig(FIG / "fig4_sweep_curve.png")
    plt.close(fig)


def fig5_recall():
    sw = pd.read_csv(RES / "sweep_summary.csv")
    ks = sw["分量数k"].astype(int).tolist()
    x = np.arange(len(ks))
    fig, ax = plt.subplots(figsize=(6.9, 4.8))
    colors = ["#1F77B4", "#E67E22", "#2CA02C", "#8E6BBE", "#C0392B"]
    markers = ["o", "s", "^", "D", "v"]
    n_test = [4, 4, 4, 4, 2]
    for j, s in enumerate(SPEAKERS):
        y = sw[f"{s}召回率"].to_numpy() * 100
        ax.plot(x, y, marker=markers[j], color=colors[j], lw=1.7, ms=5.6, label=f"{s}（{n_test[j]} 条测试）")
    ax.set_xticks(x); ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel("高斯分量数 K（n_components）")
    ax.set_ylabel("召回率 / %")
    ax.set_ylim(-4, 106)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.grid(ls=":", lw=0.6, color="#BBBBBB")
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.155), ncol=3, frameon=False,
              columnspacing=1.3, handlelength=1.8)
    ax.set_title("不同高斯分量数下 5 位说话人的召回率（10 个随机种子平均）", pad=9)
    fig.tight_layout()
    fig.savefig(FIG / "fig5_recall.png")
    plt.close(fig)


if __name__ == "__main__":
    fig1_confusion_matrix()
    fig2_ll_heatmap()
    fig3_confidence()
    fig4_sweep_curve()
    fig5_recall()
    print("figures done")