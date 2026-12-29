# -*- coding: utf-8 -*-
"""实验4 绘图脚本：读取 results/ 中的数据，生成全部结果图到 figures/。"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import spectrogram
from scipy.io import wavfile

BASE_DIR = Path(__file__).resolve().parent.parent
RES_DIR = BASE_DIR / "results"
FIG_DIR = BASE_DIR / "figures"
AUDIO_DIR = BASE_DIR / "audio"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 220
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.25
plt.rcParams["font.size"] = 10.5


def read_csv(path):
    with open(path, "r", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def fig1_waveform(summary, arrays):
    x = arrays["x"]; out = arrays["out"]
    fs = summary["fs_hz"]; off = summary["overlap_store_offset"]; m = summary["aligned_len"]
    t_x = np.arange(len(x)) / fs
    t_o = np.arange(len(out)) / fs
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 6.0))
    ax = axes[0, 0]
    ax.plot(t_x, x, color="#222222", lw=0.35)
    ax.set_title("(a) 原始语音 C13_2_y.wav（3.50 s，8 kHz）", fontsize=10.5)
    ax.set_xlabel("时间 / s"); ax.set_ylabel("幅值"); ax.set_ylim(-1.05, 1.05); ax.set_xlim(0, t_x[-1])
    ax = axes[0, 1]
    ax.plot(t_o, out, color="#1f77b4", lw=0.35)
    ax.set_title("(b) 合成语音 C13_2_y_o1.wav（p=12，残差激励）", fontsize=10.5)
    ax.set_xlabel("时间 / s"); ax.set_ylabel("幅值"); ax.set_ylim(-1.05, 1.05); ax.set_xlim(0, t_o[-1])

    # 局部放大：0.68~0.86 s，按重叠存储对齐偏移 120 点
    t0, t1 = 0.68, 0.86
    i0, i1 = int(t0 * fs), int(t1 * fs)
    seg_o = x[i0:i1]
    seg_r = out[i0:i1]  # 重叠存储输出 out[i] 与原始 x[i] 对齐（i>=120）
    ax = axes[1, 0]
    ax.plot(t_x[i0:i1], seg_o, color="#111111", lw=1.5, label="原始波形")
    ax.plot(t_x[i0:i1], seg_r, color="#d62728", lw=1.1, ls="--", label="合成波形")
    ax.set_title("(c) 局部放大（0.68~0.86 s）：两条波形重合", fontsize=10.5)
    ax.set_xlabel("时间 / s"); ax.set_ylabel("幅值"); ax.legend(loc="upper right", fontsize=9, frameon=True)
    ax.set_ylim(-1.05, 1.05)

    # 误差：对齐段 out[off:] 与 x[off:off+m]
    err = out[off:off + m] - x[off:off + m]
    ax = axes[1, 1]
    ax.plot(np.arange(m) / fs + off / fs, err * 1e15, color="#2ca02c", lw=0.4)
    ax.set_title("(d) 逐点重构误差 ×10$^{15}$（最大 2.0×10$^{-15}$）", fontsize=10.5)
    ax.set_xlabel("时间 / s"); ax.set_ylabel("误差 ×10$^{15}$")
    ax.set_xlim(off / fs, (off + m) / fs)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_waveform_compare.png")
    plt.close(fig)


def fig2_residual(summary, arrays):
    x = arrays["x"]; resid = arrays["resid"]; gain = arrays["gain"]; sel = int(arrays["sel"])
    fs = summary["fs_hz"]; inc = summary["frame_inc"]; wlen = summary["frame_len"]
    fn = resid.shape[0]
    # 全段残差：把每帧残差按帧移放置（重叠部分取后一帧），仅示意
    full = np.zeros((fn - 1) * inc + wlen)
    for i in range(fn):
        full[i * inc:i * inc + wlen] = resid[i]
    t = np.arange(len(full)) / fs
    fig, axes = plt.subplots(2, 1, figsize=(10.6, 5.4), sharex=False)
    ax = axes[0]
    ax.plot(t, full, color="#1f77b4", lw=0.35)
    ax.set_title("(a) 全段 LPC 预测残差（激励）波形（p=12）", fontsize=10.5)
    ax.set_xlabel("时间 / s"); ax.set_ylabel("残差幅值"); ax.set_xlim(0, t[-1])
    ax = axes[1]
    tt = np.arange(wlen) / fs + sel * inc / fs
    ax.plot(tt, x[sel * inc:sel * inc + wlen], color="#555555", lw=1.3, label="原始帧（第68帧）")
    ax.plot(tt, resid[sel], color="#d62728", lw=1.2, label="预测残差 e[n]")
    ax.plot(tt, x[sel * inc:sel * inc + wlen] - resid[sel], color="#2ca02c", lw=1.0, ls="--", label="预测值（线性预测输出）")
    ax.set_title("(b) 第68帧（t=0.680 s，能量最大）的原始帧、预测值与残差", fontsize=10.5)
    ax.set_xlabel("时间 / s"); ax.set_ylabel("幅值"); ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_residual.png")
    plt.close(fig)


def fig3_envelope(summary):
    rows = read_csv(RES_DIR / "envelope_curves.csv")
    freq = np.array([float(r["freq_hz"]) for r in rows])
    fft = np.array([float(r["fft_db"]) for r in rows])
    p_list = [2, 4, 8, 12, 24, 40]
    env_meta = {int(r["p"]): r for r in summary["envelope_table"]}
    fig, axes = plt.subplots(2, 3, figsize=(12.2, 6.6), sharex=True, sharey=True)
    for ax, p in zip(axes.ravel(), p_list):
        env = np.array([float(r[f"p{p}_env_db"]) for r in rows])
        ax.plot(freq, fft, color="#9e9e9e", lw=0.55, label="FFT 幅度谱")
        ax.plot(freq, env, color="#d62728", lw=1.8, label="LPC 包络")
        pg = float(env_meta[p]["frame_prediction_gain_db"])
        npair = env_meta[p]["num_complex_pole_pairs"]
        ax.set_title(f"p = {p}（复极点对 {npair}，预测增益 {pg:.2f} dB）", fontsize=10.2)
        ax.set_xlim(0, 4000)
        ax.set_ylim(-50, 38)
        ax.set_xticks([0, 1000, 2000, 3000, 4000])
        if ax in axes[1, :]:
            ax.set_xlabel("频率 / Hz")
        if ax in axes[:, 0]:
            ax.set_ylabel("幅度 / dB")
    axes[0, 0].legend(loc="upper right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_envelope_p.png")
    plt.close(fig)


def fig4_psweep(summary):
    rows = summary["p_table"]
    p = [r["p"] for r in rows]
    pg = [r["mean_prediction_gain_db"] for r in rows]
    lsd = [r["vocoder_lsd_db"] for r in rows]
    x = np.arange(len(p))
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.3))
    ax = axes[0]
    ax.plot(x, pg, "-o", color="#1f77b4", lw=1.8, ms=6)
    for i, v in enumerate(pg):
        ax.annotate(f"{v:.2f}", (x[i], v), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels([str(v) for v in p])
    ax.set_xlabel("LPC 阶数 p"); ax.set_ylabel("平均预测增益 / dB")
    ax.set_title("(a) 平均预测增益随阶数 p 的变化（243 个有效帧）", fontsize=10.5)
    ax.set_ylim(min(pg) - 0.6, max(pg) + 0.6)

    ax = axes[1]
    ax.plot(x, lsd, "-s", color="#d62728", lw=1.8, ms=6)
    for i, v in enumerate(lsd):
        ax.annotate(f"{v:.2f}", (x[i], v), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels([str(v) for v in p])
    ax.set_xlabel("LPC 阶数 p"); ax.set_ylabel("对数谱失真 LSD / dB")
    ax.set_title("(b) 声码器合成语音的对数谱失真随阶数 p 的变化", fontsize=10.5)
    ax.set_ylim(min(lsd) - 0.35, max(lsd) + 0.35)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_p_metrics.png")
    plt.close(fig)


def fig5_spectrogram(summary):
    fs = summary["fs_hz"]
    files = [("原始语音", None),
             ("声码器合成 p=2", AUDIO_DIR / "vocoder_p02.wav"),
             ("声码器合成 p=12", AUDIO_DIR / "vocoder_p12.wav"),
             ("声码器合成 p=40", AUDIO_DIR / "vocoder_p40.wav")]
    fig, axes = plt.subplots(4, 1, figsize=(10.8, 8.2), sharex=True, sharey=True)
    for ax, (title, path) in zip(axes, files):
        if path is None:
            x = None
            # 原始从 npz 读取
            arrays = np.load(RES_DIR / "main_arrays.npz")
            y = arrays["x"][summary["overlap_store_offset"]:summary["overlap_store_offset"] + summary["aligned_len"]]
            fs_use = fs
        else:
            fs_use, y = wavfile.read(str(path))
            y = y.astype(float) / 32768.0
        f, tt, S = spectrogram(y, fs=fs_use, window="hann", nperseg=256, noverlap=208, nfft=512, mode="magnitude")
        Sdb = 20 * np.log10(S + 1e-6)
        im = ax.imshow(Sdb, aspect="auto", origin="lower", cmap="magma",
                       extent=[tt[0], tt[-1], f[0] / 1000, f[-1] / 1000], vmin=-70, vmax=-10)
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_ylabel("频率 / kHz")
        ax.grid(False)
    axes[-1].set_xlabel("时间 / s")
    cbar = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.015)
    cbar.set_label("幅度 / dB")
    fig.savefig(FIG_DIR / "fig5_spectrogram_p.png", bbox_inches="tight")
    plt.close(fig)


def main():
    with open(RES_DIR / "summary.json", "r", encoding="utf-8") as f:
        summary = json.load(f)
    arrays = np.load(RES_DIR / "main_arrays.npz")
    fig1_waveform(summary, arrays)
    fig2_residual(summary, arrays)
    fig3_envelope(summary)
    fig4_psweep(summary)
    fig5_spectrogram(summary)
    print("figures saved to", FIG_DIR)


if __name__ == "__main__":
    main()