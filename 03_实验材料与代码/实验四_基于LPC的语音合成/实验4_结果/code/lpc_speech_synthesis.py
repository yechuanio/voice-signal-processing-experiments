# -*- coding: utf-8 -*-
"""
语音信号处理 实验4  基于线性预测（LPC）的语音合成
主程序：读取 C13_2_y.wav，完成
  (1) 任务书流程：p=12、帧长 200、帧移 80，逐帧 LPC 分析 -> 残差 -> 逆滤波合成 -> 重叠存储拼接；
  (2) 阶数 p = 2,4,8,12,24,40 的残差激励精确重构对比（验证分析-合成闭环）；
  (3) 同一分帧（第 68 帧，能量最大的浊音帧）在不同 p 下的 LPC 谱包络与 FFT 频谱对比数据；
  (4) 为“结合听感”比较阶数，追加 LPC 声码器式合成（仅用 A(z) 与增益 G，激励为浊音脉冲串/清音白噪声），
      输出 6 个阶数的 wav 供回放，并计算对数谱失真（LSD）、长时平均谱质心、预测增益等客观指标。
运行：python lpc_speech_synthesis.py
"""
from __future__ import annotations

import csv
import json
import sys
import wave
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import lfilter

CODE_DIR = Path(__file__).resolve().parent
BASE_DIR = CODE_DIR.parent
SRC_DIR = BASE_DIR.parent
sys.path.insert(0, str(CODE_DIR))

from speechlib import enframe, lpc_coeff          # noqa: E402  (本实验副本，已做 NumPy 2.x 兼容修正)
from SpeechSyn import Filpframe_OverlapS          # noqa: E402

FS = 8000
WLEN = 200
INC = 80
P_MAIN = 12
P_LIST = [2, 4, 8, 12, 24, 40]
NFFT = 1024
AUDIO_DIR = BASE_DIR / "audio"
RESULT_DIR = BASE_DIR / "results"


def load_wav(path: Path):
    """按任务书步骤 2 读取 16 bit PCM，去均值并归一化到 [-1, 1]。"""
    f = wave.open(str(path), "rb")
    params = f.getparams()
    nchannels, bits, fs, nframes = params[:4]
    str_data = f.readframes(nframes)
    f.close()
    data = np.frombuffer(str_data, dtype=np.short).astype(np.float64)
    data = data - np.mean(data)
    x = data / np.max(np.abs(data))
    return x, fs, nframes, data


def lpc_envelope(a: np.ndarray, g: float, freqs: np.ndarray, fs: int = FS) -> np.ndarray:
    """全极点模型 H(z)=G/A(z) 在 freqs 上的幅度响应（线性幅度）。"""
    w = 2 * np.pi * freqs / fs
    z = np.exp(-1j * np.outer(w, np.arange(len(a))))
    return g / np.abs(z @ a)


def exact_synthesis(frames: np.ndarray, p: int):
    """任务书流程：逐帧求 A(z)、残差，再用 1/A(z) 还原各帧，最后重叠存储拼接。

    返回 Acoef, resid, gain, syn_frames, outspeech(归一化后), 统计量。
    """
    fn, wlen = frames.shape
    Acoef = np.zeros((fn, p + 1))
    resid = np.zeros((fn, wlen))
    gain = np.zeros(fn)
    for i in range(fn):
        a, g = lpc_coeff(frames[i, :], p)
        Acoef[i, :] = a
        gain[i] = g
        resid[i, :] = lfilter(a, [1.0], frames[i, :])       # 预测残差 e[n]=s[n]+sum a_k s[n-k]
    syn = np.zeros((fn, wlen))
    for i in range(fn):
        syn[i, :] = lfilter([1.0], Acoef[i, :], resid[i, :])  # 逆滤波：H(z)=1/A(z)
    out = Filpframe_OverlapS(syn, wlen, INC)
    out = out / np.max(np.abs(out))
    return Acoef, resid, gain, syn, out


def compare(aligned_orig: np.ndarray, rec: np.ndarray):
    """对齐后的波形一致性指标。"""
    err = rec - aligned_orig
    corr = float(np.corrcoef(aligned_orig, rec)[0, 1])
    snr = float(10 * np.log10(np.sum(aligned_orig ** 2) / (np.sum(err ** 2) + 1e-300)))
    return {
        "corr": corr,
        "snr_db": snr,
        "max_abs_err": float(np.max(np.abs(err))),
        "rel_l2_err": float(np.linalg.norm(err) / np.linalg.norm(aligned_orig)),
    }


# ----------------------------- 声码器式合成（仅用于阶数听感对比） -----------------------------
def frame_pitch(u: np.ndarray, fs: int = FS):
    """自相关法基音估计：返回周期（采样点）与归一化相关系数。"""
    u = u - np.mean(u)
    e = float(np.dot(u, u))
    if e < 1e-4:
        return 0, 0.0
    r = np.correlate(u, u, "full")[len(u) - 1:]
    lags = np.arange(24, 101)            # 80 kHz? 8 kHz 下对应 80~333 Hz
    vals = r[lags] / r[0]
    k = int(np.argmax(vals))
    return int(lags[k]), float(vals[k])


def vocoder_synthesis(frames: np.ndarray, p: int, voiced: np.ndarray, lag: np.ndarray,
                      rng: np.random.Generator):
    """LPC 声码器：只用 A(z) 与增益 G，激励由脉冲串（浊音）/白噪声（清音）产生。"""
    fn, wlen = frames.shape
    syn = np.zeros((fn, wlen))
    gain = np.zeros(fn)
    for i in range(fn):
        a, g = lpc_coeff(frames[i, :], p)
        gain[i] = g
        if voiced[i]:
            T = max(int(lag[i]), 16)
            exc = np.zeros(wlen)
            pos = np.arange((-i * INC) % T, wlen, T)   # 脉冲位置按全局时间网格对齐
            exc[pos] = g * np.sqrt(T)                  # 使脉冲串均方根等于增益 G
        else:
            exc = rng.standard_normal(wlen) * g        # 清音用同能量白噪声激励
        syn[i, :] = lfilter([1.0], a, exc)
    out = Filpframe_OverlapS(syn, wlen, INC)
    out = out / np.max(np.abs(out))
    return out, gain


def log_spectral_distortion(o: np.ndarray, r: np.ndarray, frame=200, hop=80, nfft=512):
    """逐帧对数谱失真（dB，去除全局增益差，只比较谱形），只统计有效语音帧。"""
    win = np.hamming(frame)
    fr = np.fft.rfftfreq(nfft, 1 / FS)
    mask = fr <= 3600
    vals, cents = [], []
    for s in range(0, len(o) - frame + 1, hop):
        u, v = o[s:s + frame], r[s:s + frame]
        if np.sum(u ** 2) < 0.02:
            continue
        U = np.abs(np.fft.rfft(u * win, nfft)) + 1e-6
        V = np.abs(np.fft.rfft(v * win, nfft)) + 1e-6
        du, dv = 20 * np.log10(U[mask]), 20 * np.log10(V[mask])
        d = du - dv
        vals.append(float(np.sqrt(np.mean((d - d.mean()) ** 2))))
        pv = V ** 2
        cents.append(float(np.sum(fr * pv) / np.sum(pv)))
    return float(np.mean(vals)), float(np.mean(cents)), len(vals)


def main():
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    src_wav = SRC_DIR / "C13_2_y.wav"
    x, fs, nframes, raw = load_wav(src_wav)
    N = len(x)
    assert fs == FS
    y = enframe(x, WLEN, INC)
    fn = y.shape[0]
    off = WLEN - INC                       # 重叠存储法保留每帧最后 inc 点，起点偏移 120

    # ---------------- (1) 任务书主流程 p=12 ----------------
    A, resid, gain, syn, out = exact_synthesis(y, P_MAIN)
    wavfile.write(str(AUDIO_DIR / "C13_2_y_o1.wav"), fs, (out * 32767).astype(np.int16))
    m = len(out) - off
    aligned_orig = x[off:off + m]
    aligned_rec = out[off:off + m]
    main_metrics = compare(aligned_orig, aligned_rec)

    frame_rms = np.sqrt(np.mean(y ** 2, axis=1))
    frame_rms_x = frame_rms / np.max(frame_rms)
    active = frame_rms_x > 0.03
    e0 = np.sum(y ** 2, axis=1)
    pg_main = 10 * np.log10(e0[active] / (gain[active] ** 2))   # 预测增益
    lsd_main, cent_main, n_act = log_spectral_distortion(aligned_orig, aligned_rec)

    # 残差统计
    resid_stats = {
        "residual_rms": float(np.sqrt(np.mean(resid[active] ** 2))),
        "speech_rms": float(np.sqrt(np.mean(y[active] ** 2))),
        "residual_std_over_speech_std_db": float(
            20 * np.log10(np.sqrt(np.mean(resid[active] ** 2)) / np.sqrt(np.mean(y[active] ** 2)))
        ),
    }

    # ---------------- (2) p 扫描：残差激励精确重构 ----------------
    p_rows = []
    exact_outputs = {}
    for p in P_LIST:
        Ap, Rp, Gp, Sp, outp = exact_synthesis(y, p)
        exact_outputs[p] = outp
        met = compare(aligned_orig, outp[off:off + m])
        pgs = 10 * np.log10(e0[active] / (Gp[active] ** 2))
        p_rows.append({
            "p": p,
            "exact_corr": met["corr"],
            "exact_snr_db": met["snr_db"],
            "exact_max_abs_err": met["max_abs_err"],
            "mean_prediction_gain_db": float(np.mean(pgs)),
            "max_prediction_gain_db": float(np.max(pgs)),
            "residual_rms": float(np.sqrt(np.mean(Rp[active] ** 2))),
        })
    ref_out = exact_outputs[P_MAIN]
    for p, row in zip(P_LIST, p_rows):
        row["max_diff_vs_p12"] = float(np.max(np.abs(exact_outputs[p] - ref_out)))

    # ---------------- (3) 同一分帧的谱包络拟合 ----------------
    sel = int(np.argmax(frame_rms))        # 能量最大的帧（浊音帧）
    frame = y[sel]
    freqs = np.fft.rfftfreq(NFFT, 1 / fs)
    Xw = np.fft.rfft(frame * np.hamming(WLEN), NFFT)
    fft_db = 20 * np.log10(np.abs(Xw) + 1e-12)
    env_db = {}
    env_rows = []
    for p in P_LIST:
        a, g = lpc_coeff(frame, p)
        H = lpc_envelope(a, g, freqs, fs)
        hdb = 20 * np.log10(H + 1e-12)
        env_db[p] = hdb
        rts = np.roots(a)
        rts = rts[np.imag(rts) > 0]
        fr = np.angle(rts) * fs / (2 * np.pi)
        bw = -np.log(np.abs(rts)) * fs / np.pi
        order = np.argsort(fr)
        # 只列出带宽 < 500 Hz 的共振峰样极点（便于解释）
        fmt = [(float(fr[j]), float(bw[j])) for j in order if bw[j] < 500 and fr[j] < fs / 2]
        env_rows.append({
            "p": p,
            "frame_index": sel,
            "frame_start_time_s": sel * INC / fs,
            "frame_prediction_gain_db": float(10 * np.log10(np.dot(frame, frame) / (g * g))),
            "num_complex_pole_pairs": int(len(rts)),
            "n_formants_bw_lt_500": len(fmt),
            "formants_hz": "; ".join(f"{f:.0f}({b:.0f})" for f, b in fmt),
        })
    # 保存包络曲线数据
    with open(RESULT_DIR / "envelope_curves.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["freq_hz", "fft_db"] + [f"p{p}_env_db" for p in P_LIST])
        for k in range(len(freqs)):
            w.writerow([f"{freqs[k]:.2f}", f"{fft_db[k]:.4f}"] + [f"{env_db[p][k]:.4f}" for p in P_LIST])

    # ---------------- (4) 声码器式合成与听感对比 ----------------
    rms = np.sqrt(np.mean(y ** 2, axis=1))
    lag = np.zeros(fn, dtype=int)
    conf = np.zeros(fn)
    for i in range(fn):
        lag[i], conf[i] = frame_pitch(y[i])
    voiced = (conf > 0.5) & (rms > 0.04 * rms.max())
    rng = np.random.default_rng(42)
    voc_rows = []
    for p in P_LIST:
        outv, Gv = vocoder_synthesis(y, p, voiced, lag, rng)
        wavfile.write(str(AUDIO_DIR / f"vocoder_p{p:02d}.wav"), fs, (outv * 32767 * 0.95).astype(np.int16))
        lsd, cent, nfr = log_spectral_distortion(aligned_orig, outv[off:off + m])
        voc_rows.append({
            "p": p,
            "vocoder_lsd_db": lsd,
            "vocoder_ltas_centroid_hz": cent,
            "frames_scored": nfr,
        })
    _, cent_orig, _ = log_spectral_distortion(aligned_orig, aligned_orig)

    # 合并 p 表
    p_table = []
    for r, v in zip(p_rows, voc_rows):
        row = dict(r)
        row.update({k: v[k] for k in ("vocoder_lsd_db", "vocoder_ltas_centroid_hz")})
        p_table.append(row)
    with open(RESULT_DIR / "p_sweep.csv", "w", newline="", encoding="utf-8-sig") as f:
        keys = list(p_table[0].keys())
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for row in p_table:
            w.writerow({k: (f"{row[k]:.6f}" if isinstance(row[k], float) else row[k]) for k in keys})

    with open(RESULT_DIR / "envelope_metrics.csv", "w", newline="", encoding="utf-8-sig") as f:
        keys = list(env_rows[0].keys())
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for row in env_rows:
            w.writerow(row)

    # residual 1 frame save for figure (frame 68)
    res_summary = {
        "source_wav": str(src_wav.name),
        "fs_hz": int(fs),
        "n_samples": int(nframes),
        "duration_s": float(nframes / fs),
        "raw_min": float(np.min(raw)), "raw_max": float(np.max(raw)),
        "n_frames": int(fn),
        "frame_len": WLEN, "frame_inc": INC,
        "frames_active": int(active.sum()),
        "overlap_store_offset": off,
        "output_len": int(len(out)),
        "aligned_len": int(m),
        "p_main": P_MAIN,
        "main": main_metrics,
        "main_mean_prediction_gain_db": float(np.mean(pg_main)),
        "main_lsd_db": lsd_main,
        "main_ltas_centroid_hz_orig": cent_orig,
        "main_ltas_centroid_hz_syn": cent_main,
        "resid_stats": resid_stats,
        "selected_frame_index": sel,
        "selected_frame_time_s": sel * INC / fs,
        "selected_frame_rms": float(frame_rms[sel]),
        "voiced_frames": int(voiced.sum()),
        "mean_pitch_hz": float(np.mean(fs / lag[voiced])),
        "p_table": p_table,
        "envelope_table": env_rows,
    }
    with open(RESULT_DIR / "summary.json", "w", encoding="utf-8") as f:
        json.dump(res_summary, f, ensure_ascii=False, indent=2)

    np.savez(RESULT_DIR / "main_arrays.npz", x=x, out=out, resid=resid, gain=gain,
             frame_rms=frame_rms, sel=sel, A=A, syn=syn)

    # 控制台摘要
    print(f"fs={fs}, N={nframes}, frames={fn}, active={int(active.sum())}, voiced={int(voiced.sum())}")
    print(f"[p=12 精确重构] corr={main_metrics['corr']:.8f}, SNR={main_metrics['snr_db']:.2f} dB, "
          f"max|err|={main_metrics['max_abs_err']:.3g}, 平均预测增益={np.mean(pg_main):.2f} dB")
    print(f"选定帧 idx={sel} t={sel * INC / fs:.3f}s, rms={frame_rms[sel]:.4f}")
    print("p   exact_corr  exact_SNR(dB)  pred_gain(dB)  voc_LSD(dB)  centroid(Hz)")
    for r in p_table:
        print(f"{r['p']:>2}  {r['exact_corr']:.6f}   {r['exact_snr_db']:8.2f}      "
              f"{r['mean_prediction_gain_db']:6.2f}        {r['vocoder_lsd_db']:6.2f}      {r['vocoder_ltas_centroid_hz']:7.1f}")
    print("原始语音长时平均谱质心: %.1f Hz" % cent_orig)


if __name__ == "__main__":
    main()