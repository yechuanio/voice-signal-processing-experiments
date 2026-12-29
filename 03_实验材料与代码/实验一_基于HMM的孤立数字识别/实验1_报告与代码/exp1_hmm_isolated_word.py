# -*- coding: utf-8 -*-
"""
语音信号处理 实验一：基于隐马尔可夫模型（HMM）的孤立数字识别（0~9）

流程：
    读取 WAV(16 kHz/16 bit/单声道)
    -> 短时能量端点检测（VAD）裁剪首尾静音
    -> 13 维 MFCC 特征（帧长 25 ms，帧移 10 ms）
    -> 每个数字训练一个 GaussianHMM（n_components=4）
    -> 测试语音在 10 个模型上打对数似然分，取最大者为识别结果

数据组织：
    all_wav/{说话人编号}_{数字}.wav，说话人 1~10、数字 0~9，共 100 条。
    1~8 号说话人的 80 条作训练集，9~10 号说话人的 20 条作测试集（说话人无关）。

运行：
    python exp1_hmm_isolated_word.py
    python exp1_hmm_isolated_word.py --wav_dir "D:/.../all_wav" --ablation
"""
import os
import sys
import csv
import json
import wave
import argparse
import numpy as np
from python_speech_features import mfcc
from hmmlearn import hmm

SR = 16000              # 采样率
WINLEN = 0.025          # 帧长 25 ms
WINSTEP = 0.01          # 帧移 10 ms
NUMCEP = 13             # MFCC 维数
N_COMP = 4              # 每个数字 HMM 的隐状态数
N_ITER = 1000           # EM 最大迭代次数
VAD_REL_DB = -25.0      # VAD 阈值：低于该样本最大帧能量 25 dB 视为静音
TRAIN_SPEAKERS = list(range(1, 9))   # 1~8 号说话人训练
TEST_SPEAKERS = [9, 10]              # 9~10 号说话人测试


def load_wav(path):
    """读取 16 bit PCM WAV 并归一化到 [-1, 1]。"""
    with wave.open(path, 'rb') as w:
        if w.getframerate() != SR or w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise ValueError(f'{path} 不是 16 kHz/16 bit/单声道 WAV')
        raw = w.readframes(w.getnframes())
    return np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0


def frame_energy_db(x, winlen=WINLEN, winstep=WINSTEP, sr=SR):
    """按帧计算短时对数能量（dB）：E = 10*log10(mean(x^2))。"""
    win = int(round(winlen * sr))
    hop = int(round(winstep * sr))
    if len(x) < win:
        x = np.pad(x, (0, win - len(x)))
    n = 1 + (len(x) - win) // hop
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    energy = np.mean(x[idx] ** 2, axis=1) + 1e-12
    return 10.0 * np.log10(energy)


def vad_segment(x, rel_db=VAD_REL_DB):
    """基于短时能量的端点检测：保留首、末个超过阈值帧之间的信号。"""
    win = int(round(WINLEN * SR))
    hop = int(round(WINSTEP * SR))
    edb = frame_energy_db(x)
    active = (edb - edb.max()) > rel_db
    idx = np.where(active)[0]
    if len(idx) == 0:
        return x, dict(start=0, end=len(x), frames=0, dur=len(x) / SR)
    s, e = int(idx[0]), int(idx[-1])
    start, end = s * hop, min(len(x), e * hop + win)
    return x[start:end], dict(start=start, end=end, frames=e - s + 1, dur=(end - start) / SR)


def extract_mfcc(seg, cmvn=False):
    """提取 13 维 MFCC；cmvn=True 时按样本做倒谱均值方差归一化。"""
    feat = mfcc(seg, samplerate=SR, numcep=NUMCEP, winlen=WINLEN, winstep=WINSTEP)
    if cmvn:
        feat = (feat - feat.mean(axis=0)) / (feat.std(axis=0) + 1e-8)
    return feat


def collect_dataset(wav_dir, use_vad=True):
    """读取 100 条语音并按需做 VAD。"""
    samples = []
    for spk in range(1, 11):
        for digit in range(10):
            fn = f'{spk}_{digit}.wav'
            x = load_wav(os.path.join(wav_dir, fn))
            if use_vad:
                seg, info = vad_segment(x)
            else:
                seg = x
                info = dict(start=0, end=len(x), frames=0, dur=len(x) / SR)
            samples.append(dict(file=fn, speaker=spk, digit=digit, seg=seg,
                                raw=x, total_dur=len(x) / SR, **info))
    return samples


def train_models(samples, n_comp=N_COMP, seed=42, cmvn=False):
    """每个数字训练一个 GaussianHMM；多条训练序列用 lengths 拼接后一次 fit。"""
    models = {}
    for digit in range(10):
        feats = [extract_mfcc(s['seg'], cmvn=cmvn) for s in samples
                 if s['speaker'] in TRAIN_SPEAKERS and s['digit'] == digit]
        lengths = [len(f) for f in feats]
        X = np.vstack(feats)
        model = hmm.GaussianHMM(n_components=n_comp, covariance_type='diag',
                                n_iter=N_ITER, random_state=seed)
        model.fit(X, lengths)
        models[digit] = model
    return models


def evaluate(samples, models, cmvn=False):
    """在 20 条测试语音上逐条打分、判决并统计混淆矩阵。"""
    records = []
    y_true, y_pred = [], []
    for s in samples:
        if s['speaker'] not in TEST_SPEAKERS:
            continue
        feat = extract_mfcc(s['seg'], cmvn=cmvn)
        scores = np.array([models[d].score(feat) for d in range(10)])
        pred = int(np.argmax(scores))
        order = np.argsort(scores)[::-1]
        y_true.append(s['digit'])
        y_pred.append(pred)
        records.append(dict(
            file=s['file'], speaker=s['speaker'], true=s['digit'], pred=pred,
            correct=bool(pred == s['digit']), n_frames=int(len(feat)),
            active_frames=s['frames'], active_s=round(s['dur'], 3),
            scores=[round(float(v), 3) for v in scores],
            per_frame_scores=[round(float(v) / len(feat), 3) for v in scores],
            margin=round(float(scores[order[0]] - scores[order[1]]), 3)))
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    cm = np.zeros((10, 10), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return records, cm, float((y_true == y_pred).mean())


def find_wav_dir(base):
    """按常见位置寻找 all_wav 目录。"""
    candidates = [os.path.join(base, 'all_wav'),
                  os.path.join(base, 'wav'),
                  os.path.join(os.path.dirname(base), 'all_wav')]
    for c in candidates:
        if os.path.isdir(c) and os.path.isfile(os.path.join(c, '1_0.wav')):
            return c
    return None


def main():
    ap = argparse.ArgumentParser(description='HMM 孤立数字识别（实验一）')
    ap.add_argument('--wav_dir', default=None, help='all_wav 目录；缺省自动查找')
    ap.add_argument('--out_dir', default=None, help='结果输出目录；缺省为脚本同目录下 results')
    ap.add_argument('--ablation', action='store_true', help='额外运行无VAD/不同状态数/CMVN 对照实验')
    args = ap.parse_args()

    base = os.path.dirname(os.path.abspath(__file__))
    wav_dir = args.wav_dir or find_wav_dir(base)
    if not wav_dir:
        raise FileNotFoundError('未找到 all_wav 目录，请用 --wav_dir 指定')
    out_dir = args.out_dir or os.path.join(base, 'results')
    os.makedirs(out_dir, exist_ok=True)

    samples = collect_dataset(wav_dir, use_vad=True)
    print('==== 主实验：VAD + MFCC(16 kHz, 13 维) + GaussianHMM(n_comp=4) ====')
    models = train_models(samples, n_comp=N_COMP, seed=42)
    records, cm, acc = evaluate(samples, models)
    n_test = len(records)
    print(f'识别率: {acc * 100:.1f}% ({int(round(acc * n_test))}/{n_test})')
    print('混淆矩阵（行=真实数字，列=预测数字）:')
    print(cm)
    for r in records:
        tag = '正确' if r['correct'] else '误识'
        print(f"  {r['file']:<9} 真实={r['true']} 预测={r['pred']} {tag} "
              f"有效={r['active_frames']}帧/{r['active_s']:.3f}s "
              f"真实类得分={r['per_frame_scores'][r['true']]:.2f}/帧 "
              f"预测类得分={r['per_frame_scores'][r['pred']]:.2f}/帧")

    # 1) 主结果（含逐样本明细）
    with open(os.path.join(out_dir, 'results_main.json'), 'w', encoding='utf-8') as f:
        json.dump(dict(
            accuracy=acc, n_correct=int(round(acc * n_test)), n_test=n_test,
            confusion_matrix=cm.tolist(), records=records,
            config=dict(samplerate=SR, winlen=WINLEN, winstep=WINSTEP, numcep=NUMCEP,
                        n_comp=N_COMP, n_iter=N_ITER, vad_rel_db=VAD_REL_DB,
                        train_speakers=TRAIN_SPEAKERS, test_speakers=TEST_SPEAKERS)),
            f, ensure_ascii=False, indent=2)

    # 2) 混淆矩阵与识别明细 CSV
    with open(os.path.join(out_dir, 'confusion_matrix.csv'), 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['真实\\预测'] + list(range(10)))
        for d in range(10):
            w.writerow([d] + cm[d].tolist())
    with open(os.path.join(out_dir, 'predictions.csv'), 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['文件', '说话人', '真实数字', '预测数字', '是否正确', '有效语音帧数', '有效语音时长s'])
        for r in records:
            w.writerow([r['file'], r['speaker'], r['true'], r['pred'], int(r['correct']),
                        r['active_frames'], r['active_s']])

    # 3) VAD 统计
    vad_rows = []
    for s in samples:
        feat = extract_mfcc(s['seg'])
        vad_rows.append(dict(file=s['file'], total_s=round(s['total_dur'], 3),
                             active_s=round(s['dur'], 3), active_frames=s['frames'],
                             mfcc_frames=int(len(feat)),
                             silence_ratio=round(1 - s['dur'] / s['total_dur'], 3)))
    with open(os.path.join(out_dir, 'vad_stats.json'), 'w', encoding='utf-8') as f:
        json.dump(vad_rows, f, ensure_ascii=False, indent=2)
    for fn in ['1_7.wav', '8_7.wav']:
        print('VAD 示例:', [x for x in vad_rows if x['file'] == fn][0])

    # 4) 可选：对照实验
    if args.ablation:
        print('\n==== 对照实验 ====')
        ablation = {}
        for name, use_vad, n_comp, cmvn in [
            ('no_vad_ncomp4', False, 4, False),
            ('vad_ncomp3', True, 3, False),
            ('vad_ncomp4', True, 4, False),
            ('vad_ncomp5', True, 5, False),
            ('vad_ncomp6', True, 6, False),
            ('vad_ncomp4_cmvn', True, 4, True),
        ]:
            sam = collect_dataset(wav_dir, use_vad=use_vad)
            md = train_models(sam, n_comp=n_comp, seed=42, cmvn=cmvn)
            rec, _, ac = evaluate(sam, md, cmvn=cmvn)
            ablation[name] = dict(use_vad=use_vad, n_comp=n_comp, cmvn=cmvn,
                                  accuracy=ac, n_correct=int(round(ac * len(rec))),
                                  errors=[(r['file'], r['true'], r['pred'])
                                          for r in rec if not r['correct']])
            print(f"{name:<18} 识别率={ac * 100:.1f}% ({ablation[name]['n_correct']}/20) "
                  f"误识={ablation[name]['errors']}")
        with open(os.path.join(out_dir, 'ablation.json'), 'w', encoding='utf-8') as f:
            json.dump(ablation, f, ensure_ascii=False, indent=2)

    print('\n结果已保存到:', out_dir)


if __name__ == '__main__':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass
    main()