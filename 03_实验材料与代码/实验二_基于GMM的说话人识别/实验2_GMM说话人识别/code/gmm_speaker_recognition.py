# -*- coding: utf-8 -*-
"""
实验二：基于高斯混合模型（GMM）的说话人识别
------------------------------------------------
复现任务书流程，并完成实验分析所需的全部统计：
  1. 使用任务书给定的 SpeakerReg.getMFCC 提取 40 维特征（20 维 MFCC，含能量；20 维一阶差分）；
  2. 为 5 位说话人各训练一个对角协方差 GMM（基线 n_components=4）；
  3. 统计整体识别率、5×5 混淆矩阵、每条测试音频在 5 个模型上的对数似然得分与置信度；
  4. 将 n_components 依次取 1, 2, 4, 8, 16, 32，多次随机初始化重复，统计识别率变化。

输出：results/ 下的 csv / json / txt，figures/ 下的 png。
"""
from __future__ import annotations

import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io.wavfile import read
from sklearn.mixture import GaussianMixture
from sklearn.exceptions import ConvergenceWarning

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

BASE = Path(__file__).resolve().parents[2]
DATA = BASE / "实验2数据" / "data"
OUT = BASE / "实验2_GMM说话人识别"
RES = OUT / "results"
FIG = OUT / "figures"
RES.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

# 任务书提供的特征提取函数（原始 SpeakerReg.py，不改动）
sys.path.insert(0, str(BASE))
from SpeakerReg import getMFCC  # noqa: E402

SPEAKERS = ["S1", "S2", "S3", "S4", "S5"]
K_LIST = [1, 2, 4, 8, 16, 32]
N_SEEDS = 10
BASE_K = 4
BASE_SEED = 2  # 10 次随机初始化中识别率处于中位数的代表运行


def load_dataset():
    """返回训练集 {speaker: (feat, meta)} 与测试集列表。"""
    train = {}
    for s in range(1, 6):
        path = DATA / "mytrain" / f"SX{s}__nn.wav"
        sr, audio = read(str(path))
        feat = getMFCC(audio, sr)
        train[SPEAKERS[s - 1]] = {
            "path": str(path),
            "feature": feat.astype(np.float64),
            "sr": int(sr),
            "duration_s": len(audio) / sr,
            "n_frames": feat.shape[0],
            "n_dims": feat.shape[1],
            "rms": float(np.sqrt(np.mean(audio.astype(np.float64) ** 2))),
            "peak": int(np.max(np.abs(audio.astype(np.int32)))),
        }
    tests = []
    for s in range(1, 6):
        for i in range(1, 5):
            path = DATA / "mytest" / f"TX{s}_{i}__nn.wav"
            if not path.exists():
                continue
            sr, audio = read(str(path))
            feat = getMFCC(audio, sr)
            tests.append({
                "speaker": SPEAKERS[s - 1],
                "true_idx": s - 1,
                "file": path.name,
                "path": str(path),
                "feature": feat.astype(np.float64),
                "sr": int(sr),
                "duration_s": len(audio) / sr,
                "n_frames": feat.shape[0],
                "n_dims": feat.shape[1],
                "rms": float(np.sqrt(np.mean(audio.astype(np.float64) ** 2))),
                "peak": int(np.max(np.abs(audio.astype(np.int32)))),
            })
    # 按说话人、序号排序（TX1_1..TX5_2）
    tests.sort(key=lambda d: (d["true_idx"], d["file"]))
    return train, tests


def fit_models(train, n_components, seed, max_iter=500, n_init=3):
    models = {}
    for spk in SPEAKERS:
        gm = GaussianMixture(
            n_components=n_components,
            covariance_type="diag",
            max_iter=max_iter,
            n_init=n_init,
            random_state=seed,
            reg_covar=1e-6,
        )
        t0 = time.perf_counter()
        gm.fit(train[spk]["feature"])
        dt = time.perf_counter() - t0
        models[spk] = {"model": gm, "fit_time": dt}
    return models


def score_all(models, tests):
    """返回 (N_test, 5) 总对数似然矩阵（Σ_t log p(x_t|λ)）与每帧平均对数似然矩阵。"""
    ll_total = np.zeros((len(tests), len(SPEAKERS)))
    ll_mean = np.zeros((len(tests), len(SPEAKERS)))
    for j, spk in enumerate(SPEAKERS):
        gm = models[spk]["model"]
        for i, t in enumerate(tests):
            # gm.score = 每帧平均对数似然；总对数似然 = score * T
            s_mean = float(gm.score(t["feature"]))
            ll_mean[i, j] = s_mean
            ll_total[i, j] = s_mean * t["n_frames"]
    return ll_total, ll_mean


def softmax(x, axis=-1):
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims=True)


def metrics_from_cm(cm):
    """5×5 混淆矩阵（行=真实，列=预测）导出每类指标与整体指标。"""
    cm = np.asarray(cm, dtype=int)
    total = cm.sum()
    correct = np.trace(cm)
    rows = []
    for i, spk in enumerate(SPEAKERS):
        tp = cm[i, i]
        fn = cm[i].sum() - tp
        fp = cm[:, i].sum() - tp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append({
            "说话人": spk, "样本数": int(cm[i].sum()), "正确数": int(tp),
            "精确率": round(precision, 4), "召回率": round(recall, 4), "F1": round(f1, 4),
        })
    macro_f1 = float(np.mean([r["F1"] for r in rows]))
    return {
        "total": int(total), "correct": int(correct),
        "accuracy": correct / total if total else 0.0,
        "macro_f1": macro_f1, "per_class": rows,
    }


def run_baseline(train, tests):
    """基线：k=4，取 10 次随机初始化中处于中位数的 seed=BASE_SEED 作为主结果；
    另跑 N_SEEDS 个随机种子考察稳定性。"""
    # 主基线
    models = fit_models(train, BASE_K, seed=BASE_SEED)
    ll_total, ll_mean = score_all(models, tests)
    pred_idx = np.argmax(ll_total, axis=1)
    order = np.argsort(-ll_total, axis=1)
    post_total = softmax(ll_total, axis=1)
    post_mean = softmax(ll_mean, axis=1)

    rows = []
    for i, t in enumerate(tests):
        top1 = int(order[i, 0]); top2 = int(order[i, 1])
        row = {
            "文件": t["file"], "真实说话人": t["speaker"], "时长/s": round(t["duration_s"], 3),
            "帧数": t["n_frames"],
        }
        for j, spk in enumerate(SPEAKERS):
            row[f"LL_{spk}"] = round(ll_total[i, j], 2)
        for j, spk in enumerate(SPEAKERS):
            row[f"meanLL_{spk}"] = round(ll_mean[i, j], 4)
        row.update({
            "预测说话人": SPEAKERS[int(pred_idx[i])],
            "是否正确": bool(pred_idx[i] == t["true_idx"]),
            "第一名": SPEAKERS[top1], "第二名": SPEAKERS[top2],
            "总对数似然差(1-2)": round(ll_total[i, top1] - ll_total[i, top2], 2),
            "每帧对数似然差(1-2)": round(ll_mean[i, top1] - ll_mean[i, top2], 4),
            "后验概率(总LL)": round(post_total[i, top1], 6),
            "后验概率(每帧LL)": round(post_mean[i, top1], 4),
        })
        rows.append(row)
    df_ll = pd.DataFrame(rows)

    cm = np.zeros((5, 5), dtype=int)
    for i, t in enumerate(tests):
        cm[t["true_idx"], pred_idx[i]] += 1
    met = metrics_from_cm(cm)

    # 多随机种子稳定性
    seed_accs = []
    seed_cms = []
    seed_correct = []
    seed_err_rows = []
    for seed in range(N_SEEDS):
        m = fit_models(train, BASE_K, seed=seed)
        ll_t, _ = score_all(m, tests)
        p = np.argmax(ll_t, axis=1)
        cm_s = np.zeros((5, 5), dtype=int)
        for i, t in enumerate(tests):
            cm_s[t["true_idx"], p[i]] += 1
            if p[i] != t["true_idx"]:
                seed_err_rows.append({"seed": seed, "文件": t["file"], "真实": t["speaker"],
                                      "预测": SPEAKERS[int(p[i])]})
        seed_accs.append(float(np.trace(cm_s) / cm_s.sum()))
        seed_cms.append(cm_s)
        seed_correct.append(int(np.trace(cm_s)))
    pd.DataFrame(seed_err_rows).to_csv(RES / "seed_errors.csv", index=False, encoding="utf-8-sig")
    cm_mean = np.mean(np.array(seed_cms), axis=0)
    pd.DataFrame(np.round(cm_mean, 2), index=[f"真实_{s}" for s in SPEAKERS],
                 columns=[f"预测_{s}" for s in SPEAKERS]).to_csv(
        RES / "confusion_matrix_seed_mean.csv", encoding="utf-8-sig")

    # 特征/数据统计
    feat_rows = []
    for spk in SPEAKERS:
        d = train[spk]
        feat_rows.append({"集合": "训练", "说话人": spk, "文件": os.path.basename(d["path"]),
                          "采样率/Hz": d["sr"], "时长/s": round(d["duration_s"], 3),
                          "帧数": d["n_frames"], "特征维数": d["n_dims"],
                          "RMS": round(d["rms"], 1), "峰值": d["peak"]})
    for t in tests:
        feat_rows.append({"集合": "测试", "说话人": t["speaker"], "文件": t["file"],
                          "采样率/Hz": t["sr"], "时长/s": round(t["duration_s"], 3),
                          "帧数": t["n_frames"], "特征维数": t["n_dims"],
                          "RMS": round(t["rms"], 1), "峰值": t["peak"]})
    df_feat = pd.DataFrame(feat_rows)

    # 保存
    df_ll.to_csv(RES / "test_likelihoods.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(cm, index=[f"真实_{s}" for s in SPEAKERS],
                 columns=[f"预测_{s}" for s in SPEAKERS]).to_csv(
        RES / "confusion_matrix.csv", encoding="utf-8-sig")
    pd.DataFrame(met["per_class"]).to_csv(RES / "per_speaker_metrics.csv", index=False, encoding="utf-8-sig")
    df_feat.to_csv(RES / "dataset_stats.csv", index=False, encoding="utf-8-sig")

    # 模型统计（基线）：权重、有效分量数、训练对数似然、参数数目
    model_rows = []
    for spk in SPEAKERS:
        gm = models[spk]["model"]
        w = gm.weights_
        eff = float(1.0 / np.sum(w ** 2))
        model_rows.append({
            "说话人": spk, "训练帧数": train[spk]["n_frames"], "分量数": BASE_K,
            "训练每帧平均LL": round(float(gm.score(train[spk]["feature"])), 4),
            "权重": " / ".join(f"{x:.4f}" for x in w),
            "有效分量数(1/Σw²)": round(eff, 3),
            "最小权重": round(float(w.min()), 4),
            "拟合耗时/s": round(models[spk]["fit_time"], 3),
        })
    pd.DataFrame(model_rows).to_csv(RES / "baseline_model_stats.csv", index=False, encoding="utf-8-sig")

    np.save(RES / "baseline_ll_total.npy", ll_total)
    np.save(RES / "baseline_ll_mean.npy", ll_mean)
    np.save(RES / "baseline_cm.npy", cm)

    summary = {
        "baseline": {
            "n_components": BASE_K, "seed": BASE_SEED, "n_init": 3, "max_iter": 500,
            "covariance_type": "diag", "feature_dim": 40,
            "accuracy": met["accuracy"], "correct": met["correct"], "total": met["total"],
            "macro_f1": met["macro_f1"], "per_class": met["per_class"],
            "confusion_matrix": cm.tolist(),
            "confusion_matrix_seed_mean": np.round(cm_mean, 2).tolist(),
            "seed_accuracies": seed_accs,
            "seed_acc_mean": float(np.mean(seed_accs)),
            "seed_acc_std": float(np.std(seed_accs)),
            "seed_acc_std_sample": float(np.std(seed_accs, ddof=1)),
            "seed_acc_min": float(np.min(seed_accs)),
            "seed_acc_max": float(np.max(seed_accs)),
            "seed_correct_counts": seed_correct,
        },
        "train_sizes": {s: {"frames": train[s]["n_frames"], "duration_s": round(train[s]["duration_s"], 3)} for s in SPEAKERS},
        "test_sizes": [{"file": t["file"], "frames": t["n_frames"], "duration_s": round(t["duration_s"], 3)} for t in tests],
    }
    (RES / "baseline_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary, df_ll, cm, ll_total, ll_mean


def run_sweep(train, tests):
    """n_components = 1,2,4,8,16,32，每个配置跑 N_SEEDS 个随机种子。"""
    raw_rows = []
    detail = {}
    for k in K_LIST:
        for seed in range(N_SEEDS):
            models = fit_models(train, k, seed=seed)
            fit_times = [models[s]["fit_time"] for s in SPEAKERS]
            train_ll = [float(models[s]["model"].score(train[s]["feature"])) for s in SPEAKERS]
            ll_total, ll_mean = score_all(models, tests)
            pred = np.argmax(ll_total, axis=1)
            correct = int(np.sum(pred == np.array([t["true_idx"] for t in tests])))
            # 训练集上的后验/权重诊断
            eff_nums = [float(1.0 / np.sum(models[s]["model"].weights_ ** 2)) for s in SPEAKERS]
            min_vars = [float(np.min(models[s]["model"].covariances_)) for s in SPEAKERS]
            raw_rows.append({
                "分量数k": k, "seed": seed, "正确数": correct, "总数": len(tests),
                "识别率": correct / len(tests),
                "训练每帧平均LL": float(np.mean(train_ll)),
                "训练LL_最短话者": float(train_ll[SPEAKERS.index("S5")]),
                "平均有效分量数": float(np.mean(eff_nums)),
                "最小方差": float(np.min(min_vars)),
                "5模型拟合总耗时/s": float(np.sum(fit_times)),
            })
            detail[(k, seed)] = {"pred": pred.copy(), "ll_total": ll_total.copy(),
                                 "train_ll": train_ll, "eff": eff_nums}
            print(f"  k={k:2d} seed={seed:2d} acc={correct}/{len(tests)}={correct/len(tests):.4f} "
                  f"trainLL={np.mean(train_ll):.4f} eff={np.mean(eff_nums):.2f} "
                  f"time={np.sum(fit_times):.2f}s", flush=True)

    df_raw = pd.DataFrame(raw_rows)
    df_raw.to_csv(RES / "sweep_raw.csv", index=False, encoding="utf-8-sig")

    sum_rows = []
    for k in K_LIST:
        sub = df_raw[df_raw["分量数k"] == k]
        # 每种 k 的混淆矩阵（对 10 个种子的混淆矩阵求平均并四舍五入展示；另取与均值最接近的 seed）
        cms = []
        for seed in range(N_SEEDS):
            pred = detail[(k, seed)]["pred"]
            cm_s = np.zeros((5, 5), dtype=int)
            for i, t in enumerate(tests):
                cm_s[t["true_idx"], pred[i]] += 1
            cms.append(cm_s)
        cms = np.array(cms)
        cm_mean = cms.mean(axis=0)
        recalls = [float(cm_mean[j, j] / cm_mean[j].sum()) if cm_mean[j].sum() else 0.0 for j in range(5)]
        sum_rows.append({
            "分量数k": k,
            "识别率均值": round(float(sub["识别率"].mean()), 4),
            "识别率标准差": round(float(sub["识别率"].std(ddof=1)), 4),
            "识别率最小": round(float(sub["识别率"].min()), 4),
            "识别率最大": round(float(sub["识别率"].max()), 4),
            "正确数均值": round(float(sub["正确数"].mean()), 2),
            "训练每帧平均LL": round(float(sub["训练每帧平均LL"].mean()), 4),
            "训练LL_最短话者S5": round(float(sub["训练LL_最短话者"].mean()), 4),
            "平均有效分量数": round(float(sub["平均有效分量数"].mean()), 3),
            "拟合总耗时/s": round(float(sub["5模型拟合总耗时/s"].mean()), 3),
            **{f"S{j+1}召回率": round(recalls[j], 3) for j in range(5)},
            "混淆矩阵均值": np.round(cm_mean, 2).tolist(),
        })
    df_sum = pd.DataFrame(sum_rows)
    df_sum.to_csv(RES / "sweep_summary.csv", index=False, encoding="utf-8-sig")
    sweep_cm = {str(int(r["分量数k"])): r["混淆矩阵均值"] for _, r in df_sum.iterrows()}
    (RES / "sweep_confusions.json").write_text(json.dumps(sweep_cm, ensure_ascii=False, indent=2), encoding="utf-8")
    return df_raw, df_sum, detail


def main():
    t_start = time.time()
    print("加载数据并提取 40 维 MFCC...", flush=True)
    train, tests = load_dataset()
    for s in SPEAKERS:
        print(f"  {s}: {train[s]['n_frames']} 帧 × {train[s]['n_dims']} 维, 时长 {train[s]['duration_s']:.3f}s")
    for t in tests:
        print(f"  {t['file']}: {t['n_frames']} 帧, 时长 {t['duration_s']:.3f}s")
    print("\n[1] 基线 GMM (k=4)...", flush=True)
    summ, df_ll, cm, ll_total, ll_mean = run_baseline(train, tests)
    b = summ["baseline"]
    print(f"  基线识别率: {b['correct']}/{b['total']} = {b['accuracy']*100:.2f}%")
    print("  混淆矩阵:\n", cm)
    print("  10 个随机种子识别率:", b["seed_accuracies"])
    print(f"  seed mean±std: {b['seed_acc_mean']*100:.2f}% ± {b['seed_acc_std']*100:.2f}%")
    print(df_ll[["文件", "真实说话人", "预测说话人", "总对数似然差(1-2)", "后验概率(总LL)", "后验概率(每帧LL)"]].to_string(index=False))
    print("\n[2] n_components 扫描...", flush=True)
    df_raw, df_sum, detail = run_sweep(train, tests)
    print("\n扫描汇总:")
    print(df_sum.drop(columns=["混淆矩阵均值"]).to_string(index=False))
    print(f"\n总耗时 {time.time()-t_start:.1f}s")


if __name__ == "__main__":
    main()