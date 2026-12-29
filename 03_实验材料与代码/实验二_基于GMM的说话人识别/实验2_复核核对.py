# -*- coding: utf-8 -*-
"""
实验2 复核核对脚本（不改动原结果，只做独立复跑与一致性比对）
----------------------------------------------------------------
核对内容：
  1. 重新读取全部 wav、重新调用 SpeakerReg.getMFCC 提取特征，核对帧数与上次记录一致；
  2. 重新训练 K=4 的 5 个 GMM（random_state=42），核对：
       - 整体识别率、混淆矩阵、逐条识别结果；
       - 18×5 总对数似然矩阵（与上次保存值逐元素比对）；
       - 用 GMM 参数（weights_/means_/covariances_）手算每帧对数似然并求和，与 sklearn
         score_samples 的结果比对，独立验证打分环节；
       - 按任务书写法 gmm.score(vector).sum() 复算，核对 argmax 是否一致；
       - 重新加载上次保存的 models_K4/*.gmm 对同一测试特征打分，核对结果一致；
  3. 重新跑 n_components=1,2,4,8,16,32 全流程，核对识别率与混淆矩阵。
输出：实验结果/复核核对记录.txt（并打印到屏幕）
"""
import json
import pickle
import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from SpeakerReg import getMFCC                      # noqa: E402
from scipy.io.wavfile import read                   # noqa: E402
from scipy.special import logsumexp                 # noqa: E402
from sklearn.mixture import GaussianMixture         # noqa: E402

DATA = HERE / "实验2数据" / "data"
OUT = HERE / "实验结果"
SPEAKERS = ["SX1", "SX2", "SX3", "SX4", "SX5"]
K_LIST = [1, 2, 4, 8, 16, 32]
SEED = 42

LOG = []


def log(s=""):
    print(s)
    LOG.append(s)


def manual_total_ll(gmm, X):
    """不依赖 sklearn.score_samples，直接用 GMM 参数手算总对数似然（diag 协方差）。"""
    var = gmm.covariances_              # (K, D)
    means = gmm.means_                  # (K, D)
    w = gmm.weights_                    # (K,)
    diff = X[:, None, :] - means[None, :, :]          # (T, K, D)
    log_comp = -0.5 * (np.sum(np.log(2 * np.pi * var), axis=1)[None, :]
                       + np.sum(diff ** 2 / var[None, :, :], axis=2))   # (T, K)
    log_joint = np.log(w)[None, :] + log_comp         # (T, K)
    return float(logsumexp(log_joint, axis=1).sum())


def main():
    t0 = time.time()
    saved = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    log("=" * 72)
    log("实验2 复核核对记录")
    log("=" * 72)
    log("复核方式：从 wav 读取与特征提取开始，全新训练/测试一遍，与上次结果逐项比对。")
    log("")

    # ---------- 1. 特征提取复跑 ----------
    train_files = sorted((DATA / "mytrain").glob("*.wav"))
    test_files = sorted((DATA / "mytest").glob("*.wav"))
    train_feats, test_feats, test_names, true_spk = {}, {}, [], []
    for p in train_files:
        sr, audio = read(str(p))
        train_feats[p.stem.split("__")[0]] = getMFCC(audio, sr)
    for p in test_files:
        sr, audio = read(str(p))
        test_feats[p.name] = getMFCC(audio, sr)
        test_names.append(p.name)
        true_spk.append("SX" + p.stem.split("_")[0][2:])

    saved_train = saved["meta"]["train_files"]
    saved_test = {d["file"]: d for d in saved["meta"]["test_info"]}
    feat_ok = True
    for spk in SPEAKERS:
        if train_feats[spk].shape[0] != saved_train[spk]["frames"] or train_feats[spk].shape[1] != saved["meta"]["feature_dim"]:
            feat_ok = False
    for name in test_names:
        if test_feats[name].shape[0] != saved_test[name]["frames"] or test_feats[name].shape[1] != saved["meta"]["feature_dim"]:
            feat_ok = False
    log("[1] 特征提取复跑")
    log(f"    训练特征: {[(s, train_feats[s].shape) for s in SPEAKERS]}")
    log(f"    测试特征: 共 {len(test_names)} 条，帧数 {min(v.shape[0] for v in test_feats.values())}~{max(v.shape[0] for v in test_feats.values())}，维度 {saved['meta']['feature_dim']}")
    log(f"    与上次记录的帧数/维度是否完全一致: {'是' if feat_ok else '否 ✗'}")
    log("")

    # ---------- 2. 基线 K=4 复跑 ----------
    k = 4
    models = {}
    for spk in SPEAKERS:
        gmm = GaussianMixture(n_components=k, max_iter=500, covariance_type="diag",
                              n_init=3, random_state=SEED)
        gmm.fit(train_feats[spk])
        models[spk] = gmm

    total_ll = np.zeros((len(test_names), 5))
    mean_ll = np.zeros((len(test_names), 5))
    taskbook_ll = np.zeros((len(test_names), 5))     # 任务书写法 gmm.score(vector).sum()
    manual_ll = np.zeros((len(test_names), 5))
    for i, name in enumerate(test_names):
        vec = test_feats[name]
        for j, spk in enumerate(SPEAKERS):
            total_ll[i, j] = models[spk].score_samples(vec).sum()
            mean_ll[i, j] = models[spk].score(vec)
            taskbook_ll[i, j] = np.array(models[spk].score(vec)).sum()
            manual_ll[i, j] = manual_total_ll(models[spk], vec)

    pred_idx = total_ll.argmax(axis=1)
    pred = [SPEAKERS[j] for j in pred_idx]
    cm = np.zeros((5, 5), dtype=int)
    for i in range(len(test_names)):
        cm[SPEAKERS.index(true_spk[i]), pred_idx[i]] += 1
    correct = int(np.trace(cm))
    acc = correct / len(test_names)

    # 与上次保存值比对
    saved_rows = saved["baseline"]["test_rows"]
    saved_total = np.array([r["total_ll"] for r in saved_rows])
    saved_mean = np.array([r["mean_ll"] for r in saved_rows])
    saved_cm = np.array(saved["baseline"]["confusion_matrix"])
    saved_pred = [r["pred_speaker"] for r in saved_rows]
    saved_order_ok = [r["file"] for r in saved_rows] == test_names
    diff_total = np.abs(total_ll - saved_total).max()
    diff_mean = np.abs(mean_ll - saved_mean).max()
    cm_equal = np.array_equal(cm, saved_cm)
    pred_equal = pred == saved_pred
    acc_equal = abs(acc - saved["baseline"]["overall_accuracy"]) < 1e-12

    log("[2] 基线 K=4 独立复跑（random_state=42）")
    log(f"    复跑识别率: {correct}/{len(test_names)} = {acc*100:.4f}%（上次: {saved['baseline']['n_correct']}/{saved['baseline']['n_total']} = {saved['baseline']['overall_accuracy']*100:.4f}%）")
    log("    复跑混淆矩阵:")
    for row in cm:
        log("      " + " ".join(f"{v:2d}" for v in row))
    log(f"    混淆矩阵与上次一致: {'是' if cm_equal else '否 ✗'}")
    log(f"    逐条识别结果与上次一致: {'是' if pred_equal else '否 ✗'}")
    log(f"    总对数似然 18×5 矩阵最大绝对差: {diff_total:.6g}（上次保存值保留 2 位小数）")
    log(f"    帧平均对数似然最大绝对差: {diff_mean:.6g}")
    log(f"    总得分与帧平均得分×帧数 的最大差: {np.abs(total_ll - mean_ll * np.array([test_feats[n].shape[0] for n in test_names])[:, None]).max():.6g}")
    log("")

    # 独立手算校验
    log("[3] 打分环节独立校验")
    log(f"    sklearn score_samples 逐帧求和 vs 用 weights_/means_/covariances_ 手算高斯混合对数密度:")
    log(f"    两种算法总对数似然最大绝对差: {np.abs(total_ll - manual_ll).max():.6g}")
    log(f"    argmax 是否完全一致: {'是' if np.array_equal(total_ll.argmax(1), manual_ll.argmax(1)) else '否 ✗'}")
    log(f"    任务书写法 gmm.score(x).sum() 复算值与 score(x) 最大差: {np.abs(taskbook_ll - mean_ll).max():.6g}")
    log(f"    任务书写法 argmax 是否与总分 argmax 一致: {'是' if np.array_equal(taskbook_ll.argmax(1), total_ll.argmax(1)) else '否 ✗'}")
    log("")

    # ---------- 4. 用上次保存的模型复打分 ----------
    log("[4] 重新加载上次保存的 models_K4/*.gmm 对本次特征复打分")
    saved_models = {}
    for spk in SPEAKERS:
        with open(OUT / f"models_K{k}" / f"{spk}.gmm", "rb") as f:
            saved_models[spk] = pickle.load(f)
    ll_from_saved = np.zeros((len(test_names), 5))
    for i, name in enumerate(test_names):
        for j, spk in enumerate(SPEAKERS):
            ll_from_saved[i, j] = saved_models[spk].score_samples(test_feats[name]).sum()
    log(f"    用旧模型打分与本次新模型打分的最大绝对差: {np.abs(ll_from_saved - total_ll).max():.6g}")
    log(f"    识别结果是否一致: {'是' if np.array_equal(ll_from_saved.argmax(1), pred_idx) else '否 ✗'}")
    log("")

    # ---------- 5. n_components 扫描复跑 ----------
    log("[5] n_components 扫描独立复跑（1,2,4,8,16,32，random_state=42）")
    sweep_all_equal = True
    for K in K_LIST:
        ms = {}
        for spk in SPEAKERS:
            g = GaussianMixture(n_components=K, max_iter=500, covariance_type="diag",
                                n_init=3, random_state=SEED)
            g.fit(train_feats[spk])
            ms[spk] = g
        llk = np.zeros((len(test_names), 5))
        for i, name in enumerate(test_names):
            for j, spk in enumerate(SPEAKERS):
                llk[i, j] = ms[spk].score_samples(test_feats[name]).sum()
        pi = llk.argmax(axis=1)
        cmk = np.zeros((5, 5), dtype=int)
        for i in range(len(test_names)):
            cmk[SPEAKERS.index(true_spk[i]), pi[i]] += 1
        ok = int(np.trace(cmk))
        saved_rec = next(r for r in saved["sweep"] if r["n_components"] == K)
        same = (ok == saved_rec["n_correct"]) and np.array_equal(cmk, np.array(saved_rec["confusion_matrix"]))
        sweep_all_equal &= same
        log(f"    K={K:2d}: 复跑 {ok}/18 = {ok/18*100:.2f}% | 上次 {saved_rec['n_correct']}/18 = {saved_rec['overall_accuracy']*100:.2f}% | 混淆矩阵一致: {'是' if same else '否 ✗'}")
    log("")

    # ---------- 6. 复核结论 ----------
    all_ok = feat_ok and cm_equal and pred_equal and acc_equal and sweep_all_equal \
        and np.abs(total_ll - manual_ll).max() < 1e-6 and np.abs(total_ll - saved_total).max() < 0.006
    log("=" * 72)
    log(f"复核结论: {'全部一致，上次结果可复现（最大数值偏差仅来自保存时四舍五入）' if all_ok else '存在不一致，请检查 ✗'}")
    log(f"复核耗时: {time.time()-t0:.2f} s")
    log("=" * 72)
    (OUT / "复核核对记录.txt").write_text("\n".join(LOG), encoding="utf-8")


if __name__ == "__main__":
    main()