# -*- coding: utf-8 -*-
"""
语音信号处理 · 实验3
基于 K 近邻（KNN）分类算法的语音情感识别
=====================================================================
实验内容
1. 读取 5 类情感（fear / happy / neutral / sadness / anger）各 50 条语音
   的 140 维特征（韵律 18 维 + 共振峰 18 维 + MFCC 104 维）；
2. 按任务书复现“单次随机划分（180 训练 / 70 测试）+ K=9”的 KNN 分类，
   输出混淆矩阵与各类 Precision / Recall / F1；
3. 重复分层 5 折交叉验证（5 折 × 10 次）扫描 K=1..30，
   绘制准确率均值 ± 标准差曲线，并同时给出训练集准确率以说明过拟合；
4. 特征消融：仅韵律、仅共振峰、仅 MFCC、全部拼接，分别扫描 K 并对比；
5. 拼接后的降维对比：z-score 标准化、PCA（多组维数）、LDA（4 维）；
6. 全部图表保存到 figs/，结果数据保存到 results/。

运行方式： python knn_speech_emotion.py
=====================================================================
"""

from __future__ import annotations

import json
import os
import platform
import sys
import time
import warnings

import numpy as np
from scipy.io import loadmat
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

import matplotlib

matplotlib.use("Agg")  # 无界面环境下保存图片
import matplotlib.pyplot as plt
from matplotlib import font_manager

# --------------------------------------------------------------------------
# 全局配置
# --------------------------------------------------------------------------
SEED = 42                 # 单次划分与交叉验证的随机种子
K_BASELINE = 9            # 任务书给定的 K
K_LIST = list(range(1, 31))  # K 值扫描范围
N_SPLITS, N_REPEATS = 5, 10  # 重复分层交叉验证：5 折 × 10 次

HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, "figs")
RES_DIR = os.path.join(HERE, "results")

# 与 featvector.m 的输出顺序严格对应：
#   第 1-7   维：短时能量统计量（max/min/mean/var/shimmer/回归系数/平方误差）
#   第 8     维：0-250 Hz 低频能量占比
#   第 9-14  维：基音频率统计量（max/min/mean/var/jitter1/jitter2）
#   第 15-18 维：相邻帧基频差 dF 的统计量
#   第 19-36 维：前三共振峰 F1/F2/F3 的统计量 + F2R
#   第 37-140维：13 维 MFCC + 13 维一阶差分，各取 max/min/mean/var
PROSODY_IDX = np.arange(0, 18)
FORMANT_IDX = np.arange(18, 36)
MFCC_IDX = np.arange(36, 140)

FEATURE_GROUPS = [
    ("韵律特征", PROSODY_IDX, "短时能量 7 + 低频能量比 1 + 基频 6 + 基频差分 4"),
    ("共振峰", FORMANT_IDX, "F1/F2/F3 的极值、均值、方差、抖动 + F2R 统计"),
    ("MFCC", MFCC_IDX, "13 维 MFCC + 13 维 ΔMFCC 的 max/min/mean/var"),
    ("韵律+共振峰", np.r_[PROSODY_IDX, FORMANT_IDX], "两类韵律级特征的拼接"),
    ("韵律+MFCC", np.r_[PROSODY_IDX, MFCC_IDX], "韵律与倒谱特征的拼接"),
    ("共振峰+MFCC", np.r_[FORMANT_IDX, MFCC_IDX], "共振峰与倒谱特征的拼接"),
    ("全部拼接", np.arange(0, 140), "三类特征直接拼接"),
]

CLASS_INFO = [
    ("A_fear", "fearVec", "恐惧"),
    ("F_happiness", "hapVec", "高兴"),
    ("N_neutral", "neutralVec", "中性"),
    ("T_sadness", "sadnessVec", "悲伤"),
    ("W_anger", "angerVec", "愤怒"),
]
CLASS_NAMES = [c[2] for c in CLASS_INFO]


# --------------------------------------------------------------------------
# 基础工具
# --------------------------------------------------------------------------
def setup_matplotlib() -> None:
    """中文字体与绘图风格。"""
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Arial Unicode MS"]:
        if name in available:
            plt.rcParams["font.family"] = "sans-serif"
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            break
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 200,
            "axes.grid": True,
            "grid.alpha": 0.30,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
        }
    )


def find_data_dir() -> str:
    """兼容脚本放在实验目录内 / 与实验数据同级两种位置。"""
    candidates = [
        os.path.join(HERE, "实验3数据", "实验3数据", "wavs"),
        os.path.join(os.path.dirname(HERE), "实验3数据", "实验3数据", "wavs"),
        os.path.join(HERE, "wavs"),
        os.path.join(os.path.dirname(HERE), "wavs"),
    ]
    for path in candidates:
        if os.path.isdir(path):
            return path
    raise FileNotFoundError("未找到 wavs 数据目录，请确认“实验3数据”文件夹的位置。")


def load_data(data_dir: str):
    """读取 5 个 .mat 特征文件，返回 (140, 250) 的特征矩阵与标签。"""
    mats = []
    for folder, key, _ in CLASS_INFO:
        path = os.path.join(data_dir, folder, folder + ".mat")
        mats.append(loadmat(path)[key].astype(np.float64))
    data = np.hstack(mats)  # 与任务书一致：每一列是一个样本
    n_per_class = data.shape[1] // len(CLASS_INFO)
    y = np.repeat(np.arange(len(CLASS_INFO)), n_per_class)
    return data, y


def import_get_most_label():
    """优先使用实验提供的 SpeechEmo.get_most_label（保持与任务书一致）。"""
    sys.path.insert(0, os.path.dirname(HERE))
    try:
        from SpeechEmo import get_most_label  # noqa: WPS433

        return get_most_label
    except Exception as exc:  # 缺少 seaborn 等依赖时回退到等价实现
        warnings.warn(f"导入 SpeechEmo 失败（{exc}），使用内置等价实现。")

        def get_most_label(result):
            rst = {}
            for r in result:
                rst[r] = rst.get(r, 0) + 1
            return sorted(rst.items(), key=lambda kv: kv[1], reverse=True)[0][0]

        return get_most_label


def pairwise_distances(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """欧氏距离矩阵：A (n,d)，B (m,d) -> (n,m)。"""
    a2 = np.einsum("ij,ij->i", A, A)[:, None]
    b2 = np.einsum("ij,ij->i", B, B)[None, :]
    d2 = a2 + b2 - 2.0 * (A @ B.T)
    np.maximum(d2, 0.0, out=d2)
    return np.sqrt(d2, out=d2)


def knn_predict(X_train, y_train, X_test, K, get_most_label) -> np.ndarray:
    """手写 KNN：欧氏距离 + K 近邻多数投票。"""
    dist = pairwise_distances(X_test, X_train)
    order = np.argsort(dist, axis=1, kind="stable")
    return np.array([get_most_label(y_train[order[i, :K]]) for i in range(X_test.shape[0])])


def classification_metrics(y_true, y_pred) -> dict:
    labels = list(range(len(CLASS_INFO)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    acc = float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))
    per_class = []
    for i in labels:
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum()) - tp
        fn = int(cm[i, :].sum()) - tp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class.append(
            {
                "class": CLASS_NAMES[i],
                "support": int(cm[i, :].sum()),
                "correct": tp,
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
        )
    return {
        "cm": cm,
        "accuracy": acc,
        "macro_f1": float(np.mean([c["f1"] for c in per_class])),
        "micro_f1": float(f1_score(y_true, y_pred, average="micro")),
        "per_class": per_class,
    }


def print_metrics(tag: str, metrics: dict) -> None:
    print(f"\n[{tag}]  accuracy = {metrics['accuracy']:.4f}   "
          f"macro-F1 = {metrics['macro_f1']:.4f}")
    print("  类别    样本数   正确数   Precision  Recall   F1")
    for c in metrics["per_class"]:
        print(f"  {c['class']:<4} {c['support']:>6} {c['correct']:>7} "
              f"{c['precision']:>10.4f} {c['recall']:>6.4f} {c['f1']:>6.4f}")
    print("  混淆矩阵（行=真实，列=预测）：")
    print(metrics["cm"])


# --------------------------------------------------------------------------
# 绘图
# --------------------------------------------------------------------------
def plot_confusion_matrix(cm, title, save_path):
    fig, ax = plt.subplots(figsize=(5.4, 4.8))
    ax.grid(False)
    im = ax.imshow(cm, cmap="Blues")
    vmax = cm.max()
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, str(cm[i, j]), ha="center", va="center",
                color="white" if cm[i, j] > 0.55 * vmax else "#1a1a1a",
                fontsize=10,
            )
    ax.set_xticks(range(len(CLASS_NAMES)))
    ax.set_yticks(range(len(CLASS_NAMES)))
    ax.set_xticklabels(CLASS_NAMES)
    ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("预测类别")
    ax.set_ylabel("真实类别")
    ax.set_title(title)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("样本数")
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_k_curve(ks, acc_mean, acc_std, tr_mean, tr_std, best_k, save_path):
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.errorbar(ks, acc_mean, yerr=acc_std, fmt="o-", ms=4.2, lw=1.6,
                capsize=3, color="#1f5fa9", label="测试准确率（均值±标准差）")
    ax.errorbar(ks, tr_mean, yerr=tr_std, fmt="s--", ms=3.4, lw=1.2,
                capsize=2.5, color="#b04a3a", alpha=0.85, label="训练准确率（均值±标准差）")
    ax.axvline(best_k, color="#2e8b57", lw=1.2, ls=":")
    ax.annotate(f"最优 K = {best_k}\n准确率 = {acc_mean[best_k - 1]:.2%}",
                xy=(best_k, acc_mean[best_k - 1]),
                xytext=(best_k + 2.2, acc_mean[best_k - 1] - 0.16),
                arrowprops=dict(arrowstyle="->", color="#2e8b57", lw=1.0),
                fontsize=9.5, color="#2e8b57")
    ax.set_xlabel("近邻数 K")
    ax.set_ylabel("准确率")
    ax.set_title("K 值对 KNN 分类准确率的影响（重复分层 5 折交叉验证，5×10 次）")
    ax.set_ylim(0, 1.02)
    ax.set_xticks(range(0, max(ks) + 1, 5))
    ax.legend(loc="lower left", fontsize=9)
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_ablation(rows, save_path):
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    x = np.arange(len(rows))
    values = [r["acc_mean"] for r in rows]
    errors = [r["acc_std"] for r in rows]
    palette = ["#8fb8de", "#f0b27a", "#7fb08a", "#a9c6e0", "#c7b3dc", "#d9c27e", "#5b7fa6"]
    bars = ax.bar(x, values, yerr=errors, capsize=3.5, width=0.62,
                  color=palette[: len(rows)], edgecolor="#333333", linewidth=0.6)
    for i, r in enumerate(rows):
        ax.text(i, r["acc_mean"] + r["acc_std"] + 0.012,
                f"K={r['best_k']}\n{r['acc_mean']:.2%}",
                ha="center", va="bottom", fontsize=8.6)
    ax.axhline(0.2, color="#999999", lw=1.0, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r['name']}\n({r['dim']} 维)" for r in rows], fontsize=9)
    ax.set_ylabel("交叉验证准确率")
    ax.set_ylim(0, 1.18)
    ax.set_title("特征消融：不同特征组合的最优 KNN 准确率（均值±标准差，虚线为 20% 随机猜测）",
                 pad=10)
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_dimreduce(rows, save_path):
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    pca_rows = [r for r in rows if r["family"] == "PCA"]
    x = [r["dim"] for r in pca_rows]
    ax.errorbar(x, [r["acc_mean"] for r in pca_rows],
                yerr=[r["acc_std"] for r in pca_rows],
                fmt="o-", color="#1f5fa9", capsize=3, ms=4.2, lw=1.5,
                label="PCA + KNN")
    ref = [r for r in rows if r["family"] == "原始"]
    if ref:
        ax.axhline(ref[0]["acc_mean"], color="#333333", lw=1.2, ls="--",
                   label=f"原始 140 维（{ref[0]['acc_mean']:.2%}）")
    lda = [r for r in rows if r["family"] == "LDA"][0]
    ax.errorbar([lda["dim"]], [lda["acc_mean"]], yerr=[lda["acc_std"]], fmt="D",
                color="#b04a3a", ms=6, capsize=3, label=f"LDA 4 维（{lda['acc_mean']:.2%}）")
    zsc = [r for r in rows if r["family"] == "z-score"][0]
    ax.errorbar([zsc["dim"]], [zsc["acc_mean"]], yerr=[zsc["acc_std"]], fmt="s",
                color="#2e8b57", ms=5, capsize=3,
                label=f"z-score 140 维（{zsc['acc_mean']:.2%}）")
    ax.set_xlabel("降维后的特征维数")
    ax.set_ylabel("交叉验证准确率")
    ax.set_title("拼接特征降维前后对比（PCA / LDA，K 取各配置最优值）")
    ax.set_ylim(0, 1.0)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------
# 交叉验证
# --------------------------------------------------------------------------
def make_folds(y):
    rskf = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS,
                                   random_state=0)
    return list(rskf.split(np.zeros(len(y)), y))


def cv_sweep(X, y, ks, folds, get_most_label, reducer=None, with_train=False):
    """在给定折上扫描 K，返回测试准确率/宏F1（可选训练准确率），形状 (折数, K数)。"""
    acc = np.zeros((len(folds), len(ks)))
    f1m = np.zeros((len(folds), len(ks)))
    acc_tr = np.zeros_like(acc) if with_train else None
    for fi, (tr, te) in enumerate(folds):
        Xtr, Xte = X[tr], X[te]
        if reducer is not None:
            Xtr, Xte = reducer(Xtr, y[tr], Xte)
        ytr, yte = y[tr], y[te]

        D = pairwise_distances(Xte, Xtr)
        order = np.argsort(D, axis=1, kind="stable")
        Dtr = order_tr = None
        if with_train:
            Dtr = pairwise_distances(Xtr, Xtr)
            order_tr = np.argsort(Dtr, axis=1, kind="stable")

        for ki, K in enumerate(ks):
            pred = np.array([get_most_label(ytr[order[i, :K]]) for i in range(len(te))])
            acc[fi, ki] = np.mean(pred == yte)
            f1m[fi, ki] = f1_score(yte, pred, average="macro")
            if with_train:
                pred_tr = np.array([get_most_label(ytr[order_tr[i, :K]])
                                    for i in range(len(tr))])
                acc_tr[fi, ki] = np.mean(pred_tr == ytr)
    return acc, f1m, acc_tr


def summarize(acc, f1m, ks):
    i = int(np.argmax(acc.mean(axis=0)))
    return {
        "best_k": int(ks[i]),
        "acc_mean": float(acc.mean(axis=0)[i]),
        "acc_std": float(acc.std(axis=0, ddof=1)[i]),
        "f1_mean": float(f1m.mean(axis=0)[i]),
        "f1_std": float(f1m.std(axis=0, ddof=1)[i]),
        "acc_mean_curve": acc.mean(axis=0),
        "acc_std_curve": acc.std(axis=0, ddof=1),
        "f1_mean_curve": f1m.mean(axis=0),
    }


# --------------------------------------------------------------------------
# 降维器（在训练折内 fit，避免信息泄漏）
# --------------------------------------------------------------------------
def make_pca_reducer(n_components):
    def reducer(Xtr, ytr, Xte):
        scaler = StandardScaler().fit(Xtr)
        pca = PCA(n_components=n_components, random_state=0).fit(scaler.transform(Xtr))
        return pca.transform(scaler.transform(Xtr)), pca.transform(scaler.transform(Xte))

    return reducer


def make_lda_reducer(n_components=4):
    def reducer(Xtr, ytr, Xte):
        scaler = StandardScaler().fit(Xtr)
        lda = LinearDiscriminantAnalysis(n_components=n_components).fit(
            scaler.transform(Xtr), ytr)
        return lda.transform(scaler.transform(Xtr)), lda.transform(scaler.transform(Xte))

    return reducer


def zscore_reducer(Xtr, ytr, Xte):
    scaler = StandardScaler().fit(Xtr)
    return scaler.transform(Xtr), scaler.transform(Xte)


def oof_predictions(X, y, K, get_most_label, reducer=None):
    """单次分层 5 折的袋外预测，用于绘制整份数据上的混淆矩阵。"""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    pred = np.zeros_like(y)
    for tr, te in skf.split(X, y):
        Xtr, Xte = X[tr], X[te]
        if reducer is not None:
            Xtr, Xte = reducer(Xtr, y[tr], Xte)
        pred[te] = knn_predict(Xtr, y[tr], Xte, K, get_most_label)
    return pred


# --------------------------------------------------------------------------
# 主流程
# --------------------------------------------------------------------------
def main() -> None:
    t0 = time.time()
    os.makedirs(FIG_DIR, exist_ok=True)
    os.makedirs(RES_DIR, exist_ok=True)
    setup_matplotlib()
    get_most_label = import_get_most_label()

    print("=" * 74)
    print("语音信号处理 · 实验3  基于 KNN 的语音情感识别")
    print("=" * 74)
    print(f"Python {platform.python_version()} | NumPy {np.__version__} | "
          f"scikit-learn {__import__('sklearn').__version__}")

    data_dir = find_data_dir()
    data, y = load_data(data_dir)
    print(f"数据目录：{data_dir}")
    print(f"特征矩阵：{data.shape}（140 维 × 250 样本），类别分布："
          f"{np.bincount(y).tolist()}")

    # ---------------- 1. 基线：单次随机划分，K=9 ----------------
    rng = np.random.RandomState(SEED)
    perm = rng.permutation(data.shape[1])
    train_idx, test_idx = perm[:180], perm[180:]
    X_train, y_train = data[:, train_idx].T, y[train_idx]
    X_test, y_test = data[:, test_idx].T, y[test_idx]

    pred = knn_predict(X_train, y_train, X_test, K_BASELINE, get_most_label)
    metrics = classification_metrics(y_test, pred)
    print_metrics(f"基线：180/70 单次划分，K={K_BASELINE}", metrics)

    sk_pred = KNeighborsClassifier(n_neighbors=K_BASELINE).fit(X_train, y_train).predict(X_test)
    n_diff = int(np.sum(pred != sk_pred))
    if n_diff == 0:
        concur = "完全一致"
    else:
        tie_only = True
        dist = pairwise_distances(X_test, X_train)
        for i in np.where(pred != sk_pred)[0]:
            neigh = y_train[np.argsort(dist[i], kind="stable")[:K_BASELINE]]
            counts = np.bincount(neigh, minlength=len(CLASS_INFO))
            if int((counts == counts.max()).sum()) <= 1:
                tie_only = False
        concur = (f"{len(pred) - n_diff}/{len(pred)} 个预测一致，差异 {n_diff} 个"
                  + ("，均出现在近邻票数并列时（手写实现按最近邻类别优先，"
                     "sklearn 按类别编号较小者优先）" if tie_only else ""))
    print(f"手写 KNN 与 sklearn 交叉核对：{concur}")

    plot_confusion_matrix(
        metrics["cm"],
        f"基线 KNN 混淆矩阵（K={K_BASELINE}，单次划分 180/70）",
        os.path.join(FIG_DIR, "fig4_baseline_cm.png"),
    )

    # ---------------- 2. K 值扫描（重复分层 5 折交叉验证） ----------------
    folds = make_folds(y)
    print(f"\n交叉验证：{N_SPLITS} 折 × {N_REPEATS} 次 = {len(folds)} 折，K=1..{max(K_LIST)}")
    acc, f1m, acc_tr = cv_sweep(data.T.copy(), y, K_LIST, folds, get_most_label,
                                with_train=True)
    k_summary = summarize(acc, f1m, K_LIST)
    print(f"最优 K = {k_summary['best_k']}，测试准确率 "
          f"{k_summary['acc_mean']:.4f} ± {k_summary['acc_std']:.4f}，"
          f"宏 F1 {k_summary['f1_mean']:.4f}")

    plot_k_curve(K_LIST, acc.mean(axis=0), acc.std(axis=0, ddof=1),
                 acc_tr.mean(axis=0), acc_tr.std(axis=0, ddof=1),
                 k_summary["best_k"], os.path.join(FIG_DIR, "fig1_k_curve.png"))

    with open(os.path.join(RES_DIR, "k_curve.csv"), "w", encoding="utf-8-sig") as f:
        f.write("K,test_acc_mean,test_acc_std,train_acc_mean,train_acc_std,macro_f1_mean\n")
        for i, K in enumerate(K_LIST):
            f.write(f"{K},{acc[:, i].mean():.6f},{acc[:, i].std(ddof=1):.6f},"
                    f"{acc_tr[:, i].mean():.6f},{acc_tr[:, i].std(ddof=1):.6f},"
                    f"{f1m[:, i].mean():.6f}\n")

    # ---------------- 3. 特征消融 ----------------
    print("\n特征消融实验（各特征组独立扫描 K）")
    ablation_rows = []
    for name, idx, _desc in FEATURE_GROUPS:
        Xg = data[idx, :].T.copy()
        a, f1g, _ = cv_sweep(Xg, y, K_LIST, folds, get_most_label)
        s = summarize(a, f1g, K_LIST)
        row = {"name": name, "dim": Xg.shape[1], **s}
        ablation_rows.append(row)
        print(f"  {name:<8}({Xg.shape[1]:>3} 维) 最优 K={s['best_k']:>2}  "
              f"准确率 {s['acc_mean']:.4f} ± {s['acc_std']:.4f}  "
              f"宏F1 {s['f1_mean']:.4f}")

    with open(os.path.join(RES_DIR, "ablation.csv"), "w", encoding="utf-8-sig") as f:
        f.write("feature_set,dim,K,acc_mean,acc_std,macro_f1_mean,macro_f1_std\n")
        for row in ablation_rows:
            for i, K in enumerate(K_LIST):
                f.write(f"{row['name']},{row['dim']},{K},"
                        f"{row['acc_mean_curve'][i]:.6f},"
                        f"{row['acc_std_curve'][i]:.6f},"
                        f"{row['f1_mean_curve'][i]:.6f},-\n")

    plot_ablation(ablation_rows, os.path.join(FIG_DIR, "fig2_ablation.png"))

    # ---------------- 4. 拼接后降维 ----------------
    print("\n拼接特征降维对比（PCA / LDA / z-score）")
    dim_rows = []
    pca_dims = [5, 10, 15, 20, 30, 40, 60, 80, 100]
    for n in pca_dims:
        a, f1p, _ = cv_sweep(data.T.copy(), y, K_LIST, folds, get_most_label,
                             reducer=make_pca_reducer(n))
        s = summarize(a, f1p, K_LIST)
        dim_rows.append({"family": "PCA", "name": f"PCA-{n}", "dim": n, **s})
        print(f"  PCA  {n:>3} 维  最优 K={s['best_k']:>2}  准确率 "
              f"{s['acc_mean']:.4f} ± {s['acc_std']:.4f}")

    a, f1l, _ = cv_sweep(data.T.copy(), y, K_LIST, folds, get_most_label,
                         reducer=make_lda_reducer(4))
    s = summarize(a, f1l, K_LIST)
    dim_rows.append({"family": "LDA", "name": "LDA-4", "dim": 4, **s})
    print(f"  LDA    4 维  最优 K={s['best_k']:>2}  准确率 "
          f"{s['acc_mean']:.4f} ± {s['acc_std']:.4f}")

    a, f1z, _ = cv_sweep(data.T.copy(), y, K_LIST, folds, get_most_label,
                         reducer=zscore_reducer)
    s = summarize(a, f1z, K_LIST)
    dim_rows.append({"family": "z-score", "name": "z-score", "dim": 140, **s})
    print(f"  z-score 140 维  最优 K={s['best_k']:>2}  准确率 "
          f"{s['acc_mean']:.4f} ± {s['acc_std']:.4f}")

    full_row = ablation_rows[-1]
    dim_rows.append({"family": "原始", "name": "原始-140", "dim": 140,
                     "best_k": full_row["best_k"], "acc_mean": full_row["acc_mean"],
                     "acc_std": full_row["acc_std"], "f1_mean": full_row["f1_mean"],
                     "f1_std": full_row["f1_std"]})

    with open(os.path.join(RES_DIR, "dimreduce.csv"), "w", encoding="utf-8-sig") as f:
        f.write("method,dim,best_K,acc_mean,acc_std,macro_f1_mean,macro_f1_std\n")
        for row in dim_rows:
            f.write(f"{row['name']},{row['dim']},{row['best_k']},"
                    f"{row['acc_mean']:.6f},{row['acc_std']:.6f},"
                    f"{row['f1_mean']:.6f},{row['f1_std']:.6f}\n")

    plot_dimreduce(dim_rows, os.path.join(FIG_DIR, "fig3_dimreduce.png"))

    # ---------------- 5. 最优模型混淆矩阵 ----------------
    # 在“消融”和“降维”两组候选中按交叉验证均值选最优
    candidates = []
    for row in ablation_rows:
        candidates.append({"name": row["name"], "dim": row["dim"],
                           "best_k": row["best_k"], "acc": row["acc_mean"],
                           "reducer": None, "source": "ablation"})
    for row in dim_rows:
        if row["family"] == "PCA":
            reducer = make_pca_reducer(row["dim"])
        elif row["family"] == "LDA":
            reducer = make_lda_reducer(4)
        elif row["family"] == "z-score":
            reducer = zscore_reducer
        else:
            reducer = None
        candidates.append({"name": row["name"], "dim": row["dim"],
                           "best_k": row["best_k"], "acc": row["acc_mean"],
                           "reducer": reducer, "source": "dimreduce"})
    best = max(candidates, key=lambda c: c["acc"])
    print(f"\n综合最优模型：{best['name']}（{best['dim']} 维），K={best['best_k']}，"
          f"交叉验证准确率 {best['acc']:.4f}")

    oof = oof_predictions(data.T.copy(), y, best["best_k"], get_most_label,
                          reducer=best["reducer"])
    best_metrics = classification_metrics(y, oof)
    print_metrics("最优模型 5 折袋外预测（250 个样本）", best_metrics)
    plot_confusion_matrix(
        best_metrics["cm"],
        f"最优模型混淆矩阵（{best['name']}，K={best['best_k']}，5 折袋外预测）",
        os.path.join(FIG_DIR, "fig5_best_cm.png"),
    )

    # ---------------- 6. 保存汇总 ----------------
    summary = {
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "sklearn": __import__("sklearn").__version__,
        },
        "data": {"shape": list(data.shape), "per_class": np.bincount(y).tolist(),
                 "seed": SEED},
        "baseline": {
            "K": K_BASELINE,
            "n_train": 180, "n_test": 70,
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "per_class": metrics["per_class"],
            "sklearn_diff_count": n_diff,
        },
        "k_sweep": {k: v for k, v in k_summary.items()
                    if k not in ("acc_mean_curve", "acc_std_curve", "f1_mean_curve")},
        "ablation": [{k: v for k, v in r.items()
                      if k not in ("acc_mean_curve", "acc_std_curve", "f1_mean_curve")}
                     for r in ablation_rows],
        "dimreduce": [{k: v for k, v in r.items()
                       if k not in ("acc_mean_curve", "acc_std_curve", "f1_mean_curve")}
                      for r in dim_rows],
        "best_model": {"name": best["name"], "dim": best["dim"], "K": best["best_k"],
                       "cv_accuracy": best["acc"],
                       "oof_accuracy": best_metrics["accuracy"],
                       "oof_macro_f1": best_metrics["macro_f1"]},
    }
    with open(os.path.join(RES_DIR, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # 文本版小结，便于直接粘贴进报告
    with open(os.path.join(RES_DIR, "summary.txt"), "w", encoding="utf-8") as f:
        f.write("实验3 KNN 语音情感识别 · 结果小结\n")
        f.write(f"数据：{data.shape[0]} 维特征 × {data.shape[1]} 样本，5 类各 50 条\n")
        f.write(f"基线（180/70 单次划分，K=9）：准确率 {metrics['accuracy']:.4f}，"
                f"宏 F1 {metrics['macro_f1']:.4f}\n")
        f.write(f"K 扫描最优：K={k_summary['best_k']}，准确率 {k_summary['acc_mean']:.4f}"
                f" ± {k_summary['acc_std']:.4f}\n")
        for row in ablation_rows:
            f.write(f"  {row['name']}({row['dim']}维)：K={row['best_k']}，"
                    f"{row['acc_mean']:.4f} ± {row['acc_std']:.4f}\n")
        for row in dim_rows:
            f.write(f"  {row['name']}({row['dim']}维)：K={row['best_k']}，"
                    f"{row['acc_mean']:.4f} ± {row['acc_std']:.4f}\n")
        f.write(f"综合最优：{best['name']}，K={best['best_k']}，"
                f"CV {best['acc']:.4f}，袋外 {best_metrics['accuracy']:.4f}\n")

    print(f"\n图表输出：{FIG_DIR}")
    print(f"数据输出：{RES_DIR}")
    print(f"总耗时：{time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()