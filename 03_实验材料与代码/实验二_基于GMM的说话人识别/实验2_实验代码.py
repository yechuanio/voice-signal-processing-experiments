# -*- coding: utf-8 -*-
"""
语音信号处理 实验2：基于高斯混合模型（GMM）的说话人识别
------------------------------------------------------------
流程与任务书一致：
  1. 读取 mytrain 下 5 个说话人的训练语音，用 SpeakerReg.getMFCC 提取 40 维特征
     （20 维 MFCC 含能量项 + 20 维一阶差分）；
  2. 每个说话人训练一个 GaussianMixture(n_components=4, max_iter=500,
     covariance_type='diag', n_init=3)；
  3. 对 mytest 下 18 条测试音频，在各说话人 GMM 上计算对数似然得分，
     取得分最大者为识别结果；
  4. 额外实验：n_components 依次取 1,2,4,8,16,32，重复训练与测试，统计识别率。

输出（均写入同目录下“实验结果/”）：
  - summary.json            全部原始结果（供绘图、写报告使用）
  - 对数似然得分_K4.csv     18 条测试音频在 5 个模型上的对数似然得分及置信度
  - 分量数扫描识别率.csv    n_components 与整体/分说话人识别率
  - models_K4/SX*.gmm       基线模型（pickle）
"""
import os
import sys
import json
import pickle
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from SpeakerReg import getMFCC                      # noqa: E402
from scipy.io.wavfile import read                   # noqa: E402
from sklearn.mixture import GaussianMixture         # noqa: E402

DATA_DIR = HERE / "实验2数据" / "data"
TRAIN_DIR = DATA_DIR / "mytrain"
TEST_DIR = DATA_DIR / "mytest"
OUT_DIR = HERE / "实验结果"
OUT_DIR.mkdir(exist_ok=True)

SPEAKERS = ["SX1", "SX2", "SX3", "SX4", "SX5"]
K_LIST = [1, 2, 4, 8, 16, 32]
BASELINE_K = 4
RANDOM_STATE = 42


def train_speaker(wav_path: Path) -> str:
    """SX1__nn.wav -> SX1"""
    return wav_path.stem.split("__")[0]


def test_speaker(wav_path: Path) -> str:
    """TX3_2__nn.wav -> SX3（测试文件名 TX<说话人编号>_<序号>__nn）"""
    return "SX" + wav_path.stem.split("_")[0][2:]


def softmax(x):
    x = np.asarray(x, dtype=float)
    e = np.exp(x - np.max(x))
    return e / e.sum()


def main():
    t0 = time.time()
    train_files = sorted(TRAIN_DIR.glob("*.wav"))
    test_files = sorted(TEST_DIR.glob("*.wav"))
    print(f"训练音频 {len(train_files)} 条，测试音频 {len(test_files)} 条")

    # ---------- 1. 特征提取（只提一次，供所有 K 复用） ----------
    train_feats = {}
    train_info = {}
    for p in train_files:
        sr, audio = read(str(p))
        vec = getMFCC(audio, sr)
        spk = train_speaker(p)
        train_feats[spk] = vec
        train_info[spk] = {
            "file": p.name, "sr": int(sr), "samples": int(len(audio)),
            "duration_s": round(len(audio) / sr, 3), "frames": int(vec.shape[0]),
        }
        print(f"[train] {p.name}: sr={sr}, {len(audio)/sr:.2f}s, feature={vec.shape}")

    test_feats = {}
    test_info = []
    for p in test_files:
        sr, audio = read(str(p))
        vec = getMFCC(audio, sr)
        test_feats[p.name] = vec
        test_info.append({
            "file": p.name, "true_speaker": test_speaker(p),
            "sr": int(sr), "samples": int(len(audio)),
            "duration_s": round(len(audio) / sr, 3), "frames": int(vec.shape[0]),
        })
        print(f"[test ] {p.name}: sr={sr}, {len(audio)/sr:.2f}s, feature={vec.shape}")

    test_names = [d["file"] for d in test_info]
    true_speakers = [d["true_speaker"] for d in test_info]
    n_test = len(test_names)

    # ---------- 2. 不同 n_components 下训练 + 测试 ----------
    sweep = []
    baseline_detail = None
    models_k4_dir = OUT_DIR / f"models_K{BASELINE_K}"
    models_k4_dir.mkdir(exist_ok=True)

    for K in K_LIST:
        t1 = time.time()
        models = {}
        train_ll = {}
        for spk in SPEAKERS:
            vec = train_feats[spk]
            gmm = GaussianMixture(
                n_components=K, max_iter=500, covariance_type="diag",
                n_init=3, random_state=RANDOM_STATE,
            )
            gmm.fit(vec)
            models[spk] = gmm
            train_ll[spk] = float(gmm.score(vec))
            if K == BASELINE_K:
                with open(models_k4_dir / f"{spk}.gmm", "wb") as f:
                    pickle.dump(gmm, f)

        total_ll = np.zeros((n_test, len(SPEAKERS)))   # 总对数似然 = Σ_t log p(x_t|λ)
        mean_ll = np.zeros((n_test, len(SPEAKERS)))    # 帧平均对数似然（sklearn score）
        for i, name in enumerate(test_names):
            vec = test_feats[name]
            for j, spk in enumerate(SPEAKERS):
                frame_ll = models[spk].score_samples(vec)   # 每帧对数似然
                total_ll[i, j] = frame_ll.sum()
                mean_ll[i, j] = frame_ll.mean()             # 与 gmm.score(vec) 等价

        pred_idx = total_ll.argmax(axis=1)
        final_pred_idx = mean_ll.argmax(axis=1)             # 与总分 argmax 必然一致
        assert (pred_idx == final_pred_idx).all()
        pred_speakers = [SPEAKERS[j] for j in pred_idx]
        correct = [pred_speakers[i] == true_speakers[i] for i in range(n_test)]

        # 混淆矩阵：行=真实说话人，列=预测说话人
        cm = np.zeros((len(SPEAKERS), len(SPEAKERS)), dtype=int)
        for i in range(n_test):
            cm[SPEAKERS.index(true_speakers[i]), pred_idx[i]] += 1

        overall_acc = float(np.trace(cm) / cm.sum())
        per_speaker_acc = {
            spk: round(float(cm[k, k] / cm[k].sum()), 4) if cm[k].sum() > 0 else None
            for k, spk in enumerate(SPEAKERS)
        }
        # 每个模型的参数量（diag 协方差：均值 K*D、方差 K*D、权重 K）
        D = train_feats[SPEAKERS[0]].shape[1]
        n_parameters = K * D + K * D + K

        rec = {
            "n_components": K,
            "overall_accuracy": overall_acc,
            "n_correct": int(np.trace(cm)),
            "n_total": int(cm.sum()),
            "per_speaker_accuracy": per_speaker_acc,
            "confusion_matrix": cm.tolist(),
            "n_parameters_per_model": int(n_parameters),
            "elapsed_s": round(time.time() - t1, 2),
            "test_mean_ll": mean_ll.round(4).tolist(),
        }
        sweep.append(rec)
        print(f"K={K:2d}: 整体识别率 {np.trace(cm)}/{cm.sum()} = {overall_acc:.4%}  "
              f"每模型参数量 {n_parameters}  用时 {rec['elapsed_s']}s")
        print("      混淆矩阵:\n", cm)

        if K == BASELINE_K:
            # 置信度指标：softmax 后验概率、top1-top2 得分间隔（总间隔 / 帧平均间隔）
            post = np.array([softmax(total_ll[i]) for i in range(n_test)])
            rows = []
            for i, name in enumerate(test_names):
                order = total_ll[i].argsort()[::-1]
                top1, top2 = int(order[0]), int(order[1])
                T = test_info[i]["frames"]
                delta_total = float(total_ll[i, top1] - total_ll[i, top2])
                rows.append({
                    "file": name,
                    "true_speaker": true_speakers[i],
                    "frames": int(T),
                    "duration_s": test_info[i]["duration_s"],
                    "total_ll": [round(float(x), 2) for x in total_ll[i]],
                    "mean_ll": [round(float(x), 4) for x in mean_ll[i]],
                    "pred_speaker": pred_speakers[i],
                    "correct": bool(correct[i]),
                    "top1_speaker": SPEAKERS[top1],
                    "top2_speaker": SPEAKERS[top2],
                    "top1_total_ll": round(float(total_ll[i, top1]), 2),
                    "top2_total_ll": round(float(total_ll[i, top2]), 2),
                    "delta_total": round(delta_total, 2),
                    "delta_per_frame": round(delta_total / T, 4),
                    "posterior": [round(float(p), 6) for p in post[i]],
                    "posterior_top1": round(float(post[i, top1]), 6),
                })

            baseline_detail = {
                "n_components": K,
                "confusion_matrix": cm.tolist(),
                "overall_accuracy": overall_acc,
                "n_correct": int(np.trace(cm)),
                "n_total": int(cm.sum()),
                "train_mean_ll": {k: round(v, 4) for k, v in train_ll.items()},
                "test_rows": rows,
            }

    # ---------- 3. 写出结果 ----------
    summary = {
        "meta": {
            "train_files": train_info,
            "test_info": test_info,
            "speakers": SPEAKERS,
            "k_list": K_LIST,
            "baseline_k": BASELINE_K,
            "random_state": RANDOM_STATE,
            "feature_dim": int(train_feats[SPEAKERS[0]].shape[1]),
            "gmm_setting": "GaussianMixture(n_components=K, max_iter=500, covariance_type='diag', n_init=3)",
        },
        "baseline": baseline_detail,
        "sweep": sweep,
        "total_elapsed_s": round(time.time() - t0, 2),
    }
    with open(OUT_DIR / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # 得分 CSV（K=4）
    lines = ["测试音频,真实说话人,时长(s),帧数,SX1得分,SX2得分,SX3得分,SX4得分,SX5得分,识别结果,是否正确"]
    for r in baseline_detail["test_rows"]:
        lines.append(",".join([
            r["file"], r["true_speaker"], str(r["duration_s"]), str(r["frames"]),
            *[f"{x:.2f}" for x in r["total_ll"]],
            r["pred_speaker"], "是" if r["correct"] else "否",
        ]))
    (OUT_DIR / "对数似然得分_K4.csv").write_text("\n".join(lines), encoding="utf-8-sig")

    lines = ["n_components,每模型参数量,识别正确数,测试总数,整体识别率,SX1识别率,SX2识别率,SX3识别率,SX4识别率,SX5识别率,用时(s)"]
    for rec in sweep:
        ps = rec["per_speaker_accuracy"]
        lines.append(",".join([
            str(rec["n_components"]), str(rec["n_parameters_per_model"]),
            str(rec["n_correct"]), str(rec["n_total"]),
            f"{rec['overall_accuracy']:.4f}",
            *[f"{ps[s]:.4f}" for s in SPEAKERS],
            str(rec["elapsed_s"]),
        ]))
    (OUT_DIR / "分量数扫描识别率.csv").write_text("\n".join(lines), encoding="utf-8-sig")

    # 按讲义要求：打印 K=4 时每条测试音频在 5 个模型上的全部对数似然得分及第一、第二名分差
    print("\nK=4 各测试音频在 5 个说话人模型上的总对数似然得分（nat）")
    print("音频   真实  " + "".join(f"{s:>11s}" for s in SPEAKERS) + "  识别   正确  第一名-第二名分差")
    for r in baseline_detail["test_rows"]:
        name = r["file"].replace("__nn.wav", "")
        scores = "".join(f"{x:11.2f}" for x in r["total_ll"])
        print(f"{name:6s} {r['true_speaker']:4s} {scores}  {r['pred_speaker']:4s}  "
              f"{'是' if r['correct'] else '否':4s}  {r['top1_speaker']} vs {r['top2_speaker']}: "
              f"ΔLL={r['delta_total']:.2f}, δ={r['delta_per_frame']:.4f}")

    print(f"全部完成，用时 {summary['total_elapsed_s']}s，结果目录：{OUT_DIR}")


if __name__ == "__main__":
    main()