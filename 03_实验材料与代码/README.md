# 实验材料与代码说明

本目录按实验拆分，保留任务书、讲义、原始数据、代码与运行结果。报告提交件不在这里，请到 `../01_最新提交版_A4/` 取用。

| 实验目录 | 任务书/讲义 | 数据 | 主要代码 | 结果 |
|---|---|---|---|---|
| 实验一_基于HMM的孤立数字识别 | `实验1任务书.docx`、`讲义1.docx` | `all_wav/`（100 条 wav） | `实验1_报告与代码/exp1_hmm_isolated_word.py` | `实验1_报告与代码/results/`、`figures/` |
| 实验二_基于GMM的说话人识别 | `实验2任务书.docx`、`讲义2.docx` | `实验2数据/data/`（mytrain/mytest） | `实验2_实验代码.py`、`实验2_复核核对.py`、`实验2_绘图.py`；`实验2_GMM说话人识别/code/` | `实验结果/`；`实验2_GMM说话人识别/results/`、`figures/` |
| 实验三_基于KNN的语音情感识别 | `实验3任务书.docx`、`讲义3.docx` | `实验3数据/实验3数据/wavs/`（5 类情感 wav + mat） | `实验3_结果/knn_speech_emotion.py`；`SpeechEmo.py` 为任务书附带基础函数 | `实验3_结果/results/`、`figs/` |
| 实验四_基于LPC的语音合成 | `实验4任务书.docx`、`讲义4.docx` | `C13_2_y.wav` | `实验4_结果/code/`（`lpc_speech_synthesis.py` 等）；`SpeechSyn.py`、`speechlib.py` 为输入语音/合成辅助模块 | `实验4_结果/audio/`、`figures/`、`results/` |

说明：

- 实验二保留了两套脚本：中文命名的 `实验2_实验代码.py` 及其结果目录，以及 `实验2_GMM说话人识别/` 下的结构化代码与结果；两者是不同阶段的实现，均保留。
- `实验2_GMM说话人识别/code/` 中 3 个脚本的本机绝对路径已改为基于 `__file__` 的相对路径，避免换电脑后路径失效；其余代码保持原样。
- 原始任务书中的文件名带 `(1)` 的副本已重命名为正常名称。
- 已删除与解压数据完全重复的 `all_wav.zip`、`实验3数据.zip`，以及重复旧报告；不同旧版报告统一归档到 `../04_历史版本_已淘汰/`。
- 如要复跑，请先确认 Python 依赖（numpy、scipy、scikit-learn、matplotlib、python-speech-features 等）已安装，并按各脚本开头的说明运行。