# Early Drowsiness Detection 疲劳检测流程

本项目基于原始仓库 [rezaghoddoosian/Early-Drowsiness-Detection](https://github.com/rezaghoddoosian/Early-Drowsiness-Detection) 重构，目标是把代码整理成一个可执行、可维护的二分类流程：

```text
输入 training_video.mp4 -> 提取眨眼事件四维序列 -> PyTorch HMSLSTM 回归评分 -> 输出 alert/sleepy 分类结果
```

原仓库中的 TensorFlow 1 代码、旧版 SVM pickle、`blink_video.py`、`Training.py` 和预生成 `.npy` 文件仍保留为论文复现实验参考。新的主流程用 PyTorch 复现 HMSLSTM 结构，不再依赖 TensorFlow 1 或手写 `start_indices`。

## 数据目录

当前主流程只关注每个状态/难度目录下的 `training_video.mp4`：

```text
Data_original/
├─ 01/
│  ├─ alert/
│  │  ├─ easy/training_video.mp4
│  │  └─ hard/training_video.mp4
│  └─ sleepy/
│     ├─ easy/training_video.mp4
│     └─ hard/training_video.mp4
├─ 02/
└─ ...
```

标签规则：

- `alert` -> 0，表示警觉状态
- `sleepy` -> 1，表示困倦状态
- `easy` / `hard` 作为采集难度元数据，可通过 `--difficulty` 参数筛选实验
- `result/`、`STransG/`、校准文件和 gaze 文件暂不进入主流程

## 环境安装

建议在远程 Linux 服务器上创建独立环境，因为真实视频和 dlib 人脸关键点检测依赖本地数据与系统库。

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

还需要下载 dlib 68 点人脸关键点模型：

```text
models/shape_predictor_68_face_landmarks.dat
```

如果安装 `dlib` 失败，请先安装系统依赖，例如 Ubuntu 上常用：

```bash
sudo apt-get update
sudo apt-get install -y build-essential cmake libopenblas-dev liblapack-dev libx11-dev libgtk-3-dev
```

## 完整训练流程

假设数据在远程服务器：

```text
/path/to/Data_original
```

一键生成 manifest、提取特征并训练模型：

```bash
python -m drowsiness_detection.cli run-pipeline \
  --data-root /path/to/Data_original \
  --shape-predictor models/shape_predictor_68_face_landmarks.dat \
  --artifacts-dir artifacts
```

运行后会生成：

```text
artifacts/
├─ manifest.csv                 # 扫描到的视频清单
├─ features.csv                 # 每个视频的汇总信息和 blink_events_path
├─ metrics.json                 # 训练指标（含 cv 汇总）
├─ blink_events/                # 每个视频检测到的眨眼事件
└─ models/
   ├─ hmslstm.pt                # 最优 fold 的模型权重
   └─ fold_metrics.csv          # 每折最优 epoch 指标 + mean/std
```

也可以分步执行：

```bash
python -m drowsiness_detection.cli build-manifest \
  --data-root /path/to/Data_original \
  --output artifacts/manifest.csv

python -m drowsiness_detection.cli extract-features \
  --manifest artifacts/manifest.csv \
  --shape-predictor models/shape_predictor_68_face_landmarks.dat \
  --output artifacts/features.csv \
  --events-dir artifacts/blink_events

python -m drowsiness_detection.cli train \
  --features artifacts/features.csv \
  --model-out artifacts/models/hmslstm.pt \
  --metrics-out artifacts/metrics.json
```

## Difficulty 难度过滤

可以通过 `--difficulty` 参数选择只用特定难度的视频进行训练和评估，方便对比实验：

```bash
# 只用 easy 视频训练
python -m drowsiness_detection.cli train \
  --features artifacts/features.csv \
  --difficulty easy

# 只用 hard 视频
python -m drowsiness_detection.cli train \
  --features artifacts/features.csv \
  --difficulty hard

# 使用全部视频（默认）
python -m drowsiness_detection.cli train \
  --features artifacts/features.csv \
  --difficulty all
```

`run-pipeline` 同样支持该参数：

```bash
python -m drowsiness_detection.cli run-pipeline \
  --data-root /path/to/Data_original \
  --difficulty easy
```

输出 `metrics.json` 中的 `difficulty` 字段会记录当次实验使用的难度筛选条件。

## 单个视频预测

训练完成后，对任意一个 `training_video.mp4` 输出分类结果：

```bash
python -m drowsiness_detection.cli predict \
  --video /path/to/Data_original/01/sleepy/easy/training_video.mp4 \
  --model artifacts/models/hmslstm.pt \
  --shape-predictor models/shape_predictor_68_face_landmarks.dat \
  --output artifacts/predictions/01_sleepy_easy.json \
  --events-output artifacts/predictions/01_sleepy_easy_blinks.csv
```

预测 JSON 包含：

```json
{
  "prediction": "sleepy",
  "score": 7.32,
  "probabilities": {"alert": 0.27, "sleepy": 0.73},
  "sequence_scores": [6.8, 7.1, 8.0],
  "num_blinks": 18,
  "perclos": 0.31,
  "face_detection_rate": 0.96,
  "feature_summary": {}
}
```

## 评估指标

训练完成后 `metrics.json` 包含完整的评估结果，分为 sequence level（每个滑窗）和 video level（多数投票聚合到视频）两个层次，每层均使用 `torchmetrics` 计算以下二分类指标：

- **accuracy** — 分类准确率
- **precision** — 精确率
- **recall** — 召回率
- **f1** — F1 分数
- **auroc** — ROC 曲线下面积
- **confusion_matrix** — 混淆矩阵 `[[TN, FP], [FN, TP]]`
- **support** — 样本数

当启用交叉验证时，`metrics.json` 还会输出 `cv_sequence_metrics` 和 `cv_video_metrics`，分别是各折指标的均值。

## 特征分析工具

训练完成后，可使用以下独立分析工具研究 blink 特征的分布特性。所有工具均接受 `artifacts/features.csv` 作为输入，输出 CSV 文件。

### MMD 分析（个体 vs. Alert 基线）

计算每位受试者在每种条件（easy/hard × alert/sleepy）下的 blink 特征分布与**群体 alert 基线**之间的 Maximum Mean Discrepancy（MMD）。使用 RBF 核和 median heuristic 带宽选择，输出无偏 MMD² 估计。

```bash
python -m drowsiness_detection.mmd_analysis \
  --features artifacts/features.csv \
  --output artifacts/mmd_analysis.csv
```

输出 CSV 每行一个受试者，列为 `easy_alert_mmd`, `easy_sleepy_mmd`, `hard_alert_mmd`, `hard_sleepy_mmd`，末尾附加 mean 和 std 汇总行。alert 状态的 MMD 值预期较小（接近基线），sleepy 状态的 MMD 值预期较大（偏离基线）。

### 余弦相似度分析（组内 + 组间）

计算每位受试者的 blink 特征均值向量与群体均值向量之间的余弦相似度，分为两种类型：

- **组内相似度（internal_sim）**：个体 vs. 同状态群体（排除自身），度量个体与同状态群体的一致性
- **组间相似度（cross_sim）**：个体 vs. 对立状态群体，度量个体与对立状态群体的差异

```bash
python -m drowsiness_detection.cosine_analysis \
  --features artifacts/features.csv \
  --output artifacts/cosine_analysis.csv
```

输出 CSV 每行一个受试者，包含 8 列相似度指标：

```
easy_alert_internal_sim, easy_alert_cross_sim,
easy_sleepy_internal_sim, easy_sleepy_cross_sim,
hard_alert_internal_sim, hard_alert_cross_sim,
hard_sleepy_internal_sim, hard_sleepy_cross_sim
```

预期规律：`internal_sim > cross_sim`（同状态更相似）。

### MMD 组内/组间分析

与余弦相似度分析结构对齐，但使用 MMD 作为分布距离度量，比较完整的 blink 事件分布而非仅均值向量：

- **组内 MMD（internal_mmd）**：个体 blink 分布 vs. 同状态群体分布（排除自身）
- **组间 MMD（cross_mmd）**：个体 blink 分布 vs. 对立状态群体分布

```bash
python -m drowsiness_detection.mmd_group_analysis \
  --features artifacts/features.csv \
  --output artifacts/mmd_group_analysis.csv
```

输出 CSV 结构与余弦相似度分析相同，列名为 `{diff}_{status}_internal_mmd` 和 `{diff}_{status}_cross_mmd`。预期规律：`internal_mmd < cross_mmd`（同状态分布更相似）。

## 模型与特征说明

### 特征提取

主流程先从视频提取眨眼事件，再按原论文预处理思想构造 `[N, 30, 4]` 序列。四维 blink 特征对应原始 `Preprocessing.py` / `Training.py` 使用的输入：

- **blink frequency** — 截至当前眨眼的频率估计
- **blink amplitude** — 眨眼幅度
- **blink duration** — 闭眼持续时间
- **blink velocity** — 睁眼阶段速度估计

### 个体归一化

默认启用 per-individual z-score normalization（论文 Sec. 4.2, Eq. 6）：对每位受试者，取其 alert 视频前 1/3 眨眼事件作为基线，计算各特征的均值和标准差，然后对该受试者所有视频（包括 sleepy）做 z-score 标准化。可通过 `--normalize False` 关闭。

### 网络结构

模型使用 PyTorch 实现原始 TensorFlow HMSLSTM 的主要结构：`pre_fc1 -> HMSLSTM block -> post_fc1 -> embeddings -> embeddings2 -> post_fc2 -> 10 * sigmoid`。

输出范围 `[0, 10]`，二分类判定规则：score >= 5.0 为 sleepy，否则为 alert。CSV 中标签为 0/1，加载时自动乘以 `label_scale=10.0` 映射为 0/10 参与回归训练。

### 多数投票

视频级预测采用论文 Sec. 4.2 描述的多数投票策略：将每个滑窗分数先离散化为 alert/sleepy，再对该视频所有窗口取众数作为最终预测。

### 训练策略

默认采用 grouped 5-fold cross validation：按 subject_id 分组划分，每一折用一组受试者做测试，其余受试者训练，避免同一受试者的 blink 序列同时出现在训练和测试中。

训练过程中，**每个 epoch 结束后在测试集上评估一次**，按 sequence-level F1 追踪最优 epoch。训练结束后自动恢复到该折 F1 最高的模型权重。所有 fold 完成后，输出：

- `fold_metrics.csv` — 每折最优 epoch 的全部指标（accuracy, precision, recall, F1, AUROC），末尾附加 mean 和 std 汇总行
- `metrics.json` — 完整训练记录，`cv_sequence_metrics` 和 `cv_video_metrics` 以 `{"mean": x, "std": y}` 格式给出各折均值和标准差
- `hmslstm.pt` — 保存 F1 最高的那个 fold 的模型权重，可用于后续 `predict` 推理

可通过 `--cv-splits` 调整折数，或用 `--validation-strategy none` 关闭交叉验证。

### 损失函数

使用论文中的 dead-zone regression loss：`max(0, |out_i - t_i|^2 - delta)` 加 L2 正则化，其中 delta=1.253。

## 测试

在本地运行单元测试验证代码结构：

```bash
python -m pytest tests/ -v
```

真实训练和视频预测需要在存放 `Data_original` 的远程 Linux 服务器上执行。

## 常见问题

### 为什么不继续使用旧的 `blink_video.py`？

旧脚本会创建 Tk/Matplotlib 窗口并调用 `cv2.imshow`，在无桌面的 Linux 服务器上会报 `no display name and no $DISPLAY environment variable`。新流程全程 headless，适合远程服务器批处理。

### 为什么不复用旧的 `Trained_SVM...sav`？

旧 `.sav` 依赖很老的 scikit-learn 内部路径，较新版本会出现 `No module named sklearn.svm.classes` 或 `SVC object has no attribute break_ties`。新流程不再需要这个文件。

### `start_indices` 怎么处理？

旧 `Training.py` 的 `start_indices` 是针对原作者 `.npy` 文件手写的测试视频边界。新流程每个视频独立聚合成一行特征，因此不需要 `start_indices`。

## 旧论文代码

以下文件保留用于查阅原论文实现：

- `blink_video.py`
- `Preprocessing.py`
- `Training.py`
- `HMSLSTM_Main.py`
- `HMSLSTM_cell.py`
- `MultiHMSLSTM.py`
- `Blinks*_Fold*.npy` / `Labels*_Fold*.npy`
- `my_model*` TensorFlow checkpoint

新的推荐入口是：

```bash
# 主流程
python -m drowsiness_detection.cli --help

# 特征分析工具
python -m drowsiness_detection.mmd_analysis --help
python -m drowsiness_detection.cosine_analysis --help
python -m drowsiness_detection.mmd_group_analysis --help
```

## 项目结构

```text
drowsiness_detection/
├─ __init__.py
├─ cli.py                 # CLI 入口（build-manifest / extract-features / train / predict / run-pipeline）
├─ dataset.py             # 视频目录扫描、manifest 生成
├─ features.py            # 人脸关键点检测、眨眼事件提取
├─ sequences.py           # 滑窗序列构造、per-individual z-score 归一化、difficulty 过滤
├─ hmslstm_torch.py       # HMSLSTM PyTorch 模型定义
├─ model.py               # 训练循环、cross-validation、模型保存
├─ metrics.py             # 二分类评估指标（torchmetrics）
├─ mmd_analysis.py        # MMD 分析：个体 vs. 群体 alert 基线
├─ mmd_group_analysis.py  # MMD 分析：组内/组间对比
└─ cosine_analysis.py     # 余弦相似度分析：组内/组间对比

tests/                    # 58 个单元测试
```

## Citation

如果使用原论文代码或数据设定，请引用：

```bibtex
@inproceedings{ghoddoosian2019realistic,
  title={A Realistic Dataset and Baseline Temporal Model for Early Drowsiness Detection},
  author={Ghoddoosian, Reza and Galib, Marnim and Athitsos, Vassilis},
  booktitle={Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition Workshops},
  pages={0--0},
  year={2019}
}
```
