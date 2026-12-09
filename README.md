# FINO-Net

<p align="center">
  <img src="assets/fino-net-logo.png" alt="FINO-Net multimodal manipulation-failure detection" width="280">
</p>

<p align="center">
  面向机器人操作失败检测的 RGB、深度与音频多模态融合网络
</p>

FINO-Net（**F**ailure detect**I**on with multimodal se**N**sor fus**O**n）以机器人操作过程中的 RGB 图像、深度图和音频为输入，判断一次操作是成功还是失败。本仓库包含 FINO-Net 的 PyTorch 训练实现、ConvLSTM 模块、FAILURE 数据集标注，以及若干实验脚本。

项目基于论文 [FINO-Net: A Deep Multimodal Sensor Fusion Framework for Manipulation Failure Detection](https://arxiv.org/abs/2011.05817)，IROS 2021。

## 模型概览

- **视觉分支**：将 RGB 与深度拼接为 4 通道序列，经卷积层和三层 ConvLSTM 提取时序特征。
- **音频分支**：将音频转换为 MFCC 特征，使用 CNN 提取声音表征。
- **融合与分类**：连接视觉、音频表征，通过全连接层输出二分类结果（`0` 为成功、`1` 为失败）。
- **操作类别**：`place`、`pour`、`push`、`put_in`、`put_on`。

## 仓库结构

```text
.
├── annotation/                 # 各操作类别的标签文件
├── assets/                     # 项目图标与数据集操作示例 GIF
├── src/
│   ├── convlstm.py             # ConvLSTM 实现
│   ├── train_autodl_0.py       # 当前推荐的训练脚本
│   ├── test1.py                # 训练/测试实验脚本
│   └── *.ipynb                 # 交互式实验笔记
├── archive/legacy_train/        # 早期训练实验脚本
└── README.md
```

## 环境准备

建议使用 Python 3.9 或更高版本，并根据本机 CUDA 环境从 [PyTorch 官网](https://pytorch.org/get-started/locally/) 安装对应的 `torch` 与 `torchvision`。

远程训练环境可使用 Python 3.10、PyTorch 2.1.2 与 CUDA 11.8；实际版本应与所选 CUDA 驱动匹配。

```bash
python -m venv .venv

# Windows PowerShell
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install numpy pandas pillow scikit-learn librosa scipy keras-preprocessing
# 按 PyTorch 官网给出的命令安装 torch 和 torchvision
```

主要训练脚本会用到：`numpy`、`pandas`、`Pillow`、`torch`、`torchvision`、`scikit-learn`、`librosa`、`scipy` 和 `keras-preprocessing`。

## 数据集

训练脚本期望数据按如下层级组织：

```text
failnet_dataset/
├── rgb_imgs/<action>/<sample-id>/...png
├── depth_imgs/<action>/<sample-id>/...tiff
└── audio/<action>/<sample-id>.wav
```

每个操作目录还需要 `annotation.txt`，其至少包含 `name` 与 `label` 列。仓库根目录的 `annotation/` 保存了相应标签文件；完整 FAILURE 数据集可从论文作者提供的 [下载地址](http://160.75.159.4/data/failure.zip) 获取，原始标注可从 [annotation.zip](https://github.com/ardai/fino-net/raw/main/annotation.zip) 下载。

> 数据集规模较大。若仅复现实验代码，建议单独下载数据到本地或挂载目录，而不要把完整数据集再次提交到 Git 历史中。

## 训练

1. 将 `failnet_dataset/` 放在仓库根目录。若数据集位于其他位置，设置环境变量 `FINO_DATASET_ROOT` 为该目录的绝对路径：

   ```bash
   export FINO_DATASET_ROOT=/absolute/path/to/failnet_dataset
   ```

2. 论文对齐基线使用固定配置 [`configs/paper_aligned_fino.json`](configs/paper_aligned_fino.json)：RGB-D-A、8 帧、224×224、学习率 `1e-6`、batch size `16`、1000 epoch、普通交叉熵。不要直接修改它来试参数；另存配置文件，才能保留可比较的基线。

3. 可先在训练集上自训 RGB-D 视觉分支，得到本地初始化权重：

   ```bash
   python src/train_rgbd_pretrain.py --config configs/paper_aligned_fino.json --output results/paper_aligned_fino/self_pretrained_rgbd.pth
   ```

   该权重会写出同名 `.provenance.json`，明确它是 `self_trained_rgbd`，不是作者未公开的 `finonet-rgbd.pth`。

4. 从仓库根目录启动 RGB-D-A 基线：

   ```bash
   python src/train_autodl_0.py --config configs/paper_aligned_fino.json --rgbd-checkpoint results/paper_aligned_fino/self_pretrained_rgbd.pth
   ```

   不使用自训 RGB-D 初始化时，删除 `--rgbd-checkpoint` 参数即可。根目录的 `train_autodl_0.py` 只是同一入口的兼容转发，不再保留第二份训练逻辑。

脚本会自动选择 CUDA（可用时）或 CPU，在固定的 1000 个 epoch 训练结束后，才对 70/30 清单中的 30% 留出集评估一次。最终模型保存到 `results/paper_aligned_fino/checkpoints/`，而不是按留出集 F1 每轮挑选“最佳模型”。

训练使用已提交的 [`splits/failure_70_30_seed42.json`](splits/failure_70_30_seed42.json)：229 条操作记录按操作类型和成功／失败标签分层，划分为 157 条训练记录和 72 条评估记录。所有模型变体应使用此清单进行比较；运行时若数据集与清单不一致，脚本会停止并报告差异。

每次完整训练会向 `results/paper_aligned_fino/fino_run_history.csv` 追加一行，记录配置哈希、随机种子、划分清单、初始化来源、最终模型路径和一次性留出集指标；此前记录不会被覆盖。当前 FINO-Net 仍以操作级 `label` 训练和评估，`start/confidence` 不会改变这条基线的损失或预测目标。

## 时序窗口实验

`src/train_autodl_0.py` 保留为原论文的操作级基线。对人工补齐 `start` 和 `confidence` 的 FAILURE 数据集，可单独启动窗口级训练：

```bash
python src/train_temporal_fino.py --window-seconds 3 --window-stride-seconds 1
```

时序脚本要求五个 `rgb_imgs/<action>/annotation.txt` 都有 `name,label,start,confidence` 四列。失败样本的 `confidence` 必须为 `high`、`medium` 或 `low`：`high` 和 `medium` 必须配套正时间戳 `start`，否则训练前中止；`low` 且 `start` 为 `-1`、`0`、空值或非数字时，整段操作会从时序窗口监督中排除。数据仍输入 RGB、深度和音频：每个 RGB-D 短窗口会截取从该段第一个 RGB-D 时间戳起的同长度音频并计算 MFCC。

窗口标签遵循因果的端点规则：成功操作的所有窗口为 `normal`；失败操作中，窗口**最后一个时间点**达到或超过人工 `start` 时为 `failure`，此前为 `normal`。沿用 `splits/failure_70_30_seed42.json` 时，脚本先按完整操作划分，再展开窗口，因而同一操作的窗口不会同时出现在训练与评估中。

若 RGB-D 序列比对应 WAV 更长，音频起点已超出 WAV 时长的尾部窗口会在训练前被排除；脚本会分别报告训练集和评估集的排除窗口数，不会用整段或不对齐的音频替代。

最佳时序权重与追加式实验记录分别写入 `results/temporal_fino/temporal_fino_best_<run-id>.pth` 和 `results/temporal_fino/temporal_fino_run_history.csv`，不会覆盖操作级基线的 `best_model.pth` 或运行历史。`confidence` 会记录到实验统计中，但不是第三个分类目标。

## 实验脚本说明

`src/` 下保留了不同阶段的实验脚本，数据读取流程和超参数并不完全一致：

- `train_autodl_0.py`：推荐的可直接修改并训练的版本。
- `train2.py`、`train3.py`、`old_train.py`：用于比较不同数据加载与网络实现的历史实验版本。
- `test1.py`：包含训练和测试流程的实验脚本。
- `finonet-rgb-d-a.ipynb`、`new-finonet-rgb-d-a.ipynb`：交互式探索记录。

使用其他脚本前，请先检查其 `param_dict` 中的数据路径、帧采样方式和批大小。

## 数据示例

| 结果 | Place | Pour | Put-In | Put-On | Push |
| --- | --- | --- | --- | --- | --- |
| 成功 | <img src="assets/place_s.gif" width="112" alt="place success"> | <img src="assets/pour_s.gif" width="112" alt="pour success"> | <img src="assets/put_in_s.gif" width="112" alt="put-in success"> | <img src="assets/put_on_s.gif" width="112" alt="put-on success"> | <img src="assets/push_s.gif" width="112" alt="push success"> |
| 失败 | <img src="assets/place_f.gif" width="112" alt="place failure"> | <img src="assets/pour_f.gif" width="112" alt="pour failure"> | <img src="assets/put_in_f.gif" width="112" alt="put-in failure"> | <img src="assets/put_on_f.gif" width="112" alt="put-on failure"> | <img src="assets/push_f.gif" width="112" alt="push failure"> |

## 引用

如果本仓库或数据集对你的工作有帮助，请引用原论文：

```bibtex
@inproceedings{inceoglu2020fino,
  title={FINO-Net: A Deep Multimodal Sensor Fusion Framework for Manipulation Failure Detection},
  author={Inceoglu, Arda and Aksoy, Eren Erdal and Ak, Abdullah Cihan and Sariel, Sanem},
  booktitle={IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)},
  year={2021}
}
```

## 许可证

本项目采用 [MIT License](LICENSE)。论文、数据集及其衍生资源的使用请同时遵循原作者公布的许可与使用条款。


### 用验证集选择最佳 epoch（500 轮）

```bash
python src/train_autodl_0.py --config configs/fino_500_validation.json
```

从原固定训练划分中按成功／失败标签留出 20% 完整操作作验证集；原独立测试集保持不变。每轮按验证 Weighted F1 保存最佳模型（同分保留较早 epoch），500 轮后加载最佳模型，仅评估测试集一次。验证和测试使用均匀抽帧、关闭翻转和 ColorJitter，保留原深度归一化；训练预处理和优化器参数不变。此模式属于验证集选模实验，与原 final_epoch_only 实验的评估预处理不同。

产物保存到 `results/fino_500_validation/`：`best_rgbda_*.pth`、包含最佳权重的 `final_rgbda_*.pth`、`split_*.json`、`epochs_*.csv` 和独立的 `fino_validation_run_history.csv`。原配置不包含 validation_ratio，仍按原流程训练和评估。本模式未加入提前停止。
