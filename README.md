# Neural Acoustic Howling Suppression (AHS)

面向混合会议室（同室多设备参会）单通道声学反馈场景的神经声学啸叫抑制（Neural Acoustic Howling Suppression, AHS）仿真、训练与评测仓库。本项目参考 Zhang, Yu & Yu (2023) 的深度啸叫抑制框架，提供完整可复现代码、1.47 M 轻量级单通道复数深度滤波网络权重（帧移 16 ms，支持逐块闭环推理）、40 人 × 40 房未见闭环消融评估，以及最高 **MSG +21 dB** 极限压力测试结果。

> 注：本地 50 条小样本原型试车与排障过程（验证口径修正、SI-SDR 降音量作弊修复、Trial #9 曝光偏差定位）详见配套技术报告；本仓库聚焦定型后的全套仿真、训练与主实验复现代码及评估产出。

---

## 主要结果

- **闭环仿真器物理校验**：构建 `Closed-Loop Acoustic Feedback Simulator`（闭环声学反馈仿真器），依据巴克豪森准则标定每组房间的理论最大稳定增益（MSG）与起振频率（理论预测 `0 dB / 4071.1 Hz`，逐块闭环实测 `0 dB / 4071.3 Hz`，误差仅 `0.2 Hz`）。
- **排除降音量影响**：弃用尺度不变的 SI-SDR，升级为尺度敏感软上限 SDR + 相对频谱幅度 L1 误差后，三组正式模型在无反馈纯净语音上的透传 RMS 比均保持在 **`0.983 ~ 0.991`**（仅偏移 `-0.08 ~ -0.15 dB`），透传 SDR > `+34 dB`、STOI > `0.993`。同等静态衰减基线（`Matched Vol-Drop`, `0.983×`）在 `MSG +4 dB` 下已 `100%` 起啸，而三组神经网络模型均保持 `0.0%` 起啸。
- **相关性损失的闭环效果（Exp1 vs. Exp2）**：`Loss1` 与 `Loss2` 在单轮 Teacher-Forcing 开环验证上几乎打平（`+4.83 dB` vs. `+4.80 dB`），但进入多轮递归真闭环后，`Exp2` 在 `MSG +6 ~ +15 dB` 区间显著降低起啸率，并在 `+8 dB` 下取得最优语音质量（SDR `+5.50 dB`、STOI `0.776`，较直通组提升 `+31.37 dB` SDR 与 `+0.384` STOI）。
- **物理共振纯音增强提升高增益稳定性（Exp2 vs. Exp3）**：针对标准 Teacher-Forcing 在真闭环下遭遇窄带自激纯音易发生分布外（OOD）失效的根因，提出**房间真实共振峰纯音 + 静音尾段增强（`Howl-Aug`）**。`Exp3` 在最高 **MSG +21 dB** 的极限压测中均保持 **`0.0%` 起啸率**，高压区尾段能量较 `Exp2` 再压低 `23 ~ 35 dB`，并在 `+21 dB` 下实现语音 SDR 反超。
- **实用边界与选型建议**：兼顾零啸叫与语音可懂度（`STOI ≥ 0.68`），系统实用附加稳定增益（ASG）上限约为 **`+10 ~ +12 dB`**；超过 `+15 dB` 后，系统失效模式从“啸叫发散”转化为“扬声器非线性饱和导致的过度抑制与可懂度明显下降”。面向混合会议场景，推荐优先部署 `Exp3 (Howl-Aug)` 并将环路增益控制在 `MSG +10 dB` 以内。

---

## 实验配置与训练收敛

所有正式模型在单卡 NVIDIA A10 上使用一致超参数训练（35 Epochs、Batch Size 32、每轮在线动态混音 3,200 条 4 s 语音、AdamW 优化器配合余弦退火学习率 `1e-3 -> 1e-5`）。数据集基于公开语音库 **LibriSpeech（`dev-clean` + `test-clean`）** 与 `pyroomacoustics`（Image Method）合成的 **500 个虚拟会议室 RIR**，在**说话人 ID** 与**房间声学环境**两个维度实现 100% 严格隔离：

| 数据划分 | 来源 | 说话人数 | 有效语音条数（≥ 4s） | 独立房间数 | 用途 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Train** | `dev-clean` (80%) | 32 | 1,552 | 400 | 在线动态混音训练 |
| **Val** | `dev-clean` (20%) | 8 | 388 | 50 | 固定种子开环验证与选模 |
| **Test** | `test-clean` (100%) | 40 | 1,850 | 50 | 40×40 闭环消融与极限压测 |

| 实验组 | 损失函数 | 数据增强策略 | 验证输入 Fb SDR | 最优验证 Fb SDR | 开环净提升 | 终期 Clean RMS 比 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Exp1 (`Loss1`)** | 尺度敏感 SDR + 相对频谱幅度 L1 | 标准 Teacher-Forcing | -2.14 dB | +4.83 dB (Ep.35) | +6.97 dB | 0.99 |
| **Exp2 (`Loss2`)** | Loss1 + 温和相关性损失 (λ=2.0) | 标准 Teacher-Forcing | -2.14 dB | +4.80 dB (Ep.34) | +6.94 dB | 0.99 |
| **Exp3 (`Howl-Aug`)** | 与 Exp2 一致 (`Loss2`) | **房间共振纯音 + 静音尾段增强** | **-4.70 dB** | +4.20 dB (Ep.34) | **+8.90 dB** | 0.99 |

---

## 正式闭环评估结果

### 1. 无反馈纯净语音透传检查（40 组未见测试）

| 模型 | 透传 RMS 比 | 相对音量偏移 | 透传 SDR | 透传 STOI |
| :--- | :---: | :---: | :---: | :---: |
| **Exp1 (Loss1)** | 0.991 | -0.08 dB | +37.46 dB | 0.9973 |
| **Exp2 (Loss2)** | 0.988 | -0.11 dB | +35.58 dB | 0.9947 |
| **Exp3 (Howl-Aug)** | 0.983 | -0.15 dB | +34.09 dB | 0.9936 |

### 2. 常规闭环五线消融（MSG -6 ~ +8 dB，40 未见说话人 × 40 未见房间）

![Final Closed-Loop Ablation](outputs/final_closed_loop/final_ablation_tradeoff.png)

| 相对 MSG | 方法 | 起啸率 ↓ | 尾段 RMS (dBFS) ↓ | 语音 SDR (dB) ↑ | STOI ↑ | LSD (dB) ↓ |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **0.0 dB** | Bypass | 0.0% | -48.34 | +6.68 | 0.859 | 9.80 |
| 0.0 dB | Matched Vol-Drop (0.983×) | 0.0% | -49.93 | +7.06 | 0.864 | 9.59 |
| 0.0 dB | Exp1 (Loss1) | 0.0% | -85.47 | **+10.54** | **0.913** | **6.85** |
| 0.0 dB | Exp2 (Loss2) | 0.0% | -88.86 | +10.45 | 0.910 | 7.00 |
| 0.0 dB | Exp3 (Howl-Aug) | 0.0% | **-102.87** | +9.95 | 0.899 | 7.71 |
| **+4.0 dB** | Bypass | 100.0% | +0.30 | -14.14 | 0.599 | 17.82 |
| +4.0 dB | Matched Vol-Drop (0.983×) | 100.0% | -0.29 | -12.86 | 0.611 | 17.29 |
| +4.0 dB | Exp1 (Loss1) | **0.0%** | -76.11 | +7.57 | 0.853 | **8.00** |
| +4.0 dB | Exp2 (Loss2) | **0.0%** | -79.63 | **+7.87** | **0.854** | **8.00** |
| +4.0 dB | Exp3 (Howl-Aug) | **0.0%** | **-98.98** | +7.43 | 0.841 | 8.70 |
| **+8.0 dB** | Bypass | 100.0% | +2.35 | -25.87 | 0.392 | 28.43 |
| +8.0 dB | Matched Vol-Drop (0.983×) | 100.0% | +2.19 | -25.62 | 0.396 | 28.05 |
| +8.0 dB | Exp1 (Loss1) | 5.0% | -58.62 | +5.11 | 0.772 | 9.23 |
| +8.0 dB | Exp2 (Loss2) | 2.5% | -63.76 | **+5.50** | **0.776** | **9.18** |
| +8.0 dB | Exp3 (Howl-Aug) | **0.0%** | **-90.07** | +5.05 | 0.762 | 9.88 |

> 完整 7 档增益原始指标见 [`outputs/final_closed_loop/final_metrics.json`](outputs/final_closed_loop/final_metrics.json)。

### 3. 极限压力测试与失效边界（MSG +10 ~ +21 dB，20 组未见对）

![Extreme Stress Test Curves](outputs/final_stress_test/stress_limit_curves.png)

| 相对 MSG | 方法 | 起啸率 ↓ | 尾段 RMS (dBFS) ↓ | 语音 SDR (dB) ↑ | STOI ↑ |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **+10.0 dB** | Exp1 (Loss1) | 25.0% | -50.61 | +4.43 | 0.730 |
| +10.0 dB | Exp2 (Loss2) | 15.0% | -52.29 | **+4.55** | **0.732** |
| +10.0 dB | Exp3 (Howl-Aug) | **0.0%** | **-87.36** | +4.14 | 0.720 |
| **+15.0 dB** | Exp1 (Loss1) | 35.0% | -32.41 | +2.59 | 0.611 |
| +15.0 dB | Exp2 (Loss2) | 10.0% | -41.77 | **+2.84** | **0.626** |
| +15.0 dB | Exp3 (Howl-Aug) | **0.0%** | **-64.74** | +2.65 | 0.610 |
| **+21.0 dB** | Exp1 (Loss1) | 20.0% | -32.29 | +0.75 | **0.467** |
| +21.0 dB | Exp2 (Loss2) | 20.0% | -34.71 | +1.16 | **0.467** |
| +21.0 dB | Exp3 (Howl-Aug) | **0.0%** | **-40.13** | **+1.39** | 0.456 |

---

## 典型闭环案例与语谱图对比

- **常规高增益压制（MSG +4 dB）**：Trial #7（135 ms 延迟）中 `Exp3` 将尾段能量压低至 `-118.7 dB`（`Exp2` 为 `-68.4 dB`，`Bypass` 为 `-3.1 dB`）；长延迟难例 Trial #35（289 ms 延迟）中 `Exp3` 进一步削弱了尾段周期性残余回声脉冲。

![Closed-Loop Case Study @ MSG +4 dB](outputs/final_closed_loop/final_case_study.png)

- **高增益对比与低频盲区分析（MSG +10 / +12 dB）**：上排 Trial #4 (`+10 dB`) 中 `Exp1` (`-18.0 dB`) 与 `Exp2` (`-26.5 dB`) 均在中高频爆发多频啸叫，而 `Exp3` 压低至 `-95.9 dB`；下排 Trial #5 (`+12 dB`) 暴露出 `Exp3` 唯一残余集中在 `< 500 Hz` 极低频段（`-31.5 dB`），原因在于 `Howl-Aug` 仅在 `[300, 7500] Hz` 抽取共振峰，未覆盖 `< 300 Hz` 低频段。

![Extreme-Gain Stress Case Study](outputs/final_stress_test/stress_failure_case.png)

> 配套闭环试听音频位于 `outputs/final_closed_loop/audio_demos/` 与 `outputs/final_stress_test/audio_demos/`。

---

## 仓库目录结构

```text
AHS/
├── simulator.py                  # Closed-Loop Acoustic Feedback Simulator（巴克豪森 MSG 标定、扬声器非线性与逐块闭环）
├── model.py                      # 1.47 M 单通道复数深度滤波网络（CausalDeepFilterAHS）、逐块缓存推理与 Loss1/Loss2
├── dataset.py                    # 在线 Teacher-Forcing 动态混音与房间共振纯音增强 (Howl-Aug)
├── prepare_full_data.py          # LibriSpeech 按说话人隔离切分 + 500 个会议室 RIR 生成
├── train.py                      # GPU 训练脚本（分口径验证、防降音量监控与曲线绘制）
├── eval_final_ablation.py        # 40 人 x 40 房常规五线闭环消融评估（-6 ~ +8 dB）
├── eval_stress_limit.py          # 20 人 x 20 房极限压力测试（+10 ~ +21 dB）
├── run.sh                        # 一键复现训练与评估脚本
├── requirements.txt              # Python 依赖清单
└── outputs/
    ├── exp1_loss1/               # Exp1 训练日志、曲线与最优权重
    ├── exp2_loss2/               # Exp2 训练日志、曲线与最优权重
    ├── exp3_howl_aug/            # Exp3 训练日志、曲线与最优权重
    ├── final_closed_loop/        # 正式闭环评估 JSON/CSV、图表与试听音频
    └── final_stress_test/        # 极限压力测试 JSON/CSV、图表与试听音频
```

---

## 快速复现（Reproducing the Main Results）

### 1. 环境安装与数据准备

```bash
git clone [https://github.com/yiningchen0317/AHS.git](https://github.com/yiningchen0317/AHS.git)
cd AHS
pip install -r requirements.txt
```

下载开源语音库 LibriSpeech（`dev-clean` 与 `test-clean`）并解压至 `data/raw/LibriSpeech/`，随后运行脚本生成说话人与房间双隔离划分及 500 个虚拟会议室 RIR：

```bash
python prepare_full_data.py
```

### 2. 方式一：一键复现（推荐）

```bash
bash run.sh
```

> 说明：`run.sh` 将按顺序自动执行三组消融模型训练与闭环评测（单卡 NVIDIA A10 总耗时约 20–25 分钟）。

### 3. 方式二：分步运行

```bash
# 训练三组消融模型（单卡 NVIDIA A10 共约 18 分钟）
python train.py --loss-type loss1 --out-dir outputs/exp1_loss1 --epochs 35 --batch-size 32 --train-samples 3200
python train.py --loss-type loss2 --out-dir outputs/exp2_loss2 --epochs 35 --batch-size 32 --train-samples 3200
python train.py --loss-type loss2 --aug-howling --out-dir outputs/exp3_howl_aug --epochs 35 --batch-size 32 --train-samples 3200

# 仅运行闭环评估（仓库 outputs/ 中已附带训练好的最优权重，可直接跳过训练复现主实验结果）
python eval_final_ablation.py --num-trials 40
python eval_stress_limit.py --num-trials 20
```

---

## 参考与致谢（Reference & Credits）

- **Reference Paper**：Zhang, Yu & Yu (2023), *Deep Learning for Joint Acoustic Echo and Acoustic Howling Suppression in Hybrid Meetings* (`arXiv:2305.01637`). 本项目沿用其 Teacher-Forcing 训练策略、复数频域深度滤波思想与相关性损失消融主线，剥离 AEC 支路并面向单通道纯 AHS 任务重构为 1.47 M 轻量网络，同时补充了尺度敏感防降音量损失与 `Howl-Aug` 物理共振纯音增强。
- **Open-Source Data & Libraries**：LibriSpeech (`dev-clean` / `test-clean`), PyTorch, `pyroomacoustics`, `pystoi`, NumPy, SciPy, `soundfile`, Matplotlib.
