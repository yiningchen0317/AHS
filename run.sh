#!/usr/bin/env bash
set -e

# 如尚未生成数据集与 500 个会议室 RIR，请先取消下一行注释（需提前将 LibriSpeech 解压至 data/raw/LibriSpeech/）
# python prepare_full_data.py

echo "=========================================="
echo "[1/5] Training Exp1 (Loss1: Scale-Sensitive SDR + Mag L1)"
echo "=========================================="
python train.py \
  --loss-type loss1 \
  --out-dir outputs/exp1_loss1 \
  --epochs 35 \
  --batch-size 32 \
  --train-samples 3200

echo "=========================================="
echo "[2/5] Training Exp2 (Loss2: Loss1 + Correlation Loss)"
echo "=========================================="
python train.py \
  --loss-type loss2 \
  --out-dir outputs/exp2_loss2 \
  --epochs 35 \
  --batch-size 32 \
  --train-samples 3200

echo "=========================================="
echo "[3/5] Training Exp3 (Loss2 + Howl-Aug)"
echo "=========================================="
python train.py \
  --loss-type loss2 \
  --aug-howling \
  --out-dir outputs/exp3_howl_aug \
  --epochs 35 \
  --batch-size 32 \
  --train-samples 3200

echo "=========================================="
echo "[4/5] Evaluating Closed-Loop Ablation (40 unseen pairs, MSG -6 ~ +8 dB)"
echo "=========================================="
python eval_final_ablation.py --num-trials 40

echo "=========================================="
echo "[5/5] Evaluating Extreme Stress Limit (20 unseen pairs, MSG +10 ~ +21 dB)"
echo "=========================================="
python eval_stress_limit.py --num-trials 20

echo "=========================================="
echo "All experiments and evaluations finished!"
echo "=========================================="
