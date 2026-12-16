cd /mnt/workspace/Project1215

# 实验 1：标准 Teacher-Forcing + Loss1（无相关性损失）
python train.py --loss-type loss1 --out-dir outputs/exp1_loss1 --epochs 35 --batch-size 32 --train-samples 3200

# 实验 2：论文标准 Teacher-Forcing + Loss2（加相关性损失）
python train.py --loss-type loss2 --out-dir outputs/exp2_loss2 --epochs 35 --batch-size 32 --train-samples 3200

# 实验 3：改进版 —— 闭环共振纯音增强 + Loss2（直击 Trial #9 纯音翻车问题）
python train.py --loss-type loss2 --aug-howling --out-dir outputs/exp3_howl_aug --epochs 35 --batch-size 32 --train-samples 3200