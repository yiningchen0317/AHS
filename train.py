import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dataset import TeacherForcingAHSDataset
from model import CausalDeepFilterAHS, PaperAHSLoss, compute_sdr, compute_si_sdr


def evaluate(model, loader, criterion, device):
    model.eval()
    loss_sum = 0.0
    n_batches = 0

    fb_in_sdrs, fb_out_sdrs = [], []
    clean_rms_ratios, all_rms_ratios = [], []

    with torch.no_grad():
        for batch in loader:
            mic = batch["mic"].to(device, non_blocking=True)
            tgt = batch["target"].to(device, non_blocking=True)
            fb = batch["feedback"].to(device, non_blocking=True)
            has_fb = batch["has_fb"].to(device, non_blocking=True)

            est = model(mic)
            stats = criterion(est, tgt, fb, has_fb)
            loss_sum += float(stats["loss"].item())
            n_batches += 1

            in_sdr = compute_sdr(mic, tgt)
            out_sdr = compute_sdr(est, tgt)

            est_rms = torch.sqrt(torch.mean(est ** 2, dim=-1) + 1e-12)
            tgt_rms = torch.sqrt(torch.mean(tgt ** 2, dim=-1) + 1e-12)
            rms_ratio = est_rms / tgt_rms

            all_rms_ratios.extend(rms_ratio.cpu().tolist())

            fb_mask = has_fb > 0.5
            clean_mask = ~fb_mask
            if fb_mask.any():
                fb_in_sdrs.extend(in_sdr[fb_mask].cpu().tolist())
                fb_out_sdrs.extend(out_sdr[fb_mask].cpu().tolist())
            if clean_mask.any():
                clean_rms_ratios.extend(rms_ratio[clean_mask].cpu().tolist())

    return {
        "loss": loss_sum / max(n_batches, 1),
        "fb_in_sdr": float(np.mean(fb_in_sdrs)) if fb_in_sdrs else float("nan"),
        "fb_out_sdr": float(np.mean(fb_out_sdrs)) if fb_out_sdrs else float("nan"),
        "clean_rms_ratio": float(np.mean(clean_rms_ratios)) if clean_rms_ratios else float("nan"),
        "all_rms_ratio": float(np.mean(all_rms_ratios)) if all_rms_ratios else float("nan"),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits-json", type=str, default="data/full_meta/speech_splits.json")
    parser.add_argument("--rir-root", type=str, default="data/full_rirs")
    parser.add_argument("--out-dir", type=str, default="outputs/exp2_loss2")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--train-samples", type=int, default=3200)
    parser.add_argument("--val-samples", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--loss-type", type=str, default="loss2", choices=["loss1", "loss2"])
    parser.add_argument("--aug-howling", action="store_true", help="启用闭环共振纯音增强 (Exp 3)")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    base_dir = Path(__file__).resolve().parent
    out_dir = base_dir / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    gpu_info = f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""
    print(f"使用设备: {device}{gpu_info}")

    with open(str(base_dir / args.splits_json), "r", encoding="utf-8") as f:
        split_meta = json.load(f)

    train_speeches = [base_dir / p for p in split_meta["files"]["train"]]
    val_speeches = [base_dir / p for p in split_meta["files"]["val"]]
    train_rooms = sorted((base_dir / args.rir_root / "train").glob("*.npz"))
    val_rooms = sorted((base_dir / args.rir_root / "val").glob("*.npz"))

    train_ds = TeacherForcingAHSDataset(
        speech_files=train_speeches,
        room_files=train_rooms,
        samples_per_epoch=args.train_samples,
        aug_howling=args.aug_howling,
        fixed=False,
    )
    # 验证集统一用固定标准 Teacher-Forcing（Exp 3 时同步开启纯音验证以便真实挑选权重）
    val_ds = TeacherForcingAHSDataset(
        speech_files=val_speeches,
        room_files=val_rooms,
        samples_per_epoch=args.val_samples,
        aug_howling=args.aug_howling,
        seed=2026,
        fixed=True,
    )

    pin = device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin,
        persistent_workers=(args.num_workers > 0),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=min(2, args.num_workers),
        pin_memory=pin,
    )

    model = CausalDeepFilterAHS().to(device)
    criterion = PaperAHSLoss(use_corr_loss=(args.loss_type == "loss2")).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-5
    )

    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"实验输出: {args.out_dir} | 参数量: {n_params/1e6:.2f} M | "
        f"损失: {args.loss_type} | 纯音增强: {args.aug_howling}"
    )
    print(
        f"训练集: {len(train_speeches)} 条语音 x {len(train_rooms)} 房间 | "
        f"验证集: {len(val_speeches)} 条语音 x {len(val_rooms)} 房间"
    )
    print("-" * 98)

    history = {
        "train_loss": [],
        "val_loss": [],
        "fb_out_sdr": [],
        "fb_in_sdr": [],
        "clean_rms": [],
        "all_rms": [],
    }
    best_val_sdr = -1e9

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        tr_loss_sum = 0.0
        n_tr = 0

        for batch in train_loader:
            mic = batch["mic"].to(device, non_blocking=True)
            tgt = batch["target"].to(device, non_blocking=True)
            fb = batch["feedback"].to(device, non_blocking=True)
            has_fb = batch["has_fb"].to(device, non_blocking=True)

            optimizer.zero_grad()
            est = model(mic)
            stats = criterion(est, tgt, fb, has_fb)
            stats["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            tr_loss_sum += float(stats["loss"].item())
            n_tr += 1

        scheduler.step()
        tr_loss = tr_loss_sum / max(n_tr, 1)
        val_stats = evaluate(model, val_loader, criterion, device)
        dt = time.time() - t0

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(val_stats["loss"])
        history["fb_out_sdr"].append(val_stats["fb_out_sdr"])
        history["fb_in_sdr"].append(val_stats["fb_in_sdr"])
        history["clean_rms"].append(val_stats["clean_rms_ratio"])
        history["all_rms"].append(val_stats["all_rms_ratio"])

        tag = ""
        if val_stats["fb_out_sdr"] > best_val_sdr:
            best_val_sdr = val_stats["fb_out_sdr"]
            torch.save(
                {
                    "model": model.state_dict(),
                    "epoch": epoch,
                    "val_fb_sdr": best_val_sdr,
                    "args": vars(args),
                },
                str(out_dir / "best_model.pt"),
            )
            tag = " *"

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} ({dt:4.1f}s) | "
            f"TrLoss {tr_loss:+6.2f} | ValLoss {val_stats['loss']:+6.2f} | "
            f"Fb SDR {val_stats['fb_in_sdr']:+5.2f} -> {val_stats['fb_out_sdr']:+5.2f} dB | "
            f"Clean RMS比 {val_stats['clean_rms_ratio']:.2f} | All RMS比 {val_stats['all_rms_ratio']:.2f}{tag}",
            flush=True,
        )

    with open(str(out_dir / "history.json"), "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4), dpi=140)
    epochs_x = range(1, args.epochs + 1)

    axes[0].plot(epochs_x, history["train_loss"], label="Train Loss")
    axes[0].plot(epochs_x, history["val_loss"], label="Val Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title(f"{args.out_dir}: Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs_x, history["fb_out_sdr"], "o-", label="Enhanced Fb SDR")
    axes[1].axhline(np.mean(history["fb_in_sdr"]), color="gray", linestyle="--", label="Unprocessed Fb SDR")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("SDR (dB)")
    axes[1].set_title("Validation Feedback SDR")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(epochs_x, history["clean_rms"], "s-", color="#2ca02c", label="Clean RMS Ratio")
    axes[2].axhline(1.0, color="red", linestyle="--", label="Ideal 1:1 (1.0)")
    axes[2].set_ylim(0.5, 1.3)
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Output / Target RMS")
    axes[2].set_title("Volume Preservation Check")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(str(out_dir / "training_curve.png"))
    print("-" * 98)
    print(f"训练完成！最优验证 Fb SDR: {best_val_sdr:+.2f} dB | 权重: {out_dir / 'best_model.pt'}")


if __name__ == "__main__":
    main()