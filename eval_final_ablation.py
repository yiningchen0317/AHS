import argparse
import csv
import json
import time
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve
from pystoi import stoi as calc_stoi_raw
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from simulator import compute_barkhausen_msg, normalize_rir, run_closed_loop
from model import CausalDeepFilterAHS, StreamingAHSProcessor


def load_ckpt_safe(path: Path):
    try:
        return torch.load(str(path), map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(str(path), map_location="cpu")


def calc_sdr_np(est: np.ndarray, ref: np.ndarray, eps: float = 1e-12) -> float:
    ref_e = float(np.sum(ref ** 2)) + eps
    err_e = float(np.sum((est - ref) ** 2)) + eps
    return float(10.0 * np.log10(ref_e / err_e))


def calc_lsd_np(est: np.ndarray, ref: np.ndarray, n_fft: int = 512, hop: int = 256) -> float:
    win = np.hanning(n_fft)
    n_frames = (len(ref) - n_fft) // hop + 1
    if n_frames <= 0:
        return float("nan")
    diffs = []
    for i in range(n_frames):
        s = i * hop
        e_mag = np.abs(np.fft.rfft(est[s : s + n_fft] * win)) + 1e-7
        r_mag = np.abs(np.fft.rfft(ref[s : s + n_fft] * win)) + 1e-7
        e_db = np.maximum(20.0 * np.log10(e_mag), -80.0)
        r_db = np.maximum(20.0 * np.log10(r_mag), -80.0)
        diffs.append(np.sqrt(np.mean((e_db - r_db) ** 2)))
    return float(np.mean(diffs))


def calc_stoi_safe(est: np.ndarray, ref: np.ndarray, sr: int = 16000) -> float:
    try:
        val = float(calc_stoi_raw(ref, est, sr, extended=False))
        return val if np.isfinite(val) else 0.0
    except Exception:
        return 0.0


def measure_tail_stats(sig: np.ndarray, tail_start: int):
    tail = sig[tail_start:]
    rms = np.sqrt(np.mean(tail ** 2) + 1e-12)
    rms_db = float(20.0 * np.log10(rms))
    is_howling = 1.0 if rms_db > -30.0 else 0.0
    return rms_db, is_howling


def pick_diverse_test_speeches(test_files, num_trials: int, seed: int = 2026):
    """优先从不同说话人中各抽 1 条语音，最大化测试说话人覆盖面。"""
    rng = np.random.default_rng(seed)
    spk_map = {}
    for rel_p in test_files:
        spk_id = Path(rel_p).parts[-3]
        spk_map.setdefault(spk_id, []).append(rel_p)

    spk_ids = sorted(spk_map.keys())
    rng.shuffle(spk_ids)
    chosen = []
    for sid in spk_ids[:num_trials]:
        utts = spk_map[sid]
        chosen.append(utts[int(rng.integers(0, len(utts)))])
    return chosen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits-json", type=str, default="data/full_meta/speech_splits.json")
    parser.add_argument("--rir-dir", type=str, default="data/full_rirs/test")
    parser.add_argument("--out-dir", type=str, default="outputs/final_closed_loop")
    parser.add_argument("--num-trials", type=int, default=30)
    args = parser.parse_args()

    # batch=1 流式逐帧在 CPU 上限制线程数可避免线程同步开销，反而更快
    torch.set_num_threads(2)

    base_dir = Path(__file__).resolve().parent
    out_dir = base_dir / args.out_dir
    audio_dir = out_dir / "audio_demos"
    out_dir.mkdir(parents=True, exist_ok=True)
    audio_dir.mkdir(parents=True, exist_ok=True)

    SR = 16000
    BLOCK_SIZE = 256
    SPEECH_LEN = 4 * SR
    TAIL_LEN = 2 * SR
    TAIL_START = int(4.5 * SR)

    model_specs = [
        ("Exp1 (Loss1)", base_dir / "outputs/exp1_loss1/best_model.pt"),
        ("Exp2 (Loss2)", base_dir / "outputs/exp2_loss2/best_model.pt"),
        ("Exp3 (Howl-Aug)", base_dir / "outputs/exp3_howl_aug/best_model.pt"),
    ]

    processors = {}
    for name, ckpt_path in model_specs:
        assert ckpt_path.exists(), f"未找到权重文件: {ckpt_path}"
        net = CausalDeepFilterAHS()
        ckpt = load_ckpt_safe(ckpt_path)
        net.load_state_dict(ckpt["model"])
        net.eval()
        processors[name] = StreamingAHSProcessor(net, device="cpu")
        print(f"已加载 {name:<16s} <- {ckpt_path.name} (Epoch {ckpt.get('epoch', '?')})")

    with open(str(base_dir / args.splits_json), "r", encoding="utf-8") as f:
        split_meta = json.load(f)

    chosen_rel_speeches = pick_diverse_test_speeches(
        split_meta["files"]["test"], num_trials=args.num_trials, seed=2026
    )
    test_rooms = sorted((base_dir / args.rir_dir).glob("*.npz"))[: args.num_trials]
    n_trials = min(len(chosen_rel_speeches), len(test_rooms))

    rng = np.random.default_rng(2026)
    trials = []
    for i in range(n_trials):
        wav, sr = sf.read(str(base_dir / chosen_rel_speeches[i]), dtype="float64")
        if wav.ndim > 1:
            wav = wav[:, 0]
        assert sr == SR
        room = np.load(str(test_rooms[i]))
        h_near = normalize_rir(room["h_near"])
        h_fb = normalize_rir(room["h_fb"])

        s1_4s = fftconvolve(wav[:SPEECH_LEN], h_near)[:SPEECH_LEN]
        s1_4s = s1_4s * (0.04 / (np.sqrt(np.mean(s1_4s ** 2)) + 1e-12))
        s1 = np.concatenate([s1_4s, np.zeros(TAIL_LEN, dtype=np.float64)])

        # 在论文 [0.10, 0.30] s 范围内随机采样真实系统延迟
        delay_sec = float(rng.uniform(0.10, 0.30))
        delay_samples = int(round(delay_sec * SR))
        theory = compute_barkhausen_msg(h_fb, delay_samples=delay_samples, sr=SR)
        trials.append({
            "id": i,
            "s1": s1,
            "h_fb": h_fb,
            "delay_samples": delay_samples,
            "delay_ms": delay_sec * 1000.0,
            "theory": theory,
        })

    print(f"\n正式闭环测试集: {n_trials} 位全新说话人 x {n_trials} 个全新房间 (延迟 100~300 ms)")

    # === 1. 无反馈纯净语音透传检查（排除降音量作弊） ===
    clean_summary = {}
    print("=" * 84)
    print("[排除降音量验证] 无反馈纯净语音透传检查:")
    for name, proc in processors.items():
        ratios, sdrs, stois = [], [], []
        for tr in trials:
            proc.reset()
            res = run_closed_loop(
                tr["s1"], tr["h_fb"], 0.0, tr["delay_samples"], BLOCK_SIZE, processor=proc
            )
            est_sp = res["proc"][BLOCK_SIZE:SPEECH_LEN]
            ref_sp = tr["s1"][: SPEECH_LEN - BLOCK_SIZE]
            r = float(
                np.sqrt(np.mean(est_sp ** 2) + 1e-12)
                / np.sqrt(np.mean(ref_sp ** 2) + 1e-12)
            )
            ratios.append(r)
            sdrs.append(calc_sdr_np(est_sp, ref_sp))
            stois.append(calc_stoi_safe(est_sp, ref_sp, SR))

        mean_r = float(np.mean(ratios))
        gain_db = float(20.0 * np.log10(mean_r + 1e-12))
        clean_summary[name] = {
            "rms_ratio": mean_r,
            "gain_db": gain_db,
            "sdr_db": float(np.mean(sdrs)),
            "stoi": float(np.mean(stois)),
        }
        print(
            f"  {name:<16s} | RMS比: {mean_r:.3f} ({gain_db:+.2f} dB) | "
            f"透传SDR: {np.mean(sdrs):+6.2f} dB | STOI: {np.mean(stois):.4f}"
        )

    # 取 3 个模型里最保守（最低）的音量系数做等量静态降音量对照
    strict_vol_ratio = min(v["rms_ratio"] for v in clean_summary.values())
    print(f"  -> 对照组 'Matched Vol-Drop' 采用最严格静态衰减系数: {strict_vol_ratio:.3f}")
    print("=" * 84)

    # === 2. 多增益闭环扫描 ===
    rel_gains_db = [-6.0, -3.0, 0.0, +2.0, +4.0, +6.0, +8.0]
    all_methods = ["Bypass", "Matched Vol-Drop"] + [m[0] for m in model_specs]
    results = {
        m: {"howl_rate": [], "tail_rms": [], "sdr": [], "stoi": [], "lsd": []}
        for m in all_methods
    }

    inspect_gain = +4.0
    inspect_records = []
    csv_rows = []

    print(
        f"\n{'相对MSG':>7} | {'方法':<16} | {'起啸率':>7} | {'尾段RMS':>9} | "
        f"{'语音SDR':>9} | {'STOI':>6} | {'LSD':>6}"
    )
    print("-" * 84)

    t_all = time.time()
    for rg in rel_gains_db:
        t0 = time.time()
        buf = {
            m: {"howl": [], "tail_rms": [], "sdr": [], "stoi": [], "lsd": []}
            for m in all_methods
        }

        for tr in trials:
            g_lin = tr["theory"]["msg_linear"] * (10.0 ** (rg / 20.0))
            s1 = tr["s1"]
            h_fb = tr["h_fb"]
            d_samp = tr["delay_samples"]

            runs = {}
            runs["Bypass"] = (
                run_closed_loop(s1, h_fb, g_lin, d_samp, BLOCK_SIZE, processor=None)["proc"],
                0,
            )
            runs["Matched Vol-Drop"] = (
                run_closed_loop(
                    s1, h_fb, g_lin, d_samp, BLOCK_SIZE,
                    processor=lambda blk, k=strict_vol_ratio: k * blk,
                )["proc"],
                0,
            )
            for name, proc in processors.items():
                proc.reset()
                runs[name] = (
                    run_closed_loop(s1, h_fb, g_lin, d_samp, BLOCK_SIZE, processor=proc)["proc"],
                    BLOCK_SIZE,
                )

            for m_name, (sig, delay_comp) in runs.items():
                if delay_comp > 0:
                    est_sp = sig[delay_comp:SPEECH_LEN]
                    ref_sp = s1[: SPEECH_LEN - delay_comp]
                else:
                    est_sp = sig[:SPEECH_LEN]
                    ref_sp = s1[:SPEECH_LEN]

                t_rms, is_h = measure_tail_stats(sig, TAIL_START)
                buf[m_name]["howl"].append(is_h)
                buf[m_name]["tail_rms"].append(t_rms)
                buf[m_name]["sdr"].append(calc_sdr_np(est_sp, ref_sp))
                buf[m_name]["stoi"].append(calc_stoi_safe(est_sp, ref_sp, SR))
                buf[m_name]["lsd"].append(calc_lsd_np(est_sp, ref_sp))

            if rg == inspect_gain:
                t_byp, _ = measure_tail_stats(runs["Bypass"][0], TAIL_START)
                t_e2, _ = measure_tail_stats(runs["Exp2 (Loss2)"][0], TAIL_START)
                t_e3, _ = measure_tail_stats(runs["Exp3 (Howl-Aug)"][0], TAIL_START)
                inspect_records.append({
                    "id": tr["id"],
                    "delay_ms": tr["delay_ms"],
                    "pred_freq": tr["theory"]["pred_howl_freq_hz"],
                    "s1": s1,
                    "bypass": runs["Bypass"][0],
                    "exp1": runs["Exp1 (Loss1)"][0],
                    "exp2": runs["Exp2 (Loss2)"][0],
                    "exp3": runs["Exp3 (Howl-Aug)"][0],
                    "t_byp": t_byp,
                    "t_e2": t_e2,
                    "t_e3": t_e3,
                })

        for m in all_methods:
            hr = 100.0 * float(np.mean(buf[m]["howl"]))
            trms = float(np.mean(buf[m]["tail_rms"]))
            sdr_m = float(np.mean(buf[m]["sdr"]))
            stoi_m = float(np.mean(buf[m]["stoi"]))
            lsd_m = float(np.mean(buf[m]["lsd"]))

            results[m]["howl_rate"].append(hr)
            results[m]["tail_rms"].append(trms)
            results[m]["sdr"].append(sdr_m)
            results[m]["stoi"].append(stoi_m)
            results[m]["lsd"].append(lsd_m)

            csv_rows.append({
                "rel_gain_db": rg,
                "method": m,
                "howling_rate_pct": round(hr, 2),
                "tail_rms_db": round(trms, 2),
                "speech_sdr_db": round(sdr_m, 2),
                "stoi": round(stoi_m, 4),
                "lsd_db": round(lsd_m, 2),
            })
            print(
                f"{rg:+6.1f}dB | {m:<16} | {hr:6.1f}% | {trms:9.2f} | "
                f"{sdr_m:+9.2f} | {stoi_m:6.3f} | {lsd_m:6.2f}",
                flush=True,
            )
        print(f"  (本档增益耗时 {time.time() - t0:.1f}s)", flush=True)
        print("-" * 84, flush=True)

    # 保存结构化 JSON 与 CSV，方便写报告直接制表
    with open(str(out_dir / "final_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "n_trials": n_trials,
                "rel_gains_db": rel_gains_db,
                "clean_preservation": clean_summary,
                "strict_vol_ratio": strict_vol_ratio,
                "results": results,
            },
            f,
            indent=2,
        )
    with open(str(out_dir / "final_summary.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    # === 3. 绘制五线对比核心主图 (2x2) ===
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0), dpi=160)
    styles = {
        "Bypass": ("o--", "#d62728", 1.8),
        "Matched Vol-Drop": ("^:", "#ff7f0e", 1.8),
        "Exp1 (Loss1)": ("D-.", "#9467bd", 2.0),
        "Exp2 (Loss2)": ("s-", "#1f77b4", 2.2),
        "Exp3 (Howl-Aug)": ("P-", "#2ca02c", 2.5),
    }

    for m, (sty, col, lw) in styles.items():
        axes[0, 0].plot(rel_gains_db, results[m]["howl_rate"], sty, color=col, lw=lw, label=m)
        axes[0, 1].plot(rel_gains_db, results[m]["tail_rms"], sty, color=col, lw=lw, label=m)
        axes[1, 0].plot(rel_gains_db, results[m]["sdr"], sty, color=col, lw=lw, label=m)
        axes[1, 1].plot(rel_gains_db, results[m]["stoi"], sty, color=col, lw=lw, label=m)

    axes[0, 0].axvline(0.0, color="gray", ls="--", lw=1)
    axes[0, 0].set_title("(a) Howling Occurrence Rate (Lower is Better)")
    axes[0, 0].set_xlabel("Loop Gain Relative to Theoretical MSG (dB)")
    axes[0, 0].set_ylabel("Howling Rate (%)")
    axes[0, 0].set_ylim(-5, 108)
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend(fontsize=8.5)

    axes[0, 1].axvline(0.0, color="gray", ls="--", lw=1)
    axes[0, 1].axhline(-30.0, color="black", ls=":", lw=1, label="Howling Threshold (-30 dBFS)")
    axes[0, 1].set_title("(b) Post-Speech Tail RMS Energy (Lower is Better)")
    axes[0, 1].set_xlabel("Loop Gain Relative to Theoretical MSG (dB)")
    axes[0, 1].set_ylabel("Tail RMS (dBFS)")
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend(fontsize=8.5)

    axes[1, 0].axvline(0.0, color="gray", ls="--", lw=1)
    axes[1, 0].set_title("(c) Active-Speech Fidelity: Closed-Loop SDR (Higher is Better)")
    axes[1, 0].set_xlabel("Loop Gain Relative to Theoretical MSG (dB)")
    axes[1, 0].set_ylabel("Aligned Speech SDR (dB)")
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend(fontsize=8.5)

    axes[1, 1].axvline(0.0, color="gray", ls="--", lw=1)
    axes[1, 1].set_title("(d) Speech Intelligibility: STOI (Higher is Better)")
    axes[1, 1].set_xlabel("Loop Gain Relative to Theoretical MSG (dB)")
    axes[1, 1].set_ylabel("STOI (0 - 1)")
    axes[1, 1].set_ylim(0.2, 1.02)
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend(fontsize=8.5)

    plt.suptitle(
        f"Final Closed-Loop Ablation on {n_trials} Unseen Speakers & Rooms (LibriSpeech test-clean)",
        fontsize=12.5,
    )
    plt.tight_layout()
    plt.savefig(str(out_dir / "final_ablation_tradeoff.png"))

    # === 4. 绘制 +4 dB 案例对比图（Exp3 逆转案例 + Exp3 极限翻车案例）并保存试听音频 ===
    # 案例 A：Exp3 相对 Exp2 尾段压制幅度最大（逆转纯音翻车）
    showcase = max(inspect_records, key=lambda r: r["t_e2"] - r["t_e3"])
    # 案例 B：Exp3 尾段能量最高（最难的剩余失败案例）
    failure = max(inspect_records, key=lambda r: r["t_e3"])

    for tag, rec in [("showcase_pos4dB", showcase), ("failure_pos4dB", failure)]:
        sf.write(str(audio_dir / f"{tag}_ref.wav"), rec["s1"].astype(np.float32), SR)
        sf.write(str(audio_dir / f"{tag}_bypass.wav"), rec["bypass"].astype(np.float32), SR)
        sf.write(str(audio_dir / f"{tag}_exp1.wav"), rec["exp1"].astype(np.float32), SR)
        sf.write(str(audio_dir / f"{tag}_exp2.wav"), rec["exp2"].astype(np.float32), SR)
        sf.write(str(audio_dir / f"{tag}_exp3.wav"), rec["exp3"].astype(np.float32), SR)

    fig2, axes2 = plt.subplots(2, 3, figsize=(15, 7.5), dpi=150)
    rows_info = [
        (f"Improvement Case (Trial #{showcase['id']}, Delay={showcase['delay_ms']:.0f}ms)", showcase),
        (f"Hardest Case for Exp3 (Trial #{failure['id']}, Delay={failure['delay_ms']:.0f}ms)", failure),
    ]
    for row_idx, (prefix, rec) in enumerate(rows_info):
        panels = [
            (f"Bypass (Tail={rec['t_byp']:.1f} dB)", rec["bypass"]),
            (f"Exp2 Loss2 (Tail={rec['t_e2']:.1f} dB)", rec["exp2"]),
            (f"Exp3 Howl-Aug (Tail={rec['t_e3']:.1f} dB)", rec["exp3"]),
        ]
        for col_idx, (sub_t, sig) in enumerate(panels):
            ax = axes2[row_idx, col_idx]
            ax.specgram(sig, NFFT=512, Fs=SR, noverlap=256, cmap="inferno", vmin=-100, vmax=-15)
            ax.axvline(4.0, color="cyan", ls="--", lw=1)
            ax.set_title(f"{sub_t}", fontsize=10)
            if col_idx == 0:
                ax.set_ylabel(f"{prefix}\nFrequency (Hz)", fontsize=8.5)
            ax.set_xlabel("Time (s)")

    plt.suptitle("Closed-Loop Case Study @ MSG + 4 dB: Bypass vs. Standard TF (Exp2) vs. Howling-Aug (Exp3)", fontsize=12)
    plt.tight_layout()
    plt.savefig(str(out_dir / "final_case_study.png"))

    print(f"\n全部闭环消融评估完成！总耗时: {time.time() - t_all:.1f}s")
    print(f"图表、数据表与试听音频已保存至: {out_dir}")


if __name__ == "__main__":
    main()