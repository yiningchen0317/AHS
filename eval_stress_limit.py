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
    parser.add_argument("--out-dir", type=str, default="outputs/final_stress_test")
    parser.add_argument("--num-trials", type=int, default=20)
    args = parser.parse_args()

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
        net = CausalDeepFilterAHS()
        ckpt = load_ckpt_safe(ckpt_path)
        net.load_state_dict(ckpt["model"])
        net.eval()
        processors[name] = StreamingAHSProcessor(net, device="cpu")

    with open(str(base_dir / args.splits_json), "r", encoding="utf-8") as f:
        split_meta = json.load(f)

    chosen_rel = pick_diverse_test_speeches(split_meta["files"]["test"], args.num_trials, seed=2026)
    test_rooms = sorted((base_dir / args.rir_dir).glob("*.npz"))[: args.num_trials]
    n_trials = min(len(chosen_rel), len(test_rooms))

    rng = np.random.default_rng(2026)
    trials = []
    for i in range(n_trials):
        wav, sr = sf.read(str(base_dir / chosen_rel[i]), dtype="float64")
        if wav.ndim > 1:
            wav = wav[:, 0]
        assert sr == SR
        room = np.load(str(test_rooms[i]))
        h_near = normalize_rir(room["h_near"])
        h_fb = normalize_rir(room["h_fb"])

        s1_4s = fftconvolve(wav[:SPEECH_LEN], h_near)[:SPEECH_LEN]
        s1_4s = s1_4s * (0.04 / (np.sqrt(np.mean(s1_4s ** 2)) + 1e-12))
        s1 = np.concatenate([s1_4s, np.zeros(TAIL_LEN, dtype=np.float64)])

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

    stress_gains = [+10.0, +12.0, +15.0, +18.0, +21.0]
    methods = [m[0] for m in model_specs]
    results = {m: {"howl_rate": [], "tail_rms": [], "sdr": [], "stoi": []} for m in methods}
    csv_rows = []
    all_records = []

    print(f"极限压力测试: {n_trials} 组全新 (说话人, 房间) | 增益扫描: {stress_gains} dB")
    print(f"{'相对MSG':>7} | {'方法':<16} | {'起啸率':>7} | {'尾段RMS':>9} | {'语音SDR':>9} | {'STOI':>6}")
    print("-" * 74)

    t_all = time.time()
    for rg in stress_gains:
        t0 = time.time()
        buf = {m: {"howl": [], "tail_rms": [], "sdr": [], "stoi": []} for m in methods}

        for tr in trials:
            g_lin = tr["theory"]["msg_linear"] * (10.0 ** (rg / 20.0))
            s1, h_fb, d_samp = tr["s1"], tr["h_fb"], tr["delay_samples"]

            sigs = {}
            t_rms_map = {}
            for m_name, proc in processors.items():
                proc.reset()
                sig = run_closed_loop(s1, h_fb, g_lin, d_samp, BLOCK_SIZE, processor=proc)["proc"]
                sigs[m_name] = sig

                est_sp = sig[BLOCK_SIZE:SPEECH_LEN]
                ref_sp = s1[: SPEECH_LEN - BLOCK_SIZE]
                t_rms, is_h = measure_tail_stats(sig, TAIL_START)
                t_rms_map[m_name] = t_rms

                buf[m_name]["howl"].append(is_h)
                buf[m_name]["tail_rms"].append(t_rms)
                buf[m_name]["sdr"].append(calc_sdr_np(est_sp, ref_sp))
                buf[m_name]["stoi"].append(calc_stoi_safe(est_sp, ref_sp, SR))

            all_records.append({
                "gain_db": rg,
                "trial_id": tr["id"],
                "delay_ms": tr["delay_ms"],
                "g_lin": g_lin,
                "tr": tr,
                "sigs": sigs,
                "t_e1": t_rms_map["Exp1 (Loss1)"],
                "t_e2": t_rms_map["Exp2 (Loss2)"],
                "t_e3": t_rms_map["Exp3 (Howl-Aug)"],
            })

        for m in methods:
            hr = 100.0 * float(np.mean(buf[m]["howl"]))
            trms = float(np.mean(buf[m]["tail_rms"]))
            sdr_m = float(np.mean(buf[m]["sdr"]))
            stoi_m = float(np.mean(buf[m]["stoi"]))
            results[m]["howl_rate"].append(hr)
            results[m]["tail_rms"].append(trms)
            results[m]["sdr"].append(sdr_m)
            results[m]["stoi"].append(stoi_m)
            csv_rows.append({
                "rel_gain_db": rg,
                "method": m,
                "howling_rate_pct": round(hr, 2),
                "tail_rms_db": round(trms, 2),
                "speech_sdr_db": round(sdr_m, 2),
                "stoi": round(stoi_m, 4),
            })
            print(
                f"{rg:+6.1f}dB | {m:<16} | {hr:6.1f}% | {trms:9.2f} | "
                f"{sdr_m:+9.2f} | {stoi_m:6.3f}",
                flush=True,
            )
        print(f"  (耗时 {time.time() - t0:.1f}s)", flush=True)
        print("-" * 74, flush=True)

    with open(str(out_dir / "stress_metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"n_trials": n_trials, "rel_gains_db": stress_gains, "results": results}, f, indent=2)
    with open(str(out_dir / "stress_summary.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    # 1. 绘制极限压力曲线（自动拼接之前 final_metrics.json 中的 -6 ~ +8 dB 数据，画出完整 -6 ~ +21 dB 曲线）
    prev_json = base_dir / "outputs/final_closed_loop/final_metrics.json"
    if prev_json.exists():
        with open(str(prev_json), "r", encoding="utf-8") as f:
            prev = json.load(f)
        plot_gains = prev["rel_gains_db"] + stress_gains
        plot_data = {}
        for m in methods:
            plot_data[m] = {
                k: prev["results"][m][k] + results[m][k]
                for k in ("howl_rate", "tail_rms", "sdr", "stoi")
            }
        title_suffix = "Full Range (-6 to +21 dB, +10~+21 dB on 20 Unseen Pairs)"
    else:
        plot_gains = stress_gains
        plot_data = results
        title_suffix = "High-Gain Stress Test (+10 to +21 dB)"

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.8), dpi=160)
    styles = {
        "Exp1 (Loss1)": ("D-.", "#9467bd", 2.0),
        "Exp2 (Loss2)": ("s-", "#1f77b4", 2.2),
        "Exp3 (Howl-Aug)": ("P-", "#2ca02c", 2.5),
    }
    for m, (sty, col, lw) in styles.items():
        axes[0, 0].plot(plot_gains, plot_data[m]["howl_rate"], sty, color=col, lw=lw, label=m)
        axes[0, 1].plot(plot_gains, plot_data[m]["tail_rms"], sty, color=col, lw=lw, label=m)
        axes[1, 0].plot(plot_gains, plot_data[m]["sdr"], sty, color=col, lw=lw, label=m)
        axes[1, 1].plot(plot_gains, plot_data[m]["stoi"], sty, color=col, lw=lw, label=m)

    for ax in axes.flat:
        ax.axvline(0.0, color="gray", ls="--", lw=1)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9)
        ax.set_xlabel("Loop Gain Relative to Theoretical MSG (dB)")

    axes[0, 0].set_title("(a) Howling Occurrence Rate vs. Extreme Gain")
    axes[0, 0].set_ylabel("Howling Rate (%)")
    axes[0, 0].set_ylim(-5, 108)

    axes[0, 1].axhline(-30.0, color="black", ls=":", lw=1, label="Threshold (-30 dBFS)")
    axes[0, 1].set_title("(b) Post-Speech Tail RMS Energy")
    axes[0, 1].set_ylabel("Tail RMS (dBFS)")

    axes[1, 0].set_title("(c) Active-Speech Closed-Loop SDR")
    axes[1, 0].set_ylabel("Aligned Speech SDR (dB)")

    axes[1, 1].set_title("(d) Speech Intelligibility (STOI)")
    axes[1, 1].set_ylabel("STOI")

    plt.suptitle(f"Added Stable Gain (ASG) Limit Stress Test: {title_suffix}", fontsize=12)
    plt.tight_layout()
    plt.savefig(str(out_dir / "stress_limit_curves.png"))

    # 2. 抓取两个高价值语谱图案例并保存试听音频：
    #    案例 1 (优势对比)：Exp2 已经起啸 (> -30 dB) 但 Exp3 仍稳稳压住的差距最大样本
    adv_pool = [r for r in all_records if r["t_e2"] > -30.0 and r["t_e3"] <= -30.0]
    adv_case = max(adv_pool if adv_pool else all_records, key=lambda r: r["t_e2"] - r["t_e3"])

    #    案例 2 (Exp3 真正破防案例)：挑选 Exp3 最早破防 (>-30 dB) 且尾段最响的样本；若全未破防则取最响者
    e3_broken = [r for r in all_records if r["t_e3"] > -30.0]
    if e3_broken:
        first_break_gain = min(r["gain_db"] for r in e3_broken)
        fail_case = max([r for r in e3_broken if r["gain_db"] == first_break_gain], key=lambda r: r["t_e3"])
    else:
        fail_case = max(all_records, key=lambda r: r["t_e3"])

    for tag, rec in [("exp3_advantage", adv_case), ("exp3_failure", fail_case)]:
        tr = rec["tr"]
        byp = run_closed_loop(tr["s1"], tr["h_fb"], rec["g_lin"], tr["delay_samples"], BLOCK_SIZE, processor=None)["proc"]
        g_tag = f"pos{int(rec['gain_db'])}dB"
        sf.write(str(audio_dir / f"{tag}_{g_tag}_ref.wav"), tr["s1"].astype(np.float32), SR)
        sf.write(str(audio_dir / f"{tag}_{g_tag}_bypass.wav"), byp.astype(np.float32), SR)
        sf.write(str(audio_dir / f"{tag}_{g_tag}_exp1.wav"), rec["sigs"]["Exp1 (Loss1)"].astype(np.float32), SR)
        sf.write(str(audio_dir / f"{tag}_{g_tag}_exp2.wav"), rec["sigs"]["Exp2 (Loss2)"].astype(np.float32), SR)
        sf.write(str(audio_dir / f"{tag}_{g_tag}_exp3.wav"), rec["sigs"]["Exp3 (Howl-Aug)"].astype(np.float32), SR)

    fig2, axes2 = plt.subplots(2, 3, figsize=(15, 7.5), dpi=150)
    rows_info = [
        (f"Exp3 Advantage @ MSG+{adv_case['gain_db']:.0f}dB (Trial #{adv_case['trial_id']})", adv_case),
        (f"Exp3 Breakdown @ MSG+{fail_case['gain_db']:.0f}dB (Trial #{fail_case['trial_id']})", fail_case),
    ]
    for row_idx, (prefix, rec) in enumerate(rows_info):
        panels = [
            (f"Exp1 Loss1 (Tail={rec['t_e1']:.1f} dB)", rec["sigs"]["Exp1 (Loss1)"]),
            (f"Exp2 Loss2 (Tail={rec['t_e2']:.1f} dB)", rec["sigs"]["Exp2 (Loss2)"]),
            (f"Exp3 Howl-Aug (Tail={rec['t_e3']:.1f} dB)", rec["sigs"]["Exp3 (Howl-Aug)"]),
        ]
        for col_idx, (sub_t, sig) in enumerate(panels):
            ax = axes2[row_idx, col_idx]
            ax.specgram(sig, NFFT=512, Fs=SR, noverlap=256, cmap="inferno", vmin=-100, vmax=-15)
            ax.axvline(4.0, color="cyan", ls="--", lw=1)
            ax.set_title(sub_t, fontsize=10)
            if col_idx == 0:
                ax.set_ylabel(f"{prefix}\nFrequency (Hz)", fontsize=8.5)
            ax.set_xlabel("Time (s)")

    plt.suptitle("Extreme-Gain Stress Case Study: Exp1 vs. Exp2 vs. Exp3", fontsize=12)
    plt.tight_layout()
    plt.savefig(str(out_dir / "stress_failure_case.png"))

    print(f"\n极限压力测试完成！总耗时: {time.time() - t_all:.1f}s")
    print(f"结果保存在: {out_dir}")


if __name__ == "__main__":
    main()