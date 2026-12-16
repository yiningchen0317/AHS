from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve, lfilter
import torch
from torch.utils.data import Dataset

from simulator import apply_loudspeaker_nonlinearity, normalize_rir


def synthesize_resonant_howling(
    h_fb: np.ndarray,
    clip_len: int,
    sr: int,
    target_rms: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    针对 Trial #9 暴露的“Teacher-Forcing 没见过窄带纯音啸叫”问题设计的物理感知增强：
    从当前房间反馈路径 h_fb 的真实幅频共振峰中抽取 1~2 个频率，合成带起振包络与
    扬声器饱和谐波的窄带自激啸叫，让模型学会在语音段与静音尾段同时精准切除纯音。
    """
    n_fft = 4096
    H_mag = np.abs(np.fft.rfft(h_fb, n=n_fft))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)

    # 在 [300, 7500] Hz 寻找房间反馈路径的局部共振峰
    local_max = (H_mag[1:-1] > H_mag[:-2]) & (H_mag[1:-1] > H_mag[2:])
    peak_indices = np.where(local_max)[0] + 1
    valid_peaks = [
        idx for idx in peak_indices if 300.0 <= freqs[idx] <= 7500.0
    ]
    if valid_peaks:
        valid_peaks.sort(key=lambda idx: H_mag[idx], reverse=True)
        top_peak_freqs = [float(freqs[idx]) for idx in valid_peaks[:15]]
    else:
        top_peak_freqs = []

    t = np.arange(clip_len, dtype=np.float64) / sr
    n_tones = int(rng.integers(1, 3))  # 1 或 2 根啸叫纯音
    howl_mix = np.zeros(clip_len, dtype=np.float64)

    for _ in range(n_tones):
        if top_peak_freqs and rng.random() < 0.75:
            f0 = float(rng.choice(top_peak_freqs)) + float(rng.uniform(-12.0, 12.0))
            f0 = float(np.clip(f0, 250.0, 7600.0))
        else:
            f0 = float(rng.uniform(300.0, 7500.0))

        phi = float(rng.uniform(0.0, 2.0 * np.pi))
        t0 = float(rng.uniform(0.0, 2.2))       # 随机起振时刻
        tau = float(rng.uniform(0.08, 0.55))    # 指数爬升时间常数
        env = np.where(t < t0, 0.0, 1.0 - np.exp(-(t - t0) / tau))

        tone = env * np.sin(2.0 * np.pi * f0 * t + phi)
        # 50% 概率过一次扬声器非线性，模拟起啸饱和后的奇次谐波
        if rng.random() < 0.5:
            drive = float(rng.uniform(1.0, 2.8))
            tone = apply_loudspeaker_nonlinearity(drive * tone, alpha=0.8)

        howl_mix += float(rng.uniform(0.5, 1.0)) * tone

    # 控制啸叫纯音相对近端语音的信噪比 (SHR: -12 ~ +10 dB)
    howl_rms = np.sqrt(np.mean(howl_mix ** 2) + 1e-12)
    shr_db = float(rng.uniform(-12.0, 10.0))
    desired_rms = target_rms * (10.0 ** (-shr_db / 20.0))
    return howl_mix * (desired_rms / howl_rms)


class TeacherForcingAHSDataset(Dataset):
    """
    正式版在线 Teacher-Forcing 数据集（支持多进程 DataLoader 与闭环啸叫感知增强）。
    """

    def __init__(
        self,
        speech_files: List[Path],
        room_files: List[Path],
        sr: int = 16000,
        clip_len: int = 64000,  # 4 秒
        samples_per_epoch: int = 3200,
        delay_range_sec: Tuple[float, float] = (0.10, 0.30),
        sfr_range_db: Tuple[float, float] = (-15.0, 10.0),
        clean_prob: float = 0.15,
        noise_prob: float = 0.55,
        snr_range_db: Tuple[float, float] = (18.0, 40.0),
        aug_howling: bool = False,
        howling_prob: float = 0.45,
        seed: int = 42,
        fixed: bool = False,
    ):
        self.speech_files = [str(p) for p in speech_files]
        self.sr = sr
        self.clip_len = clip_len
        self.samples_per_epoch = samples_per_epoch
        self.delay_range = (
            int(delay_range_sec[0] * sr),
            int(delay_range_sec[1] * sr),
        )
        self.sfr_range_db = sfr_range_db
        self.clean_prob = clean_prob
        self.noise_prob = noise_prob
        self.snr_range_db = snr_range_db
        self.aug_howling = aug_howling
        self.howling_prob = howling_prob
        self.seed = seed
        self.fixed = fixed

        # 房间 RIR 体量很小（400 个约 50 MB），直接常驻内存提速
        self.rooms = []
        for path in room_files:
            data = np.load(str(path))
            self.rooms.append((
                normalize_rir(data["h_near"]),
                normalize_rir(data["h_fb"]),
            ))

    def __len__(self) -> int:
        return self.samples_per_epoch

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        if self.fixed:
            rng = np.random.default_rng(self.seed + idx)
        else:
            rng = np.random.default_rng()

        # 1. 随机读取一条干声并抽取一个房间
        sp_path = self.speech_files[int(rng.integers(0, len(self.speech_files)))]
        speech, file_sr = sf.read(sp_path, dtype="float64")
        if speech.ndim > 1:
            speech = speech[:, 0]
        assert file_sr == self.sr, f"采样率不匹配: {file_sr} != {self.sr}"

        h_near, h_fb = self.rooms[int(rng.integers(0, len(self.rooms)))]

        if len(speech) >= self.clip_len:
            start = int(rng.integers(0, len(speech) - self.clip_len + 1))
            s_raw = speech[start : start + self.clip_len]
        else:
            s_raw = np.pad(speech, (0, self.clip_len - len(speech)))

        # 2. 构造近端目标语音 s1 = s * h_near，随机化目标音量
        s1 = fftconvolve(s_raw, h_near)[: self.clip_len]
        target_rms = float(rng.uniform(0.025, 0.075))
        s1_rms = np.sqrt(np.mean(s1 ** 2) + 1e-12)
        s1 = s1 * (target_rms / s1_rms)

        # 3. 按 Teacher-Forcing 生成反馈声（Exp 3 额外注入静音尾段与共振纯音）
        if rng.random() < self.clean_prob:
            d_fb = np.zeros_like(s1)
            has_fb = 0.0
        else:
            # Exp 3：35% 概率在尾段模拟人停止说话，让模型学会在静音期也彻底掐死啸叫
            if self.aug_howling and rng.random() < 0.35:
                end_idx = int(rng.uniform(2.2, 3.3) * self.sr)
                fade = 320  # 20 ms 平滑淡出
                s1[end_idx - fade : end_idx] *= np.linspace(1.0, 0.0, fade)
                s1[end_idx:] = 0.0

            delay = int(rng.integers(self.delay_range[0], self.delay_range[1] + 1))
            s1_delayed = np.zeros_like(s1)
            s1_delayed[delay:] = s1[:-delay]

            d_lin = fftconvolve(s1_delayed, h_fb)[: self.clip_len]
            d_lin_rms = np.sqrt(np.mean(d_lin ** 2) + 1e-12)
            sfr_db = float(rng.uniform(self.sfr_range_db[0], self.sfr_range_db[1]))
            gain = (target_rms / d_lin_rms) * (10.0 ** (-sfr_db / 20.0))

            spk_sig = apply_loudspeaker_nonlinearity(gain * s1_delayed, alpha=0.8)
            d_fb = fftconvolve(spk_sig, h_fb)[: self.clip_len]

            # Exp 3 核心：叠加房间共振频点的窄带纯音啸叫 + 谐波
            if self.aug_howling and rng.random() < self.howling_prob:
                howl_tone = synthesize_resonant_howling(
                    h_fb=h_fb,
                    clip_len=self.clip_len,
                    sr=self.sr,
                    target_rms=target_rms,
                    rng=rng,
                )
                d_fb = d_fb + howl_tone

            has_fb = 1.0

        # 4. 会议室背景底噪（混合白噪声与低通空调风扇底噪）
        if rng.random() < self.noise_prob:
            snr_db = float(rng.uniform(self.snr_range_db[0], self.snr_range_db[1]))
            noise = rng.standard_normal(self.clip_len)
            if rng.random() < 0.5:
                noise = lfilter([1.0], [1.0, -0.85], noise)
            noise_rms = target_rms * (10.0 ** (-snr_db / 20.0))
            noise = noise * (noise_rms / (np.sqrt(np.mean(noise ** 2)) + 1e-12))
        else:
            noise = np.zeros_like(s1)

        y = s1 + d_fb + noise

        return {
            "mic": torch.from_numpy(y.astype(np.float32)),
            "target": torch.from_numpy(s1.astype(np.float32)),
            "feedback": torch.from_numpy(d_fb.astype(np.float32)),
            "has_fb": torch.tensor(has_fb, dtype=torch.float32),
        }