from typing import Callable, Dict, Optional
import numpy as np
from scipy.signal import lfilter


def apply_loudspeaker_nonlinearity(x: np.ndarray, alpha: float = 0.8, clip_limit: float = 1.0) -> np.ndarray:
    """
    模拟扬声器/功放非线性失真（对应论文 4.1 节的硬削波 + Sigmoid 饱和）。
    注：alpha * tanh(x / alpha) 等价于对称 Sigmoid，且在 x=0 处斜率严格为 1，
    即小信号线性区增益不变，大信号起啸时平滑限幅在 (-alpha, +alpha) 内，避免发散成 NaN。
    """
    x_clipped = np.clip(x, -clip_limit, clip_limit)
    return alpha * np.tanh(x_clipped / alpha)


def normalize_rir(rir: np.ndarray) -> np.ndarray:
    """将 RIR 归一化为单位能量（L2 范数为 1），便于把环路增益统一归口到标量 G。"""
    norm = np.linalg.norm(rir) + 1e-12
    return (rir / norm).astype(np.float64)


def compute_barkhausen_msg(
    h_fb: np.ndarray,
    delay_samples: int,
    sr: int = 16000,
    n_fft: int = 65536,
) -> Dict[str, float]:
    """
    根据巴克豪森稳定性判据（Barkhausen Stability Criterion）计算理论最大稳定增益 (MSG)
    以及最先起啸的预测频率。
    开环单位增益传递函数：L0(f) = H_fb(f) * exp(-j * 2*pi*f * delay_samples / sr)
    起啸条件：相位为 0 (mod 2*pi) 且 G * |L0(f)| >= 1。
    """
    h_fb = np.asarray(h_fb, dtype=np.float64)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    H_fb = np.fft.rfft(h_fb, n=n_fft)
    L0 = H_fb * np.exp(-1j * 2.0 * np.pi * freqs * delay_samples / sr)

    re = np.real(L0)
    im = np.imag(L0)

    # 寻找同相正反馈频点：虚部过零且实部 > 0（避开 0 Hz 直流分量）
    cross_freqs = []
    cross_mags = []
    for i in range(1, len(freqs) - 1):
        if re[i] > 0 and re[i + 1] > 0 and (im[i] * im[i + 1] <= 0):
            denom = abs(im[i]) + abs(im[i + 1]) + 1e-15
            w = abs(im[i]) / denom
            f_c = (1.0 - w) * freqs[i] + w * freqs[i + 1]
            mag_c = (1.0 - w) * abs(L0[i]) + w * abs(L0[i + 1])
            cross_freqs.append(f_c)
            cross_mags.append(mag_c)

    cross_freqs = np.asarray(cross_freqs)
    cross_mags = np.asarray(cross_mags)
    idx = int(np.argmax(cross_mags))
    max_mag = float(cross_mags[idx])

    msg_linear = 1.0 / (max_mag + 1e-12)
    msg_db = 20.0 * np.log10(msg_linear)
    return {
        "msg_linear": msg_linear,
        "msg_db": float(msg_db),
        "pred_howl_freq_hz": float(cross_freqs[idx]),
        "max_open_loop_mag": max_mag,
    }


def run_closed_loop(
    near_speech: np.ndarray,
    h_fb: np.ndarray,
    loop_gain: float,
    delay_samples: int,
    block_size: int = 256,
    noise: Optional[np.ndarray] = None,
    processor: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    use_nonlinearity: bool = True,
    nl_alpha: float = 0.8,
) -> Dict[str, np.ndarray]:
    """
    严格逐块（block-by-block）闭环声学反馈仿真器。
    只要 delay_samples >= block_size，该实现与逐采样点递归在数学上完全等价。

    参数:
        near_speech: 麦克风处拾取到的目标近端语音 s1(t)
        h_fb: 扬声器到麦克风的反馈路径 RIR（建议先归一化）
        loop_gain: 线性环路增益 G
        delay_samples: 系统延迟采样点数 D（需 >= block_size）
        block_size: 每次处理的块长（默认 256 点 = 16 ms @ 16kHz）
        noise: 可选背景噪声 n(t)
        processor: 可选处理函数（输入当前块 mic_block，输出增强后的 proc_block；None 表示直通 Bypass）
    """
    if delay_samples < block_size:
        raise ValueError(f"delay_samples ({delay_samples}) 必须 >= block_size ({block_size})")

    near_speech = np.asarray(near_speech, dtype=np.float64)
    h_fb = np.asarray(h_fb, dtype=np.float64)
    total_len = len(near_speech)

    if noise is None:
        noise = np.zeros(total_len, dtype=np.float64)
    else:
        noise = np.asarray(noise, dtype=np.float64)[:total_len]

    # 补齐到 block_size 的整数倍，最后再截回原长
    pad_len = (-total_len) % block_size
    if pad_len > 0:
        near_padded = np.pad(near_speech, (0, pad_len))
        noise_padded = np.pad(noise, (0, pad_len))
    else:
        near_padded = near_speech
        noise_padded = noise

    n_samples = len(near_padded)
    mic_out = np.zeros(n_samples, dtype=np.float64)
    proc_out = np.zeros(n_samples, dtype=np.float64)
    fb_out = np.zeros(n_samples, dtype=np.float64)

    # 精确延迟线与 FIR 滤波器状态（保证跨块卷积无缝连续）
    delay_line = np.zeros(delay_samples, dtype=np.float64)
    zi = np.zeros(max(len(h_fb) - 1, 0), dtype=np.float64)

    for start in range(0, n_samples, block_size):
        end = start + block_size

        # 1. 从延迟线取出 D 个采样点之前的处理后输出 u(t - D)
        delayed_u = delay_line[:block_size]

        # 2. 经过功放增益和扬声器非线性
        spk_in = loop_gain * delayed_u
        if use_nonlinearity:
            spk_sig = apply_loudspeaker_nonlinearity(spk_in, alpha=nl_alpha)
        else:
            spk_sig = spk_in

        # 3. 经过房间声学反馈路径 h_fb 传回麦克风
        if len(zi) > 0:
            fb_block, zi = lfilter(h_fb, [1.0], spk_sig, zi=zi)
        else:
            fb_block = h_fb[0] * spk_sig

        # 4. 麦克风混合信号 y(t) = s1(t) + n(t) + d_fb(t)
        mic_block = near_padded[start:end] + noise_padded[start:end] + fb_block

        # 5. 送入算法模块（Bypass 时直接输出原信号）
        if processor is None:
            out_block = mic_block
        else:
            out_block = np.asarray(processor(mic_block), dtype=np.float64)

        # 6. 将本块输出送入延迟线尾部，驱动后续回放
        delay_line = np.concatenate([delay_line[block_size:], out_block])

        mic_out[start:end] = mic_block
        proc_out[start:end] = out_block
        fb_out[start:end] = fb_block

    return {
        "mic": mic_out[:total_len].astype(np.float32),
        "proc": proc_out[:total_len].astype(np.float32),
        "feedback": fb_out[:total_len].astype(np.float32),
    }