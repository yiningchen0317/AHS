from typing import Dict, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalDeepFilterAHS(nn.Module):
    """
    严格因果的单通道深度滤波啸叫抑制网络（简化自论文 Fig. 3）。
    - STFT: 512 点 (32 ms 窗 / 16 ms 帧移，sqrt-Hann 窗保证完美重叠相加)
    - 频率编码器: 沿频率轴做 1D 卷积（零时间前瞻），用于捕捉窄带啸叫尖峰
    - 时序建模: 2 层单向 GRU（严格因果，流式推理只需维护隐藏状态）
    - 输出头: 因果复数深度滤波（融合当前帧及过去 K-1 帧复数频谱）
    """

    def __init__(
        self,
        n_fft: int = 512,
        hop_length: int = 256,
        hidden_size: int = 256,
        num_gru_layers: int = 2,
        df_taps: int = 3,
    ):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_freqs = n_fft // 2 + 1  # 257
        self.df_taps = df_taps

        win = torch.sqrt(torch.hann_window(n_fft, periodic=True))
        self.register_buffer("window", win)

        self.freq_enc = nn.Sequential(
            nn.Conv1d(3, 16, kernel_size=5, stride=2, padding=2),
            nn.GroupNorm(4, 16),
            nn.SiLU(),
            nn.Conv1d(16, 32, kernel_size=5, stride=2, padding=2),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            nn.Conv1d(32, 32, kernel_size=5, stride=2, padding=2),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
        )
        self.proj_in = nn.Sequential(
            nn.Linear(32 * 33, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.SiLU(),
        )

        self.gru = nn.GRU(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_gru_layers,
            batch_first=True,
        )

        self.df_head = nn.Linear(hidden_size, self.n_freqs * df_taps * 2)
        nn.init.zeros_(self.df_head.weight)
        nn.init.zeros_(self.df_head.bias)

    def _extract_features(self, Y_ri: torch.Tensor) -> torch.Tensor:
        re = Y_ri[..., 0]
        im = Y_ri[..., 1]
        mag = torch.sqrt(re * re + im * im + 1e-8)

        lps = (torch.log(mag + 1e-6) + 5.0) * 0.2
        comp_scale = (mag + 1e-6).pow(-0.7)
        re_c = re * comp_scale
        im_c = im * comp_scale

        feat = torch.stack([lps, re_c, im_c], dim=2)
        B, T, C, F_dim = feat.shape
        return feat.reshape(B * T, C, F_dim)

    def _predict_filters(
        self, Y_ri: torch.Tensor, h: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, _, _ = Y_ri.shape
        x = self._extract_features(Y_ri)
        x = self.freq_enc(x).reshape(B, T, -1)
        x = self.proj_in(x)
        out, h_new = self.gru(x, h)

        w = 1.5 * torch.tanh(self.df_head(out))
        w = w.reshape(B, T, self.n_freqs, self.df_taps, 2)
        w_res = w.clone()
        w_res[..., 0, 0] = w_res[..., 0, 0] + 1.0
        return w_res, h_new

    def forward_spec(self, Y_ri: torch.Tensor) -> torch.Tensor:
        w, _ = self._predict_filters(Y_ri)
        K = self.df_taps
        T = Y_ri.shape[1]

        Y_pad = F.pad(Y_ri, (0, 0, 0, 0, K - 1, 0))
        out_re = torch.zeros_like(Y_ri[..., 0])
        out_im = torch.zeros_like(Y_ri[..., 1])

        for k in range(K):
            yk = Y_pad[:, K - 1 - k : K - 1 - k + T]
            wk = w[..., k, :]
            out_re = out_re + (wk[..., 0] * yk[..., 0] - wk[..., 1] * yk[..., 1])
            out_im = out_im + (wk[..., 0] * yk[..., 1] + wk[..., 1] * yk[..., 0])

        return torch.stack([out_re, out_im], dim=-1)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        orig_len = wav.shape[-1]
        Y = torch.stft(
            wav,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.n_fft,
            window=self.window,
            center=True,
            pad_mode="constant",
            return_complex=True,
        )
        Y_ri = torch.view_as_real(Y).permute(0, 2, 1, 3).contiguous()

        S_hat_ri = self.forward_spec(Y_ri)
        S_hat = torch.view_as_complex(S_hat_ri.permute(0, 2, 1, 3).contiguous())

        est_wav = torch.istft(
            S_hat,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.n_fft,
            window=self.window,
            center=True,
            length=orig_len,
        )
        return est_wav

    @torch.no_grad()
    def forward_step(
        self,
        Y_t_ri: torch.Tensor,
        spec_hist: torch.Tensor,
        h: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        w, h_new = self._predict_filters(Y_t_ri, h)
        frames = torch.cat([spec_hist, Y_t_ri], dim=1)

        out_re = torch.zeros_like(Y_t_ri[:, 0, :, 0])
        out_im = torch.zeros_like(Y_t_ri[:, 0, :, 1])
        K = self.df_taps
        for k in range(K):
            yk = frames[:, K - 1 - k]
            wk = w[:, 0, :, k, :]
            out_re = out_re + (wk[..., 0] * yk[..., 0] - wk[..., 1] * yk[..., 1])
            out_im = out_im + (wk[..., 0] * yk[..., 1] + wk[..., 1] * yk[..., 0])

        S_t_ri = torch.stack([out_re, out_im], dim=-1)
        new_hist = frames[:, 1:, :, :]
        return S_t_ri, new_hist, h_new


class StreamingAHSProcessor:
    """
    把 CausalDeepFilterAHS 包装成可直接塞进 simulator.run_closed_loop 的逐块处理器。
    """

    def __init__(self, model: CausalDeepFilterAHS, device: str = "cpu"):
        self.model = model.to(device).eval()
        self.device = torch.device(device)
        self.n_fft = model.n_fft
        self.hop = model.hop_length
        self.win_np = model.window.detach().cpu().numpy().astype(np.float64)
        self.reset()

    def reset(self):
        self.in_buf = np.zeros(self.hop, dtype=np.float64)
        self.ola_buf = np.zeros(self.hop, dtype=np.float64)
        self.spec_hist = torch.zeros(
            1, self.model.df_taps - 1, self.model.n_freqs, 2, device=self.device
        )
        self.h = None

    @torch.no_grad()
    def __call__(self, mic_block: np.ndarray) -> np.ndarray:
        frame = np.concatenate([self.in_buf, mic_block])
        self.in_buf = mic_block.copy()

        spec = np.fft.rfft(frame * self.win_np, n=self.n_fft)
        Y_t_ri = torch.tensor(
            np.stack([spec.real, spec.imag], axis=-1),
            dtype=torch.float32,
            device=self.device,
        )[None, None, :, :]

        S_t_ri, self.spec_hist, self.h = self.model.forward_step(
            Y_t_ri, self.spec_hist, self.h
        )
        s_np = S_t_ri[0].cpu().numpy()
        s_complex = s_np[:, 0] + 1j * s_np[:, 1]
        out_frame = np.fft.irfft(s_complex, n=self.n_fft) * self.win_np

        out_block = self.ola_buf + out_frame[: self.hop]
        self.ola_buf = out_frame[self.hop :].copy()
        return out_block


# ===================== 改进后的防降音量损失函数 =====================

def compute_sdr(est: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """尺度敏感的标准 SDR (dB)：任何无差别压低音量都会直接导致得分暴跌。"""
    tgt_energy = (target ** 2).sum(dim=-1) + eps
    err_energy = ((est - target) ** 2).sum(dim=-1) + eps
    return 10.0 * torch.log10(tgt_energy / err_energy)


def compute_si_sdr(est: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """尺度不变的 SI-SDR (dB)，仅用于辅助监控与论文对齐。"""
    est_zm = est - est.mean(dim=-1, keepdim=True)
    tgt_zm = target - target.mean(dim=-1, keepdim=True)
    dot = (est_zm * tgt_zm).sum(dim=-1, keepdim=True)
    tgt_energy = (tgt_zm ** 2).sum(dim=-1, keepdim=True) + eps
    proj = (dot / tgt_energy) * tgt_zm
    noise = est_zm - proj
    ratio = ((proj ** 2).sum(dim=-1) + eps) / ((noise ** 2).sum(dim=-1) + eps)
    return 10.0 * torch.log10(ratio)


def pearson_corr(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    a_zm = a - a.mean(dim=-1, keepdim=True)
    b_zm = b - b.mean(dim=-1, keepdim=True)
    num = (a_zm * b_zm).sum(dim=-1)
    den = torch.sqrt((a_zm ** 2).sum(dim=-1) * (b_zm ** 2).sum(dim=-1) + eps)
    return num / (den + eps)


class PaperAHSLoss(nn.Module):
    """
    面向真闭环部署改进的论文损失函数（防止模型靠降音量作弊）：
      1. 阈值化尺度敏感 SDR 损失（上限 30 dB，既防纯干净样本梯度爆炸，又严格惩罚音量衰减）
      2. 相对频谱幅度 L1 损失（按目标能量归一化，约束每个频点 1:1 还原幅度）
      3. 论文相关性损失（Loss2 模式开启，温和抑制残余反馈泄漏，不压垮幅度约束）
    """

    def __init__(
        self,
        use_corr_loss: bool = True,
        lambda_mag: float = 10.0,
        beta_corr: float = 2.0,
        n_fft: int = 512,
        hop_length: int = 256,
    ):
        super().__init__()
        self.use_corr_loss = use_corr_loss
        self.lambda_mag = lambda_mag
        self.beta_corr = beta_corr
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.register_buffer("window", torch.sqrt(torch.hann_window(n_fft, periodic=True)))

    def forward(
        self,
        est: torch.Tensor,
        target: torch.Tensor,
        feedback: torch.Tensor,
        has_fb: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        # 1. 尺度敏感 SDR 损失（软上限 30 dB，避免无噪声干净样本主导梯度）
        tgt_energy = (target ** 2).sum(dim=-1)
        err_energy = ((est - target) ** 2).sum(dim=-1)
        sdr_soft = 10.0 * torch.log10(
            (tgt_energy + 1e-8) / (err_energy + 1e-3 * tgt_energy + 1e-8)
        )
        sdr_loss = -sdr_soft.mean()

        # 2. 相对频谱幅度 L1 损失
        est_mag = torch.stft(
            est, self.n_fft, self.hop_length, self.n_fft,
            window=self.window, center=True, return_complex=True
        ).abs()
        tgt_mag = torch.stft(
            target, self.n_fft, self.hop_length, self.n_fft,
            window=self.window, center=True, return_complex=True
        ).abs()
        rel_mag_l1 = (est_mag - tgt_mag).abs().mean(dim=(1, 2)) / (
            tgt_mag.mean(dim=(1, 2)) + 1e-6
        )
        mag_loss = rel_mag_l1.mean()

        loss = sdr_loss + self.lambda_mag * mag_loss

        # 3. 论文 Section 3.4 相关性损失（仅对有反馈样本惩罚残余反馈相关）
        corr_loss = torch.tensor(0.0, device=est.device)
        if self.use_corr_loss:
            term1 = (1.0 - pearson_corr(est, target)).mean()
            fb_mask = (has_fb > 0.5).float()
            denom = fb_mask.sum().clamp(min=1.0)
            term2 = (torch.abs(pearson_corr(est - target, feedback)) * fb_mask).sum() / denom
            corr_loss = term1 + term2
            loss = loss + self.beta_corr * corr_loss

        return {
            "loss": loss,
            "sdr": sdr_soft.mean().detach(),
            "mag_loss": mag_loss.detach(),
            "corr_loss": corr_loss.detach(),
        }


if __name__ == "__main__":
    torch.manual_seed(0)
    net = CausalDeepFilterAHS().eval()
    n_params = sum(p.numel() for p in net.parameters())
    print(f"模型参数量: {n_params / 1e6:.2f} M")

    x = torch.randn(1, 256 * 20)
    with torch.no_grad():
        y_offline = net(x)[0].numpy()

    proc = StreamingAHSProcessor(net, device="cpu")
    blocks = []
    x_np = x[0].numpy()
    for i in range(0, len(x_np), 256):
        blocks.append(proc(x_np[i : i + 256]))
    y_stream = np.concatenate(blocks)

    max_diff = np.max(np.abs(y_offline[:-256] - y_stream[256:]))
    print(f"流式逐块 vs 离线整段最大数值误差: {max_diff:.2e} (应 < 1e-5)")