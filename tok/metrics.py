"""Codebook health, reconstruction losses and quality metrics.

usage      = fraction of codes used at least once (averaged over residual stages)
perplexity = exp(-sum p log p) over code frequencies (= #codes if perfectly even, ~1 if collapsed)
dead codes = codes unused for the last `window` training steps (summed over stages)
"""
import torch


class CodeStats:
    def __init__(self, num_codes, stages=1, window=1000):
        self.num_codes, self.stages, self.window = num_codes, stages, window
        self.counts = torch.zeros(stages, num_codes, dtype=torch.long)
        self.last_used = torch.full((stages, num_codes), -1, dtype=torch.long)

    def update(self, idx, step=None):
        """idx: token ids (B, N, S)."""
        idx = idx.detach().reshape(-1, self.stages).cpu().long()
        for s in range(self.stages):
            self.counts[s] += torch.bincount(idx[:, s], minlength=self.num_codes)
            if step is not None:
                self.last_used[s, idx[:, s].unique()] = step

    def reset_counts(self):
        self.counts.zero_()

    def usage_per_stage(self):
        return (self.counts > 0).float().mean(1).tolist()

    def perplexity_per_stage(self):
        p = self.counts.double() / self.counts.sum(1, keepdim=True).clamp(min=1)
        return torch.exp(-(p * p.clamp(min=1e-12).log()).sum(1)).tolist()

    def usage(self):
        u = self.usage_per_stage()
        return sum(u) / len(u)

    def perplexity(self):
        p = self.perplexity_per_stage()
        return sum(p) / len(p)

    def dead(self, step):
        return int((step - self.last_used >= self.window).sum())


def psnr(x_hat, x):
    """Per-image PSNR on [0, 1], summed over the batch."""
    mse = (((x_hat + 1) / 2 - (x + 1) / 2) ** 2).flatten(1).mean(1)
    return (10 * torch.log10(1 / mse.clamp(min=1e-10))).sum().item()


STFT_SIZES = (512, 1024, 2048)


def _magnitude(x, n_fft):
    window = torch.hann_window(n_fft, device=x.device)
    return torch.stft(x.reshape(-1, x.shape[-1]), n_fft, n_fft // 4, window=window, return_complex=True).abs()


def mrstft_loss(x_hat, x):
    """Multi-resolution STFT loss (spectral convergence + log-magnitude L1), as in Parallel WaveGAN."""
    loss = 0.0
    for n in STFT_SIZES:
        m_hat, m = _magnitude(x_hat.float(), n), _magnitude(x.float(), n)
        sc = torch.linalg.norm(m - m_hat) / torch.linalg.norm(m).clamp(min=1e-7)
        log_mag = (torch.log(m_hat.clamp(min=1e-7)) - torch.log(m.clamp(min=1e-7))).abs().mean()
        loss = loss + sc + log_mag
    return loss / len(STFT_SIZES)


def si_sdr(x_hat, x):
    """Scale-invariant signal-to-distortion ratio in dB for one clip (higher is better)."""
    x_hat, x = x_hat.flatten().double(), x.flatten().double()
    x_hat, x = x_hat - x_hat.mean(), x - x.mean()
    target = (x_hat @ x) / (x @ x).clamp(min=1e-12) * x
    return (10 * torch.log10(target.pow(2).sum() / (x_hat - target).pow(2).sum().clamp(min=1e-12))).item()
