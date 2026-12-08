"""Pictures: token maps, spectrograms and codebook-collapse curves. Shared by demo.py, plot.py and app.py."""
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from .quantizers import VARIANTS

COLORS = {"A": "#C44E52", "B": "#4C72B0", "C": "#55A868", "D": "#8172B2"}


def token_colors(num_codes):
    """One fixed random color per code id."""
    return torch.rand(num_codes, 3, generator=torch.Generator().manual_seed(0))


def image_token_map(ids, num_codes, size=64):
    """(B, 256, 1) image token ids -> (B, 3, size, size): the 16x16 token grid, one color per code."""
    img = token_colors(num_codes)[ids[..., 0].view(-1, 16, 16)].permute(0, 3, 1, 2)
    return F.interpolate(img, size=size, mode="nearest")


def audio_token_map(ids, num_codes):
    """(N, S) audio token ids for one clip -> (S, N, 3) image: one row per residual stage, one column per frame."""
    return token_colors(num_codes)[ids.T.cpu()].numpy()


def spectrogram(x, n_fft=512):
    """Log-magnitude spectrogram (freq, time) of a waveform, for plotting."""
    mag = torch.stft(x.flatten().cpu(), n_fft, n_fft // 4, window=torch.hann_window(n_fft), return_complex=True).abs()
    return torch.log10(mag.clamp(min=1e-5)).numpy()


def read_log(run_dir):
    path = Path(run_dir) / "log.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def plot_collapse(runs="runs", modalities=("image", "audio")):
    """Codebook usage and perplexity over training: one column per modality, one line per variant."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, len(modalities), figsize=(6 * len(modalities), 7), squeeze=False)
    for col, m in enumerate(modalities):
        for v in VARIANTS:
            rows = read_log(Path(runs) / f"{m}_{v}")
            if not rows:
                continue
            steps = [r["step"] for r in rows]
            kw = dict(color=COLORS[v], label=f"{v}: {VARIANTS[v]}", lw=2)
            axes[0, col].plot(steps, [100 * r["usage"] for r in rows], **kw)
            axes[1, col].plot(steps, [r["perplexity"] for r in rows], **kw)
        stage_note = " (mean over 4 residual stages)" if m == "audio" else ""
        axes[0, col].set_title(f"{m}: codebook usage{stage_note}")
        axes[1, col].set_title(f"{m}: perplexity (effective number of codes)")
        axes[0, col].set_ylabel("% of codes used (last 200 steps)")
        axes[0, col].set_ylim(0, 105)
        axes[1, col].set_ylabel("perplexity")
        axes[1, col].set_yscale("log")
        for ax in axes[:, col]:
            ax.set_xlabel("training step")
            ax.grid(alpha=0.3)
            if ax.has_data():
                ax.legend(fontsize=8)
    fig.tight_layout()
    return fig
