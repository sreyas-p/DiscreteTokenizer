"""Interactive tokenizer: upload an image or an audio clip, see its tokens and what every variant decodes.

    python app.py                       # http://127.0.0.1:7860, checkpoints from runs/<modality>_<variant>/last.pt
    python app.py --share               # public link (use this in Colab)
    python app.py --runs /content/drive/MyDrive/DiscreteTokenizer/runs

Tabs: Image (upload a face), Audio (upload or record speech), Codebook collapse (training curves + results).
"""
import argparse
import csv
from pathlib import Path

import gradio as gr
import matplotlib
import numpy as np
import torch
from PIL import Image

from tok.data import SAMPLE_RATE, load_audio
from tok.metrics import psnr, si_sdr
from tok.modalities import bits_per_item, load_tokenizer
from tok.quantizers import VARIANTS
from tok.viz import audio_token_map, image_token_map, plot_collapse, spectrogram

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MAX_AUDIO_SECONDS = 10


def load_models(runs, device):
    """{modality: {variant: model}} for every runs/<modality>_<variant>/last.pt that exists."""
    models = {"image": {}, "audio": {}}
    for modality in models:
        for v in VARIANTS:
            path = Path(runs) / f"{modality}_{v}" / "last.pt"
            if path.exists():
                models[modality][v] = load_tokenizer(path, device)[0]
    return models


def image_to_tensor(img):
    """Any PIL image -> (1, 3, 64, 64) in [-1, 1]: center square crop, then resize (like CelebA training)."""
    img = img.convert("RGB")
    side = min(img.size)
    left, top = (img.width - side) // 2, (img.height - side) // 2
    img = img.crop((left, top, left + side, top + side)).resize((64, 64), Image.BICUBIC)
    return torch.from_numpy(np.array(img)).permute(2, 0, 1).float().div(127.5).sub(1)[None]


def show(t):
    """(3, H, W) in [0, 1] -> (H, W, 3) numpy image for matplotlib."""
    return t.clamp(0, 1).permute(1, 2, 0).cpu().numpy()


def no_models(modality):
    raise gr.Error(f"No trained {modality} checkpoints found. Train with: python train.py --modality {modality}")


@torch.no_grad()
def tokenize_image(img, models, device):
    if img is None:
        raise gr.Error("Upload an image first.")
    if not models:
        no_models("image")
    x = image_to_tensor(img).to(device)
    fig, axes = plt.subplots(len(models), 3, figsize=(7.5, 2.6 * len(models)), squeeze=False)
    rows, token_text = [], ""
    for r, (v, model) in enumerate(models.items()):
        x_hat, _, ids, _ = model(x)
        used = ids.unique().numel()
        rows.append([v, VARIANTS[v], used, f"{bits_per_item('image', model):.0f}", f"{psnr(x_hat, x):.2f}"])
        pictures = [(x[0] + 1) / 2, image_token_map(ids.cpu(), model.quantizer.num_codes)[0], (x_hat[0] + 1) / 2]
        titles = ["input (64x64)", f"tokens: {used} distinct code{'' if used == 1 else 's'}", "decoded"]
        for ax, pic, title in zip(axes[r], pictures, titles):
            ax.imshow(show(pic), interpolation="nearest")
            ax.set_title(title, fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
        axes[r, 0].set_ylabel(f"{v}: {VARIANTS[v]}", fontsize=9)
        grid = ids[0, :, 0].view(16, 16).tolist()
        token_text += f"{v} ({VARIANTS[v]}), 16x16 token ids:\n" + "\n".join(" ".join(f"{t:4d}" for t in row)
                                                                          for row in grid) + "\n\n"
    fig.tight_layout()
    return fig, rows, token_text


@torch.no_grad()
def tokenize_audio(path, models, device):
    if path is None:
        raise gr.Error("Upload or record an audio clip first.")
    if not models:
        no_models("audio")
    x = load_audio(path, MAX_AUDIO_SECONDS)[None].to(device)  # (1, 1, T) at 16 kHz
    fig, axes = plt.subplots(len(models) + 1, 2, figsize=(11, 2.4 * (len(models) + 1)), squeeze=False,
                             gridspec_kw={"width_ratios": [1, 1.4]})
    axes[0, 0].axis("off")
    axes[0, 0].text(0.5, 0.5, f"input: {x.shape[-1] / SAMPLE_RATE:.1f} s at 16 kHz", ha="center", va="center")
    axes[0, 1].imshow(spectrogram(x), origin="lower", aspect="auto", cmap="magma")
    axes[0, 1].set_title("input spectrogram", fontsize=9)
    rows, audio_out = [], {v: None for v in VARIANTS}
    for r, (v, model) in enumerate(models.items(), start=1):
        x_hat, _, ids, _ = model(x)
        per_stage = [ids[0, :, s].unique().numel() for s in range(ids.shape[-1])]
        rows.append([v, VARIANTS[v], " / ".join(map(str, per_stage)), f"{bits_per_item('audio', model):.0f}",
                     f"{si_sdr(x_hat, x):.2f}"])
        axes[r, 0].imshow(audio_token_map(ids[0], model.quantizer.num_codes), aspect="auto", interpolation="nearest")
        axes[r, 0].set_title(f"{v}: tokens, {ids.shape[1]} frames x {ids.shape[2]} stages", fontsize=9)
        axes[r, 0].set_ylabel("stage")
        axes[r, 1].imshow(spectrogram(x_hat), origin="lower", aspect="auto", cmap="magma")
        axes[r, 1].set_title(f"{v} ({VARIANTS[v]}): decoded spectrogram", fontsize=9)
        audio_out[v] = (SAMPLE_RATE, x_hat.flatten().cpu().numpy())
    for ax in axes.flat:
        ax.set_xticks([])
    fig.tight_layout()
    return [fig, rows, (SAMPLE_RATE, x.flatten().cpu().numpy())] + [audio_out[v] for v in VARIANTS]


def collapse(runs, results):
    table = []
    if Path(results).exists():
        with open(results, newline="") as f:
            table = [list(r.values()) for r in csv.DictReader(f)]
    return plot_collapse(runs), table


def build(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = load_models(args.runs, device)
    found = ", ".join(f"{m} {''.join(vs)}" for m, vs in models.items() if vs) or "none"
    with gr.Blocks(title="DiscreteTokenizer") as app:
        gr.Markdown("# DiscreteTokenizer\nUpload a face or a speech clip: it is turned into discrete tokens by each "
                    "quantizer variant and decoded back by a frozen pretrained decoder. "
                    f"Checkpoints loaded: **{found}**.")
        with gr.Tab("Image"):
            with gr.Row():
                img_in = gr.Image(type="pil", label="Upload a face (center-cropped to a square, resized to 64x64)")
                img_btn = gr.Button("Tokenize and decode", variant="primary")
            img_plot = gr.Plot(label="input | token map (one color per code) | decoded")
            img_table = gr.Dataframe(headers=["variant", "quantizer", "distinct codes (of 256)", "bits/image",
                                              "PSNR (dB)"], label="per-variant stats")
            img_ids = gr.Textbox(label="token ids", lines=8)
            img_btn.click(lambda im: tokenize_image(im, models["image"], device), img_in,
                          [img_plot, img_table, img_ids])
        with gr.Tab("Audio"):
            with gr.Row():
                aud_in = gr.Audio(sources=["upload", "microphone"], type="filepath",
                                  label=f"Upload or record speech (first {MAX_AUDIO_SECONDS} s are used)")
                aud_btn = gr.Button("Tokenize and decode", variant="primary")
            aud_plot = gr.Plot(label="tokens (rows = residual stages) and decoded spectrograms")
            aud_table = gr.Dataframe(headers=["variant", "quantizer", "distinct codes per stage", "bits/second",
                                              "SI-SDR (dB)"], label="per-variant stats")
            with gr.Row():
                aud_orig = gr.Audio(label="input (16 kHz)")
                aud_outs = [gr.Audio(label=f"{v}: {VARIANTS[v]}") for v in VARIANTS]
            aud_btn.click(lambda p: tokenize_audio(p, models["audio"], device), aud_in,
                          [aud_plot, aud_table, aud_orig] + aud_outs)
        with gr.Tab("Codebook collapse"):
            gr.Markdown("Usage = share of the codebook used in the last 200 training steps; perplexity = effective "
                        "number of codes in use. A collapsed codebook has low usage and low perplexity.")
            col_btn = gr.Button("Refresh")
            col_plot = gr.Plot()
            col_table = gr.Dataframe(label="results/results.csv (held-out evaluation)")
            col_btn.click(lambda: collapse(args.runs, args.results), None, [col_plot, col_table])
            app.load(lambda: collapse(args.runs, args.results), None, [col_plot, col_table])
    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--results", default="results/results.csv")
    ap.add_argument("--share", action="store_true", help="create a public link (needed in Colab)")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    build(args).launch(share=args.share, server_port=args.port)


if __name__ == "__main__":
    main()
