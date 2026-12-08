"""Evaluate a checkpoint on held-out data and write its row to results/results.csv.

    python evaluate.py --ckpt runs/image_B/last.pt     # first 10,000 CelebA test faces
    python evaluate.py --ckpt runs/audio_B/last.pt     # first 4 s of the first 200 test-clean utterances

Images: PSNR, SSIM, LPIPS + results/recon_image_<variant>.png (top: originals, bottom: reconstructions).
Audio:  SI-SDR, multi-resolution STFT distance, STOI + 3 original/reconstructed clips as .wav.
Both:   codebook usage and perplexity on the eval set. A row with the same modality and variant is replaced.
"""
import argparse
import csv
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from tok.metrics import CodeStats
from tok.modalities import MODALITIES, bits_per_item, load_tokenizer

COLUMNS = ["modality", "variant", "steps", "bits_per_item", "usage", "perplexity",
           "psnr", "ssim", "lpips", "si_sdr", "stft_dist", "stoi"]


def write_row(path, row):
    rows = []
    if path.exists():
        with open(path, newline="") as f:
            rows = [r for r in csv.DictReader(f) if (r["modality"], r["variant"]) != (row["modality"], row["variant"])]
    rows = sorted(rows + [row], key=lambda r: (r["modality"], r["variant"]))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, restval="")
        w.writeheader()
        w.writerows(rows)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--test-split", default="test-clean", help="audio only: folder name of the test split")
    ap.add_argument("--eval-size", type=int, default=None, help="default: 10,000 images or 200 audio clips")
    ap.add_argument("--batch-size", type=int, default=100)
    ap.add_argument("--results", default="results")
    ap.add_argument("--no-lpips", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ck = load_tokenizer(args.ckpt, device)
    spec = MODALITIES[ck["modality"]]
    args.eval_size = args.eval_size or (10000 if ck["modality"] == "image" else 200)
    data = spec.test_set(args, ck["smoke"])
    batch = args.batch_size if ck["modality"] == "image" else 1  # audio clips have different lengths

    evaluator = spec.evaluator(device, use_lpips=not args.no_lpips)
    stats = CodeStats(model.quantizer.num_codes, spec.stages)
    xs, x_hats = [], []
    for x in DataLoader(data, batch_size=batch):
        x = x.to(device)
        x_hat, _, idx, _ = model(x)
        stats.update(idx)
        evaluator.update(x_hat, x)
        if len(xs) < 3:
            xs.append(x.cpu())
            x_hats.append(x_hat.cpu())

    out = Path(args.results)
    out.mkdir(parents=True, exist_ok=True)
    name = f"{ck['modality']}_{ck['variant']}"
    evaluator.save_examples(xs, x_hats, out, name)
    row = {"modality": ck["modality"], "variant": ck["variant"], "steps": ck["step"],
           "bits_per_item": f"{bits_per_item(ck['modality'], model):.0f}",
           "usage": f"{stats.usage():.4f}", "perplexity": f"{stats.perplexity():.1f}",
           **{k: f"{v:.4f}" for k, v in evaluator.result().items()}}
    write_row(out / "results.csv", row)
    print(row)


if __name__ == "__main__":
    main()
