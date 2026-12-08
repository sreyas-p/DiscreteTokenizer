"""Compare codebook collapse during training: usage and perplexity per variant, images vs audio.

    python plot.py                                 # reads runs/<modality>_<variant>/log.jsonl
    python plot.py --runs /path/to/runs --out results/collapse.png
"""
import argparse
from pathlib import Path

from tok.viz import plot_collapse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results/collapse.png")
    args = ap.parse_args()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    plot_collapse(args.runs).savefig(args.out, dpi=130)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
