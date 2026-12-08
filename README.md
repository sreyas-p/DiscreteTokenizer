# DiscreteTokenizer

[![CI](https://github.com/sreyas-p/DiscreteTokenizer/actions/workflows/ci.yml/badge.svg)](https://github.com/sreyas-p/DiscreteTokenizer/actions/workflows/ci.yml)

**Software product:** a research toolkit and interactive app that trains, evaluates and demos discrete image and audio
tokenizers.
**Tech stack:** Python 3.10+, PyTorch (+ torchvision, torchaudio), 🤗 Diffusers and Transformers (pretrained decoders),
vector-quantize-pytorch, Gradio (app), LPIPS, TorchMetrics, pystoi, matplotlib and pytest. Training runs on a CUDA GPU
(see the [Colab notebook](notebooks/DiscreteTokenizer.ipynb)); CPU works for tests and smoke runs.

Discrete tokenizers for CelebA faces (64×64) and LibriSpeech speech (16 kHz). **Only the encoder is trained.** Each
decoder is frozen and pretrained: the VQ-f4 VQ-VAE released with Latent Diffusion (trained on CelebA-HQ faces) for
images, and the Descript Audio Codec for speech (see [Citations](#citations)).

```
image  64×64×3   ─► Encoder ─► 16×16×64 ─► Quantizer (1 stage)  ─► 256 tokens/image  ─► bridge ─► 16×16×3  ─► frozen VQ-VAE ─► x̂
audio  1 s, 16 kHz ─► Encoder ─► 50×128  ─► Quantizer (4 stages) ─► 50×4 tokens/second ─► bridge ─► 50×1024 ─► frozen DAC    ─► x̂
                     [trained]              [trained]                                     [trained]             [not trained]
```

Our own quantizer produces the tokens; the decoders' own codebooks are skipped and only their decoders are used.

## Project plan

Models ‌like ‌VQGAN-Transformers, ‌MaskGIT, Parti don't take in pixels. They first tokenize each image into a short grid of discrete codes (like how words are tokens to an NLP language model). Tokenizers are hard to train. They often get ``codebook collapse'', where only a few codes are used and the rest are dead, wasting bits, and the reconstructions are blurry. Several attempts have been made to fix this issue. They are rarely compared fairly. This project compares them all head-to-head on Celebrity images. Baseline VQ model (no fix), EMA with k-means init and dead code restarts, low-dimensional cosine codes, FSQ. All ablations have same image encoder, same frozen pretrained VQ-VAE decoder, same data, same random seed, and same number of bits (around 2560 per image). A frozen pretrained decoder makes this project small and fair. Only ~1.6M encoder needs to be trained. Any difference in results is due to the quantizer. The decoder can be freely changed. For each model you will have a trained checkpoint, a row in results/results.csv (codebook usage, perplexity, number of dead codes, PSNR, SSIM, LPIPS), a grid of reconstructions, and an answer to the question of which fix provides the best usage/quality trade-off. Future extensions could include adding more models (LFQ, SimVQ), bigger images, and training a small transformer to generate new faces.

## User roles

DiscreteTokenizer is a command-line toolkit, not a hosted web app. There are no accounts, nobody uploads content, and
nothing is served on the public internet, so moderation and login restrictions (e.g. `@ucsb.edu`) don't apply. It still
has four kinds of users:

| Role | Goal | How the toolkit supports it |
|---|---|---|
| **Researcher / student** (main user) | Find out which collapse fix works best at a fixed bitrate | `train.py --modality {image,audio} --variant {A,B,C,D}` trains one tokenizer, `evaluate.py` adds a comparable row to `results/results.csv`, and `log.jsonl` tracks usage, perplexity and dead codes over training |
| **Generative-model builder** | Get discrete image tokens for a downstream model (e.g. a transformer that generates faces) | `Tokenizer.tokenize(x)` returns a `16×16` grid of token ids per image, and `Tokenizer(...)(x)` decodes back to pixels with the frozen decoder |
| **Reader / reviewer** (instructor, TA, classmate) | Check and reproduce the results | One command per run, seed 0 everywhere, and a fixed eval split (first 10k CelebA test images). `pytest` checks the core math on CPU with no downloads, and `--smoke` checks the full pipeline in about a minute |
| **Contributor** | Add a new quantizer and compare it fairly | Implement the one-method interface in `tok/quantizers.py` (`z → z_q, ids, aux_loss`). The tests check shapes, the bit budget and that the decoder stays frozen |

## Current experience

What the pipeline does:

What a user sees today: this is real output from the built-in smoke test (`--smoke` uses random images and a
random-weight copy of the decoder, so the numbers only show that the pipeline runs and are not results):

```text
$ python train.py --variant B --smoke --steps 20 --log-every 10 --lpips-weight 0 --batch-size 16
variant B: 2560.0 bits/image, 1.59M trainable params, device cpu
step     10 | loss 0.4813 | usage 1.000 | ppl   288.0 | dead    0
step     20 | loss 0.4418 | usage 0.177 | ppl    97.4 | dead    0
saved runs/B/last.pt

$ python evaluate.py --ckpt runs/B/last.pt --eval-size 32 --no-lpips
{'variant': 'B', 'steps': 20, 'bits_per_image': '2560.0', 'usage': '0.0967', 'perplexity': '54.8', 'psnr': '12.188', 'ssim': '0.1770', 'lpips': ''}

$ cat results/results.csv
variant,steps,bits_per_image,usage,perplexity,psnr,ssim,lpips
B,20,2560.0,0.0967,54.8,12.188,0.1770,
```

Each evaluation also saves `results/recon_<variant>.png`, an 8-image grid with the originals on top and the
reconstructions below. Status: the code, tests and smoke runs are complete. The full CelebA runs (30k steps per variant)
need a GPU and haven't been done yet.

## Tech Stack

| Technology | What it's used for | Why this choice |
|---|---|---|
| **Python 3.10+** | Everything | The standard language for ML research. Every library below is Python-first |
| **PyTorch** (+ torchvision) | Encoder, training loop, CelebA loading | Dynamic graphs make straight-through estimators (`z + (z_q - z).detach()`) easy to write and debug. torchvision ships a CelebA loader with the official train/test split |
| **🤗 Diffusers** | Loads the pretrained VQ-VAE (`VQModel`) | One line downloads a published, peer-reviewed decoder, so we don't train (and justify) our own |
| **vector-quantize-pytorch** (pinned 1.31.6) | Quantizer variants B–D | Widely used, well-tested implementations of EMA/k-means VQ, cosine codes and FSQ. Pinned because its API changes often. Variant A is written by hand so the core math is visible |
| **LPIPS** | Perceptual training loss and metric | The standard perceptual metric for tokenizers. It matches human judgement better than pixel error |
| **TorchMetrics** | SSIM | A tested reference implementation, so we avoid metric bugs |
| **pytest** | Unit tests | Fast CPU tests for the math (nearest-code lookup, loss, gradient flow) and the fairness rules |
| **Git + GitHub** | Version control, tagged releases | Reproducibility: each result can be traced to a tagged commit |

We considered and rejected two alternatives. **JAX/Flax** has fewer pretrained tokenizers and VQ libraries. **Training
our own decoder** (the original plan) would have multiplied compute, and decoder quality would have confounded the
quantizer comparison.

## License

Code: MIT, see [LICENSE.md](LICENSE.md). The pretrained decoder weights and the CelebA dataset keep their own licenses
and terms. CelebA is available for non-commercial research purposes only.

## Interactive app

```bash
python app.py            # http://127.0.0.1:7860 ; in Colab: python app.py --share for a public link
```

- **Image tab:** upload any face. For every trained variant: the 16×16 token map (one color per code), the decoded face,
  how many distinct codes the image used, PSNR, and the raw token ids.
- **Audio tab:** upload or record speech. For every variant: the tokens per residual stage, the decoded spectrogram,
  playable decoded audio and SI-SDR.
- **Codebook collapse tab:** usage and perplexity over training for every variant, images next to audio, plus
  `results/results.csv`.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest tests -q          # CPU, no downloads
ruff check .                       # lint (pip install ruff)
```

CelebA goes in `data/celeba/`, or anywhere you point `--data-root`. Either the official download from the
[CelebA page](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) or the
[Kaggle copy](https://www.kaggle.com/datasets/jessicali9530/celeba-dataset), unzipped as is.
Images are center-cropped to 178×178 and resized to 64×64. Evaluation uses the first 10,000 images of the official
test split, which are never trained on.

Speech: any folder of `.flac`/`.wav` files, e.g. [LibriSpeech](https://www.openslr.org/12) extracted under
`data/` (`--train-split train-clean-100` or `dev-clean`, `--test-split test-clean`). Files are resampled to 16 kHz;
training uses random 1 s crops, evaluation the first 4 s of the first 200 test utterances.

The pretrained decoders download from Hugging Face on first use.

## Run

The easiest way to run everything on a free GPU is the [Colab notebook](notebooks/DiscreteTokenizer.ipynb).

```bash
python train.py --modality image --variant B --steps 5000      # batch 64, AdamW lr 2e-4, seed 0 -> runs/image_B/
python train.py --modality audio --variant B --steps 5000      # batch 32 -> runs/audio_B/  (add --resume to continue)
python evaluate.py --ckpt runs/image_B/last.pt                 # adds a row to results/results.csv
python plot.py                                                 # results/collapse.png: collapse over training

for m in image audio; do for v in A B C D; do
  python train.py --modality $m --variant $v --steps 5000 && python evaluate.py --ckpt runs/${m}_$v/last.pt
done; done

python train.py --modality audio --variant A --smoke --steps 20   # pipeline check: random data + random decoder

python demo.py          # live demo (~1 min on CPU): codebook usage of A vs B
python demo.py --show   # same, then opens the reconstruction grid and token maps
```

Every variant uses the same data, steps, seed, encoder, decoder and bit budget. Only the quantizer changes.

## Files

```
tok/modalities.py  ImageSpec and AudioSpec: everything that differs between modalities, behind one interface
tok/model.py       image and audio encoders + the shared Tokenizer (encoder, quantizer, bridge, frozen decoder)
tok/quantizers.py  variants A–D, single-stage or residual
tok/decoder.py     the borrowed pretrained decoders (frozen): VQ-VAE for images, DAC for audio
tok/data.py        CelebA and LibriSpeech loaders
tok/metrics.py     usage, perplexity, dead codes, PSNR, SI-SDR, multi-resolution STFT loss
tok/viz.py         token maps, spectrograms, collapse curves
train.py, evaluate.py, plot.py, app.py, demo.py
notebooks/DiscreteTokenizer.ipynb   Colab: data, training, evaluation, plots and the app
tests/test_core.py                  unit + integration tests (CPU, no downloads)
.github/workflows/ci.yml            CI: lint, tests, smoke train + evaluate + plot for both modalities
```

## Citations

**Decoder (pretrained, used frozen).** The decoder of the VQ-regularized autoencoder (VQ-f4, 8192 codes) from
[`CompVis/ldm-celebahq-256`](https://huggingface.co/CompVis/ldm-celebahq-256) (subfolder `vqvae`), trained on
CelebA-HQ and loaded with [🤗 Diffusers](https://github.com/huggingface/diffusers). Its architecture follows VQGAN
(Esser et al., 2021).

```bibtex
@inproceedings{rombach2022ldm,
  title     = {High-Resolution Image Synthesis with Latent Diffusion Models},
  author    = {Rombach, Robin and Blattmann, Andreas and Lorenz, Dominik and Esser, Patrick and Ommer, Bj{\"o}rn},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages     = {10684--10695},
  year      = {2022}
}

@inproceedings{esser2021taming,
  title     = {Taming Transformers for High-Resolution Image Synthesis},
  author    = {Esser, Patrick and Rombach, Robin and Ommer, Bj{\"o}rn},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages     = {12873--12883},
  year      = {2021}
}
```

**Audio decoder (pretrained, used frozen).** The decoder of the Descript Audio Codec for 16 kHz audio,
[`descript/dac_16khz`](https://huggingface.co/descript/dac_16khz), loaded with
[🤗 Transformers](https://github.com/huggingface/transformers). Kumar et al. *High-Fidelity Audio Compression with
Improved RVQGAN.* NeurIPS 2023, arXiv:2306.06546.

**Speech data.** LibriSpeech: Panayotov, Chen, Povey, Khudanpur. *LibriSpeech: an ASR corpus based on public domain
audio books.* ICASSP 2015.

**Image dataset.** CelebA, with CelebA-HQ (Karras et al., *Progressive Growing of GANs*, ICLR 2018) for the decoder's pretraining.

```bibtex
@inproceedings{liu2015celeba,
  title     = {Deep Learning Face Attributes in the Wild},
  author    = {Liu, Ziwei and Luo, Ping and Wang, Xiaogang and Tang, Xiaoou},
  booktitle = {Proceedings of the International Conference on Computer Vision (ICCV)},
  year      = {2015}
}
```

**Quantizers and metrics.**

- VQ-VAE: van den Oord, Vinyals, Kavukcuoglu. *Neural Discrete Representation Learning.* NeurIPS 2017, arXiv:1711.00937
- Low-dimensional, L2-normalized codes: Yu et al. *Vector-quantized Image Modeling with Improved VQGAN.* ICLR 2022, arXiv:2110.04627
- FSQ: Mentzer, Minnen, Agustsson, Tschannen. *Finite Scalar Quantization: VQ-VAE Made Simple.* ICLR 2024, arXiv:2309.15505
- Variants B–D use [lucidrains/vector-quantize-pytorch](https://github.com/lucidrains/vector-quantize-pytorch) v1.31.6
- LPIPS: Zhang, Isola, Efros, Shechtman, Wang. *The Unreasonable Effectiveness of Deep Features as a Perceptual Metric.* CVPR 2018
- Residual quantization: Zeghidour et al. *SoundStream.* 2021, arXiv:2107.03312. Multi-resolution STFT loss: Yamamoto et al. *Parallel WaveGAN.* ICASSP 2020
- STOI: Taal et al. 2011, via [pystoi](https://github.com/mpariente/pystoi). App built with [Gradio](https://www.gradio.app)
