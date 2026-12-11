"""Run: python -m pytest tests -q   (CPU, no downloads: uses random-weight copies of the decoders)"""
import pytest
import torch

from tok.metrics import CodeStats, si_sdr
from tok.modalities import MODALITIES, bits_per_item, build_tokenizer
from tok.quantizers import Quantizer, VectorQuantizer

# (modality, input shape, token id shape, decoder-input latent shape, bits per image / per second)
CASES = {"image": ((2, 3, 64, 64), (2, 256, 1), (2, 3, 16, 16), 2560),
         "audio": ((2, 1, 16000), (2, 50, 4), (2, 64, 50), 2000)}


def test_vq_nearest_code_loss_and_straight_through():
    torch.manual_seed(0)
    vq = VectorQuantizer(32, 8)
    vq.codebook.weight.data.normal_()
    z = torch.randn(2, 5, 8, requires_grad=True)
    z_q, idx, loss = vq(z)
    E = vq.codebook.weight
    assert torch.equal(idx, torch.cdist(z.reshape(-1, 8), E).argmin(-1).view(2, 5))
    assert torch.allclose(loss, (z - E[idx]).pow(2).mean() * 1.25, atol=1e-6)
    g = torch.randn_like(z_q)
    (z_q * g).sum().backward()
    assert torch.allclose(z.grad, g)  # gradient copied straight through to the encoder


def test_residual_vq_reduces_error_and_passes_gradient_once():
    torch.manual_seed(0)
    q = Quantizer("A", dim=8, codebook_size=64, stages=4)
    for layer in q.q.layers:
        layer.codebook.weight.data.normal_(std=0.5)
    z = torch.randn(2, 10, 8, requires_grad=True)
    z_q, idx, _ = q(z)
    assert idx.shape == (2, 10, 4)
    (z_q * 3).sum().backward()
    assert torch.allclose(z.grad, torch.full_like(z, 3.0))
    one = q.q.layers[0](z)[0]
    assert (z_q - z).pow(2).mean() < (one - z).pow(2).mean()


@pytest.mark.parametrize("modality", list(CASES))
@pytest.mark.parametrize("variant", list("ABCD"))
def test_shapes_bits_and_only_encoder_trains(modality, variant):
    x_shape, ids_shape, latent_shape, bits = CASES[modality]
    model = build_tokenizer(modality, variant, smoke=True)
    x = torch.rand(x_shape) * 2 - 1
    x_hat, latent, idx, aux = model(x)
    assert x_hat.shape == x.shape and idx.shape == ids_shape and latent.shape == latent_shape
    assert abs(bits_per_item(modality, model) - bits) / bits < 0.01  # FSQ: 1000 codes = 9.97 bits per stage
    (x_hat.mean() + aux).backward()
    assert all(p.grad is None for p in model.decoder.parameters())          # frozen
    assert model.encoder.net[0].weight.grad.abs().sum() > 0                 # trained through the decoder


@pytest.mark.parametrize("modality", list(CASES))
def test_decoder_stays_in_eval_mode(modality):
    model = build_tokenizer(modality, "D", smoke=True).train()
    assert not model.decoder.net.training and model.encoder.training


def test_audio_any_length_round_trips():
    model = build_tokenizer("audio", "D", smoke=True).eval()
    with torch.no_grad():
        for T in (16000, 16123, 7000):
            x_hat, _, idx, _ = model(torch.randn(1, 1, T) * 0.1)
            assert x_hat.shape[-1] == T and idx.shape[1] == -(-T // 320)


def test_quantizer_runs_fp32_under_autocast():
    q = Quantizer("A", 16, 64)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        z_q, _, loss = q(torch.randn(2, 8, 16).bfloat16())
    assert z_q.dtype == torch.float32 and loss.dtype == torch.float32


def test_code_stats_per_stage():
    s = CodeStats(4, stages=2, window=10)
    s.update(torch.tensor([[[0, 2], [1, 2], [2, 2], [3, 2]]]), step=1)
    assert s.usage_per_stage() == [1.0, 0.25] and s.usage() == 0.625
    assert [round(p, 6) for p in s.perplexity_per_stage()] == [4.0, 1.0]
    assert s.dead(15) == 8  # nothing used since step 1


def test_si_sdr():
    x = torch.randn(16000)
    assert si_sdr(2 * x, x) > 100 and si_sdr(torch.randn(16000), x) < 0


def test_specs_cover_both_modalities():
    assert set(MODALITIES) == {"image", "audio"}


@pytest.mark.parametrize("layout", ["official", "kaggle"])
def test_celeba_loader_reads_both_download_layouts(tmp_path, layout):
    from PIL import Image

    from tok.data import celeba

    names = [f"{i:06d}.jpg" for i in range(1, 7)]
    splits = [0, 0, 0, 1, 2, 2]
    if layout == "official":
        root, img_dir = tmp_path, tmp_path / "celeba" / "img_align_celeba"
        part = tmp_path / "celeba" / "list_eval_partition.txt"
        text = "".join(f"{n} {s}\n" for n, s in zip(names, splits))
    else:  # Kaggle: nested image folder, CSV with a header, no "celeba" folder
        root, img_dir = tmp_path, tmp_path / "img_align_celeba" / "img_align_celeba"
        part = tmp_path / "list_eval_partition.csv"
        text = "image_id,partition\n" + "".join(f"{n},{s}\n" for n, s in zip(names, splits))
    img_dir.mkdir(parents=True)
    part.write_text(text)
    for n in names:
        Image.new("RGB", (178, 218), (200, 100, 50)).save(img_dir / n)

    train, test = celeba(root, "train"), celeba(root, "test", eval_size=1)
    assert len(train) == 3 and len(test) == 1
    x = train[0]
    assert x.shape == (3, 64, 64) and -1 <= x.min() and x.max() <= 1


def test_speech_loader_resamples_crops_and_skips_silence(tmp_path):
    import numpy as np
    import soundfile as sf

    from tok.data import speech

    for split, n in [("train-clean-100", 2), ("test-clean", 3)]:
        d = tmp_path / "LibriSpeech" / split / "19" / "198"
        d.mkdir(parents=True)
        for i in range(n):
            sf.write(d / f"19-198-{i:04d}.flac", 0.1 * np.random.default_rng(i).standard_normal(48000), 24000)
    sf.write(tmp_path / "LibriSpeech" / "train-clean-100" / "19" / "198" / "silent.flac", np.zeros(48000), 24000)

    train = speech(tmp_path, "train-clean-100")
    for i in range(len(train)):
        x = train[i]
        assert x.shape == (1, 16000) and x.abs().max() <= 0.95 + 1e-4  # whole file peak-normalized to 0.95
        assert x.pow(2).mean().sqrt() > 1e-2                                # the silent file is never returned
    test = speech(tmp_path, "test-clean", eval_size=2, train=False)
    assert len(test) == 2 and test[0].shape == (1, 32000)  # 2 s at 24 kHz -> 32,000 samples at 16 kHz


@pytest.mark.skipif(__import__("shutil").which("ffmpeg") is None, reason="needs ffmpeg")
def test_load_audio_reads_m4a_through_ffmpeg(tmp_path):
    import subprocess

    from tok.data import load_audio

    path = tmp_path / "clip.m4a"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=300:duration=1", "-c:a", "aac",
                    str(path)], check=True)
    x = load_audio(path)
    assert x.shape[0] == 1 and 15000 < x.shape[1] < 17000 and abs(x.abs().max().item() - 0.95) < 1e-4
