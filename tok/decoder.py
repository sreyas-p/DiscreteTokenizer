"""Frozen, pretrained decoders we borrow instead of training our own.

Image: the VQ-regularized autoencoder (VQ-f4, 8192 codes) trained on CelebA-HQ, released with Latent Diffusion
    CompVis/ldm-celebahq-256, subfolder "vqvae"   https://huggingface.co/CompVis/ldm-celebahq-256
    Rombach et al. "High-Resolution Image Synthesis with Latent Diffusion Models." CVPR 2022. arXiv:2112.10752
    (autoencoder design from Esser et al. "Taming Transformers for High-Resolution Image Synthesis." CVPR 2021)
    A (3, h, w) latent decodes to a (3, 4h, 4w) image: a 64x64 face is a 16x16x3 latent.

Audio: the Descript Audio Codec for 16 kHz audio
    descript/dac_16khz   https://huggingface.co/descript/dac_16khz
    Kumar et al. "High-Fidelity Audio Compression with Improved RVQGAN." NeurIPS 2023. arXiv:2306.06546
    A (1024, T) latent decodes to (1, 320 T) samples: 50 latent frames per second of 16 kHz audio.

None of their weights are trained here. We feed them our own quantized latents and skip their codebooks.
Their encoders are used only as teachers: the pre-quantization latent gives a regression target for our
encoder (see train.py), which makes training much faster.
"""
import torch
from torch import nn

IMAGE_MODEL_ID = "CompVis/ldm-celebahq-256"
AUDIO_MODEL_ID = "descript/dac_16khz"


class FrozenDecoder(nn.Module):
    """Shared freezing logic. Subclasses set latent_channels, downsample and implement decode/teacher."""

    def __init__(self, net):
        super().__init__()
        self.net = net.eval().requires_grad_(False)

    def train(self, mode=True):  # always stays in eval mode
        return super().train(False)


class ImageDecoder(FrozenDecoder):
    downsample = 4

    def __init__(self, vqvae=None, model_id=IMAGE_MODEL_ID):
        if vqvae is None:
            from diffusers import VQModel
            vqvae = VQModel.from_pretrained(model_id, subfolder="vqvae")
        super().__init__(vqvae)
        self.latent_channels = vqvae.config.latent_channels  # 3

    def decode(self, latent):
        """latent: (B, 3, h, w) -> images in [-1, 1]. force_not_quantize skips the pretrained codebook."""
        return self.net.decode(latent, force_not_quantize=True).sample.clamp(-1, 1)

    @torch.no_grad()
    def teacher_latents(self, x):
        """Pre-quantization latent of the pretrained encoder: the target our encoder learns to imitate."""
        return self.net.encode(x).latents


class AudioDecoder(FrozenDecoder):
    downsample = 320  # 2 * 4 * 5 * 8 -> 50 frames per second at 16 kHz
    sample_rate = 16000

    def __init__(self, dac=None, model_id=AUDIO_MODEL_ID):
        if dac is None:
            from transformers import DacModel
            dac = DacModel.from_pretrained(model_id)
        super().__init__(dac)
        self.latent_channels = dac.config.hidden_size  # 1024

    def decode(self, latent):
        """latent: (B, 1024, T) -> waveform (B, 1, ~320 T) in [-1, 1], skipping DAC's residual codebooks."""
        return self.net.decoder(latent).clamp(-1, 1)

    @torch.no_grad()
    def teacher_latents(self, x):
        """DAC's continuous encoder output, before its quantizer: (B, 1024, T)."""
        return self.net.encoder(x)


def random_vqvae():
    """Same architecture as the ldm-celebahq-256 VQ-f4 autoencoder, random weights. For tests and --smoke only."""
    from diffusers import VQModel

    with torch.random.fork_rng():
        torch.manual_seed(0)
        return VQModel(block_out_channels=[128, 256, 512], down_block_types=["DownEncoderBlock2D"] * 3,
                       up_block_types=["UpDecoderBlock2D"] * 3, layers_per_block=2, latent_channels=3,
                       num_vq_embeddings=8192, norm_num_groups=32, sample_size=256)


def random_dac():
    """A small DAC with the same strides (and so the same 50 Hz latent rate), random weights. Tests and --smoke."""
    from transformers import DacConfig, DacModel

    with torch.random.fork_rng():
        torch.manual_seed(0)
        return DacModel(DacConfig(sampling_rate=16000, encoder_hidden_size=8, downsampling_ratios=[2, 4, 5, 8],
                                  decoder_hidden_size=32, hidden_size=64, n_codebooks=4, codebook_size=1024))
