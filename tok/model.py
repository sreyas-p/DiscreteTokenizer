"""The tokenizer: our trainable encoder + quantizer, then a frozen pretrained decoder.

Image: x (B,3,64,64)  -> ImageEncoder -> (B,64,16,16)  -> 256 positions x 1 stage  -> (B,256,1) tokens
       -> bridge to 3 channels    -> frozen VQ-f4 decoder -> x_hat (B,3,64,64)
Audio: x (B,1,16000)  -> AudioEncoder -> (B,128,50)    -> 50 frames x 4 stages     -> (B,50,4) tokens
       -> bridge to 1024 channels -> frozen DAC decoder   -> x_hat (B,1,16000)
"""
import torch.nn.functional as F
from torch import nn

from .quantizers import Quantizer


class ResBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.net = nn.Sequential(nn.ReLU(), nn.Conv2d(ch, ch, 3, padding=1), nn.ReLU(), nn.Conv2d(ch, ch, 1))

    def forward(self, x):
        return x + self.net(x)


class ImageEncoder(nn.Module):
    """Downsample by 4 (two stride-2 convs) to match the VQ-f4 decoder: 64x64 -> 16x16."""

    def __init__(self, latent_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 64, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(64, 256, 4, 2, 1),
            ResBlock(256), ResBlock(256), nn.ReLU(),
            nn.Conv2d(256, latent_dim, 1),
        )

    def forward(self, x):
        return self.net(x)


class ResUnit1d(nn.Module):
    """Dilated residual unit with ELU, as in SoundStream / EnCodec."""

    def __init__(self, ch, dilation):
        super().__init__()
        self.net = nn.Sequential(nn.ELU(), nn.Conv1d(ch, ch, 7, dilation=dilation, padding=3 * dilation),
                                 nn.ELU(), nn.Conv1d(ch, ch, 1))

    def forward(self, x):
        return x + self.net(x)


class AudioEncoder(nn.Module):
    """Small SEANet-style encoder: strides 2, 4, 5, 8 -> 320x downsampling, matching DAC's 50 Hz latent."""

    def __init__(self, latent_dim=128, strides=(2, 4, 5, 8), channels=(32, 64, 128, 256, 512)):
        super().__init__()
        layers = [nn.Conv1d(1, channels[0], 7, padding=3)]
        for s, cin, cout in zip(strides, channels[:-1], channels[1:]):
            layers += [ResUnit1d(cin, 1), ResUnit1d(cin, 3), ResUnit1d(cin, 9), nn.ELU(),
                       nn.Conv1d(cin, cout, 2 * s, stride=s, padding=(s + 1) // 2)]
        layers += [nn.ELU(), nn.Conv1d(channels[-1], latent_dim, 3, padding=1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def match_length(x, length):
    """Crop or zero-pad the last dim to `length` (the audio decoder can be off by a few samples)."""
    if x.shape[-1] > length:
        return x[..., :length]
    return F.pad(x, (0, length - x.shape[-1]))


class Tokenizer(nn.Module):
    """Encoder + quantizer + bridge in front of a frozen decoder. Works for any grid of latent positions."""

    def __init__(self, encoder, decoder, variant="B", latent_dim=64, stages=1, codebook_size=1024):
        super().__init__()
        self.encoder = encoder                                               # trained
        self.quantizer = Quantizer(variant, latent_dim, codebook_size, stages)
        self.to_decoder = nn.Linear(latent_dim, decoder.latent_channels)    # trained (a 1x1 conv)
        self.decoder = decoder                                               # frozen

    def tokenize(self, x):
        """x -> (z_q (B, N, D), token ids (B, N, S), quantizer loss, latent grid shape)."""
        x = F.pad(x, (0, -x.shape[-1] % self.decoder.downsample))
        z = self.encoder(x)
        # Parameter-free LayerNorm, identical for every variant: fixes the latent scale so no quantizer gains or
        # loses from it, and stops a collapsed codebook (variant A) from chasing an ever-growing latent.
        z_n = F.layer_norm(z.flatten(2).transpose(1, 2), (z.shape[1],))
        z_q, idx, aux = self.quantizer(z_n)
        return z_q, idx, aux, z.shape[2:]

    def forward(self, x):
        """Returns x_hat, the decoder-input latent, token ids (B, N, S), quantizer loss."""
        z_q, idx, aux, grid = self.tokenize(x)
        latent = self.to_decoder(z_q).transpose(1, 2).reshape(x.shape[0], -1, *grid)
        x_hat = match_length(self.decoder.decode(latent), x.shape[-1])
        return x_hat, latent, idx, aux

    def trainable_parameters(self):
        return [p for n, p in self.named_parameters() if not n.startswith("decoder.")]
