"""Four quantizers behind one interface: z (B, N, D) -> (z_q, indices (B, N, S), aux_loss).

S is the number of residual stages: 1 for images, 4 for audio (each stage quantizes what the
previous stages missed, as in SoundStream / RQ-VAE).

A  plain VQ, loss-trained codebook (van den Oord et al. 2017, arXiv:1711.00937); written here
B  VQ + EMA + k-means init + dead-code restart     } vector-quantize-pytorch 1.31.6
C  low-dim (8) L2-normalized codes (ViT-VQGAN)     } github.com/lucidrains/vector-quantize-pytorch
D  FSQ, levels [8,5,5,5] (Mentzer et al. 2023)     }

All give about 10 bits per position per stage (1024 codes, or 1000 for FSQ). They always run in fp32.
"""
import math

import torch
import torch.nn.functional as F
from torch import nn

VARIANTS = {
    "A": "plain VQ (no fix)",
    "B": "EMA + k-means + restarts",
    "C": "low-dim cosine codes",
    "D": "FSQ",
}
FSQ_LEVELS = [8, 5, 5, 5]


class VectorQuantizer(nn.Module):
    """Variant A, one stage."""

    def __init__(self, codebook_size=1024, dim=64, beta=0.25):
        super().__init__()
        self.beta = beta
        self.codebook = nn.Embedding(codebook_size, dim)
        self.codebook.weight.data.uniform_(-1 / codebook_size, 1 / codebook_size)

    def forward(self, z):
        E = self.codebook.weight
        flat = z.reshape(-1, z.shape[-1])
        dist = flat.pow(2).sum(1, keepdim=True) - 2 * flat @ E.t() + E.pow(2).sum(1)[None]
        idx = dist.argmin(-1).view(z.shape[:-1])
        z_q = E[idx]
        loss = F.mse_loss(z_q, z.detach()) + self.beta * F.mse_loss(z, z_q.detach())
        return z + (z_q - z).detach(), idx, loss  # straight-through


class ResidualVectorQuantizer(nn.Module):
    """Variant A with S stages: each stage quantizes the residual left by the previous ones."""

    def __init__(self, stages, codebook_size=1024, dim=64, beta=0.25):
        super().__init__()
        self.layers = nn.ModuleList(VectorQuantizer(codebook_size, dim, beta) for _ in range(stages))

    def forward(self, z):
        residual, total, ids, loss = z, torch.zeros_like(z), [], z.new_zeros(())
        for layer in self.layers:
            q, idx, stage_loss = layer(residual)
            total, residual = total + q.detach(), residual - q.detach()
            ids.append(idx)
            loss = loss + stage_loss
        # one straight-through over the whole stack, so the encoder gets the gradient exactly once
        return z + (total - z).detach(), torch.stack(ids, -1), loss


class Quantizer(nn.Module):
    def __init__(self, variant="B", dim=64, codebook_size=1024, stages=1, beta=0.25):
        super().__init__()
        from vector_quantize_pytorch import FSQ, ResidualFSQ, ResidualVQ, VectorQuantize

        self.variant, self.stages = variant, stages
        vq_kwargs = {
            "B": dict(decay=0.99, kmeans_init=True, kmeans_iters=10, threshold_ema_dead_code=2),
            "C": dict(codebook_dim=8, use_cosine_sim=True),
        }
        if variant == "A":
            self.num_codes = codebook_size
            self.q = VectorQuantizer(codebook_size, dim, beta) if stages == 1 else \
                ResidualVectorQuantizer(stages, codebook_size, dim, beta)
        elif variant in vq_kwargs:
            self.num_codes = codebook_size
            kw = dict(dim=dim, codebook_size=codebook_size, commitment_weight=beta, **vq_kwargs[variant])
            self.q = VectorQuantize(**kw) if stages == 1 else ResidualVQ(num_quantizers=stages, **kw)
        elif variant == "D":
            self.num_codes = math.prod(FSQ_LEVELS)
            self.q = FSQ(levels=FSQ_LEVELS, dim=dim) if stages == 1 else \
                ResidualFSQ(levels=FSQ_LEVELS, dim=dim, num_quantizers=stages)
        else:
            raise ValueError(f"variant must be one of {list(VARIANTS)}, got {variant!r}")

    @property
    def bits(self):
        """Bits per position, all stages together."""
        return self.stages * math.log2(self.num_codes)

    def forward(self, z):
        with torch.autocast(z.device.type, enabled=False):
            out = self.q(z.float())
        z_q, idx = out[0], out[1]
        aux = out[2].sum() if len(out) > 2 else z.new_zeros((), dtype=torch.float32)
        if idx.dim() == 2:  # single stage: add the stage axis so every caller sees (B, N, S)
            idx = idx.unsqueeze(-1)
        return z_q, idx, aux
