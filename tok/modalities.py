"""Everything that differs between images and audio, behind one interface.

train.py, evaluate.py and app.py only call the methods below, so adding a modality means adding one class.
"""
import torch
import torch.nn.functional as F

from .data import RandomAudio, RandomImages, celeba, speech
from .decoder import AudioDecoder, ImageDecoder, random_dac, random_vqvae
from .metrics import mrstft_loss, psnr, si_sdr
from .model import AudioEncoder, ImageEncoder, Tokenizer


class ImageSpec:
    name, unit = "image", "image"
    latent_dim, stages, batch_size = 64, 1, 64     # 64 images x 256 positions >= 1024 codes for k-means init
    positions_per_item = (64 // ImageDecoder.downsample) ** 2  # 256 tokens per 64x64 image

    def decoder(self, smoke):
        return ImageDecoder(random_vqvae() if smoke else None)

    def encoder(self):
        return ImageEncoder(self.latent_dim)

    def train_set(self, args):
        return RandomImages(1024) if args.smoke else celeba(args.data_root, "train")

    def test_set(self, args, smoke):
        if smoke:
            return RandomImages(args.eval_size, seed=1)
        return celeba(args.data_root, "test", eval_size=args.eval_size)

    def recon_loss(self, x_hat, x, args, lpips_fn=None):
        terms = {"l1": (x_hat - x).abs().mean()}
        if lpips_fn is not None:
            terms["lpips"] = lpips_fn(x_hat, x).mean()
        return terms["l1"] + args.lpips_weight * terms.get("lpips", 0.0), terms

    def evaluator(self, device, use_lpips=True):
        return ImageEvaluator(device, use_lpips)


class AudioSpec:
    name, unit = "audio", "second"
    latent_dim, stages, batch_size = 128, 4, 32    # 32 clips x 50 frames >= 1024 codes for k-means init
    positions_per_item = AudioDecoder.sample_rate // AudioDecoder.downsample  # 50 frames per second

    def decoder(self, smoke):
        return AudioDecoder(random_dac() if smoke else None)

    def encoder(self):
        return AudioEncoder(self.latent_dim)

    def train_set(self, args):
        return RandomAudio(512) if args.smoke else speech(args.data_root, args.train_split)

    def test_set(self, args, smoke):
        if smoke:
            return RandomAudio(args.eval_size, seconds=2.0, seed=1)
        return speech(args.data_root, args.test_split, eval_size=args.eval_size, train=False)

    def recon_loss(self, x_hat, x, args, lpips_fn=None):
        terms = {"mrstft": mrstft_loss(x_hat, x), "l1": (x_hat - x).abs().mean()}
        return terms["mrstft"] + 0.1 * terms["l1"], terms

    def evaluator(self, device, use_lpips=True):
        return AudioEvaluator()


MODALITIES = {"image": ImageSpec(), "audio": AudioSpec()}


def build_tokenizer(modality, variant, smoke=False):
    spec = MODALITIES[modality]
    return Tokenizer(spec.encoder(), spec.decoder(smoke), variant, spec.latent_dim, spec.stages)


def bits_per_item(modality, model):
    """Bits per image, or per second of audio."""
    return MODALITIES[modality].positions_per_item * model.quantizer.bits


def latent_loss(latent, target):
    """MSE to the teacher latent, relative to the teacher's variance so both modalities are on the same scale."""
    return F.mse_loss(latent.float(), target.float()) / target.float().var().clamp(min=1e-8)


def load_tokenizer(path, device="cpu"):
    """Checkpoint -> (model in eval mode, checkpoint dict). The frozen decoder comes from the hub."""
    ck = torch.load(path, map_location=device)
    model = build_tokenizer(ck["modality"], ck["variant"], ck["smoke"]).to(device).eval()
    model.load_state_dict(ck["model"], strict=False)
    return model, ck


class ImageEvaluator:
    def __init__(self, device, use_lpips):
        from torchmetrics.functional.image import structural_similarity_index_measure

        self.ssim, self.lpips, self.sums, self.n = structural_similarity_index_measure, None, {}, 0
        if use_lpips:
            import lpips
            self.lpips = lpips.LPIPS(net="vgg", verbose=False).to(device).eval()

    def update(self, x_hat, x):
        add = {"psnr": psnr(x_hat, x),
               "ssim": self.ssim((x_hat + 1) / 2, (x + 1) / 2, data_range=1.0, reduction="sum").item()}
        if self.lpips is not None:
            add["lpips"] = self.lpips(x_hat, x).sum().item()
        for k, v in add.items():
            self.sums[k] = self.sums.get(k, 0.0) + v
        self.n += x.shape[0]

    def result(self):
        return {k: v / self.n for k, v in self.sums.items()}

    def save_examples(self, xs, x_hats, out, name):
        from torchvision.utils import save_image
        save_image((torch.cat([xs[0][:8], x_hats[0][:8]]) + 1) / 2, out / f"recon_{name}.png", nrow=8)


class AudioEvaluator:
    def __init__(self):
        self.vals = {"si_sdr": [], "stft_dist": [], "stoi": []}

    def update(self, x_hat, x):
        for a, b in zip(x_hat, x):
            self.vals["si_sdr"].append(si_sdr(a, b))
            self.vals["stft_dist"].append(mrstft_loss(a, b).item())
            try:
                from pystoi import stoi
                self.vals["stoi"].append(stoi(b.flatten().cpu().numpy(), a.flatten().cpu().numpy(), 16000))
            except ImportError:
                pass

    def result(self):
        return {k: sum(v) / len(v) for k, v in self.vals.items() if v}

    def save_examples(self, xs, x_hats, out, name):
        import soundfile as sf
        for i, (x, x_hat) in enumerate(list(zip(xs, x_hats))[:3]):
            sf.write(out / f"{name}_clip{i}_orig.wav", x.flatten().cpu().numpy(), 16000)
            sf.write(out / f"{name}_clip{i}_recon.wav", x_hat.flatten().cpu().numpy(), 16000)
