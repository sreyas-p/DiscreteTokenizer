"""Datasets: CelebA faces (images) and LibriSpeech / LibriTTS speech (audio).

Images: CelebA at 64x64 in [-1, 1].

Liu, Luo, Wang, Tang. "Deep Learning Face Attributes in the Wild." ICCV 2015.
https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html

Works with either download, placed anywhere under <root>/celeba (or directly under <root>):
  - official / torchvision:  img_align_celeba/*.jpg + list_eval_partition.txt
  - Kaggle (jessicali9530/celeba-dataset):  img_align_celeba/img_align_celeba/*.jpg + list_eval_partition.csv
Splits follow the official partition file (0 = train, 1 = valid, 2 = test). The eval set is the first
`eval_size` images of the test split and is never trained on.

Audio: any folder of .flac / .wav speech, e.g. LibriSpeech (openslr.org/12) or LibriTTS (openslr.org/60).
    Panayotov et al. "LibriSpeech: an ASR corpus based on public domain audio books." ICASSP 2015.
Files are read with soundfile, resampled once to 16 kHz and peak-normalized. Training uses random 1 s crops
(silent crops are skipped); evaluation uses the first seconds of the first `eval_size` files of the test split.
"""
import io
import random
import shutil
import subprocess
from pathlib import Path

import soundfile as sf
import torch
import torchaudio.functional as AF
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

SPLITS = {"train": 0, "valid": 1, "test": 2}


def _find(base, pattern, max_depth=4):
    """First match of `pattern` at most `max_depth` folders below base. Never walks into the 200k image files."""
    for depth in range(max_depth + 1):
        hits = sorted(base.glob("/".join(["*"] * depth + [pattern])))
        if hits:
            return hits[0]
    raise FileNotFoundError(f"no {pattern} within {max_depth} folders of {base}; see the README for CelebA")


def read_partition(path):
    """list_eval_partition.txt ("000001.jpg 0") or .csv ("image_id,partition" header) -> [(name, split)]."""
    rows = []
    for line in Path(path).read_text().splitlines():
        parts = line.replace(",", " ").split()
        if len(parts) == 2 and parts[1].isdigit():
            rows.append((parts[0], int(parts[1])))
    return rows


class CelebA(Dataset):
    def __init__(self, root="data", split="train", image_size=64, limit=None):
        base = Path(root) / "celeba" if (Path(root) / "celeba").is_dir() else Path(root)
        partition = _find(base, "list_eval_partition.[tc][xs][tv]")  # .txt (official) or .csv (Kaggle)
        self.image_dir = _find(base, "000001.jpg").parent
        self.files = [name for name, s in read_partition(partition) if s == SPLITS[split]][:limit]
        self.tf = T.Compose([T.CenterCrop(178), T.Resize(image_size), T.ToTensor(),
                             T.Normalize([0.5] * 3, [0.5] * 3)])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        return self.tf(Image.open(self.image_dir / self.files[i]).convert("RGB"))


def celeba(root="data", split="train", image_size=64, eval_size=10000):
    return CelebA(root, split, image_size, limit=eval_size if split == "test" else None)


class RandomImages(Dataset):
    """Smooth random images, only for tests and --smoke runs (no download needed)."""

    def __init__(self, n, image_size=64, seed=0):
        self.n, self.size, self.seed = n, image_size, seed

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        g = torch.Generator().manual_seed(self.seed * 1_000_003 + i)
        x = torch.rand(1, 3, 4, 4, generator=g)
        return torch.nn.functional.interpolate(x, size=self.size, mode="bilinear")[0] * 2 - 1


SAMPLE_RATE = 16000
AUDIO_EXTENSIONS = (".flac", ".wav")


def audio_files(root, split):
    """All audio files under the folder named `split` (e.g. dev-clean) anywhere below root, sorted."""
    dirs = sorted(p for p in Path(root).rglob(split) if p.is_dir())
    if not dirs:
        raise FileNotFoundError(f"no folder named {split!r} under {root}; see the README for where to put the audio")
    files = sorted(f for f in dirs[0].rglob("*") if f.suffix.lower() in AUDIO_EXTENSIONS)
    if not files:
        raise FileNotFoundError(f"no .flac/.wav files under {dirs[0]}")
    return files


def _read_any(path):
    """soundfile for wav/flac/ogg; ffmpeg for everything else (m4a, mp3, webm...), e.g. uploads in the app."""
    try:
        return sf.read(str(path), dtype="float32", always_2d=True)
    except sf.LibsndfileError:
        if shutil.which("ffmpeg") is None:
            raise ValueError(f"cannot read {Path(path).suffix} audio without ffmpeg; use a .wav or .flac file")
        wav = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(SAMPLE_RATE),
                              "-f", "wav", "pipe:1"], capture_output=True, check=True).stdout
        return sf.read(io.BytesIO(wav), dtype="float32", always_2d=True)


def load_audio(path, max_seconds=None):
    """Mono float32 waveform at 16 kHz, shape (1, T), peak-normalized to 0.95. Reads any format ffmpeg knows."""
    x, sr = _read_any(path)
    x = torch.from_numpy(x).mean(1)
    if sr != SAMPLE_RATE:
        x = AF.resample(x, sr, SAMPLE_RATE)
    if max_seconds:
        x = x[: int(max_seconds * SAMPLE_RATE)]
    return (x * 0.95 / x.abs().max().clamp(min=1e-8))[None]


class SpeechCrops(Dataset):
    """Random fixed-length crops for training. Near-silent crops are retried."""

    def __init__(self, files, seconds=1.0, min_rms=1e-2, tries=10):
        self.files, self.n, self.min_rms, self.tries = files, int(seconds * SAMPLE_RATE), min_rms, tries

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        for _ in range(self.tries):
            x = load_audio(self.files[i])
            start = random.randint(0, max(0, x.shape[-1] - self.n))
            crop = x[:, start:start + self.n]
            if crop.pow(2).mean().sqrt() >= self.min_rms:
                break
            i = random.randrange(len(self.files))
        return torch.nn.functional.pad(crop, (0, self.n - crop.shape[-1]))


class SpeechClips(Dataset):
    """Fixed evaluation clips: the first `seconds` of each file, variable length (use batch size 1)."""

    def __init__(self, files, seconds=4.0):
        self.files, self.seconds = files, seconds

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        return load_audio(self.files[i], self.seconds)


def speech(root="data", split="train-clean-100", eval_size=200, train=True):
    files = audio_files(root, split)
    return SpeechCrops(files) if train else SpeechClips(files[:eval_size])


class RandomAudio(Dataset):
    """Harmonic tones with vibrato and gaps, only for tests and --smoke runs (no download needed)."""

    def __init__(self, n, seconds=1.0, seed=0):
        self.n, self.T, self.seed = n, int(seconds * SAMPLE_RATE), seed

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        g = torch.Generator().manual_seed(self.seed * 1_000_003 + i)
        t = torch.arange(self.T) / SAMPLE_RATE
        f0 = 100 + 200 * torch.rand(1, generator=g)
        phase = 2 * torch.pi * torch.cumsum(f0 * (1 + 0.05 * torch.sin(2 * torch.pi * 5 * t)), 0) / SAMPLE_RATE
        x = sum(torch.sin(k * phase) / k for k in range(1, 6))
        x = x * (torch.sin(2 * torch.pi * (0.5 + torch.rand(1, generator=g)) * t) > -0.3)
        x = x + 0.02 * torch.randn(self.T, generator=g)
        return (x * 0.95 / x.abs().max())[None]
