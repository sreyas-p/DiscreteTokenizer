# DiscreteTokenizer

Image and speech generators such as MaskGIT, Parti and AudioLM don't work on pixels or waveforms directly. They first
turn each input into a short grid of discrete tokens using a tokenizer. Tokenizers often suffer from codebook collapse,
where only a few codes get used and reconstructions come back blurry. This project compares four fixes for collapse on
celebrity faces (CelebA) and on speech (LibriSpeech), using the same encoder design, a frozen pretrained decoder and the
same bit budget for every variant, and includes an app that shows the tokens and reconstructions side by side.

## Running the app

**1. Install** (Python 3.10+):

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**2. Get trained checkpoints.** The app loads every `runs/<modality>_<variant>/last.pt` it finds, for example
`runs/image_B/last.pt` or `runs/audio_A/last.pt`. Either copy them from a finished Kaggle or Colab run, or train your
own on a GPU:

```bash
# images: CelebA (official or Kaggle download) under data/
for v in A B C D; do python train.py --modality image --variant $v --steps 300 --data-root data; done
# audio: LibriSpeech dev-clean and test-clean extracted under data/
for v in A B C D; do python train.py --modality audio --variant $v --steps 150 --data-root data --train-split dev-clean; done
python plot.py                     # optional: collapse curves for the app's third tab
```

[`notebooks/DiscreteTokenizer.ipynb`](notebooks/DiscreteTokenizer.ipynb) does all of this on a free Colab GPU, including
the data downloads.

**3. Start the app:**

```bash
python app.py                      # opens at http://127.0.0.1:7860
python app.py --share              # in Colab or Kaggle: prints a public link
python app.py --runs /path/to/runs # checkpoints stored somewhere else
```

**4. Use it:**

- **Image tab:** upload a photo of a face. For each trained variant you see the 16×16 token map (one color per code),
  the decoded face, and how many distinct codes the face used.
- **Audio tab:** upload a clip (wav, flac, m4a or mp3; the first 10 seconds are used) or record with the microphone.
  For each variant you see the tokens per residual stage, the decoded spectrogram, and the decoded audio to play.
- **Codebook collapse tab:** codebook usage and perplexity over training for every variant, images next to audio.
