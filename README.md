# Nastaliq-Engine
I had difficulty getting resources to learn urdu. That is when I realised the OCR quality isnt great. Searching is really hard, with such a complex written language such as urdu, this is gonna be a challenge but smth im willing to undertake...

## Layout

```
src/     pipeline: normalize -> build_corpus -> render -> augment -> sequence -> model -> ctc
tests/   unit tests
misc/    previews and benchmarks
data/    corpus and render cache (git-ignored, except charset.json)
```

## Setup

```bash
sudo apt install python3-pil fonts-noto-core    # Pillow with libraqm, Noto Nastaliq Urdu
python3 -m venv --system-site-packages .venv
.venv/bin/pip install -r requirements.txt
```

## Running

Everything runs from the repo root as a module:

```bash
python -m src.build_corpus          # data/corpus.tsv, data/charset.json
python -m src.cache                 # clean render of every line
python -m misc.preview_augment      # out/augment_sheet.png
python -m unittest discover -s tests -t .
```

Evaluate a trained checkpoint on 2,000 clean synthetic validation lines:

```bash
python -m src.evaluate --checkpoint checkpoints/best.pt
```

Use `--lines 100` for a quick run. CER and WER are corpus-wide error percentages
(lower is better), using Levenshtein distance on characters and whitespace-separated
words respectively. Scoring includes spaces and punctuation, compares returned Urdu
text with the original labels, and applies no additional normalization. These are
validation results on synthetic images, not a held-out real-scan test.

## Mixed-font training (render on Linux)

On Ubuntu/Debian, install Pillow with RAQM and create a Linux-specific venv. Do
not copy the Windows `.venv` to Linux. Copy the repository (including `fonts/`)
and the existing `data/corpus.tsv` and `data/charset.json` to that machine.

```bash
sudo apt update
sudo apt install python3-pil python3-venv libfribidi0 fonts-noto-core
python3 -m venv --system-site-packages .venv-linux
source .venv-linux/bin/activate
python -m pip install -r requirements.txt
python -c "from PIL import features; assert features.check_feature('raqm'), 'RAQM unavailable'; print('RAQM ready')"
```

If an existing venv has its own Pillow without RAQM, use the fresh venv above;
it uses the distro's Pillow instead. The renderer checks RAQM before generating
images. First try a small cache and inspect the generated images:

```bash
python -m src.cache_fonts --limit 200 --output data/renders/mixed-smoke
```

Then build the full cache (all seven bundled fonts by default):

```bash
python -m src.cache_fonts --output data/renders/mixed
python -m src.train --cache data/renders/mixed --checkpoint-dir checkpoints/mixed
python -m src.evaluate --cache data/renders/mixed --checkpoint checkpoints/mixed/best.pt
```

For Nastaliq-only training, select the two Nastaliq fonts explicitly:

```bash
python -m src.cache_fonts --output data/renders/nastaliq-mixed --fonts fonts/gulzar/Gulzar-Regular.ttf 'fonts/notonastaliqurdu/NotoNastaliqUrdu[wght].ttf'
```

Each sentence gets one reproducible font assignment, balanced before clipping/CTC
rejections. This keeps dataset size close to the original; it does not render
every sentence in every font or rotate fonts each epoch. Original sentence IDs
preserve the source-based training/validation split. `fonts.tsv` records each
image's font ID; `metadata.json` records font hashes, counts and the corpus hash.
The output directory must be empty so an old cache cannot be silently mixed in.
The existing fixed rendering band is retained; check small text and clipping on
the new fonts before a long run. All selected fonts appear in the mixed dataset;
this is not an unseen-font benchmark.

To train on Windows, copy the completed `data/renders/mixed/` directory and the
matching corpus and charset back, then run the same training command. Reading
cached PNGs needs no RAQM. Use a new checkpoint directory for a new experiment;
the original default cache and checkpoints remain selectable as before.

## Native Windows RAQM

Pillow's Windows wheel can provide RAQM when the FriBiDi DLL is loaded. With
64-bit MinGW-w64 GCC and Ninja on PATH, run inside your Windows venv:

```powershell
python -m misc.setup_raqm_windows
python -c "from PIL import features; print(features.check_feature('raqm'))"
python -m src.cache_fonts --limit 200 --output data/renders/windows-smoke
```

The setup builds FriBiDi 1.0.18 from its official source release, checks the
archive SHA-256, and installs the DLL plus a startup loader only inside the venv.
Keep `raqm-build/` in the venv for the source and its licence. No system DLLs are
replaced. Recreating the venv requires running setup again; restart any existing
Python sessions after setup. The check must print `True` before rendering.

After checking samples, use `python -m src.cache_fonts` for the full mixed cache
and the same `--cache` / `--checkpoint-dir` training commands shown above.



