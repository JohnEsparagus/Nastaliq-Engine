# Urdu fonts

Downloaded from the Google Fonts repository. Each directory includes its SIL Open
Font License in `OFL.txt`.

- `gulzar/Gulzar-Regular.ttf`: Gulzar, another Nastaliq design.
- `notonastaliqurdu/NotoNastaliqUrdu[wght].ttf`: Noto Nastaliq Urdu, variable weight.
- `notonaskharabic/NotoNaskhArabic[wght].ttf`: Noto Naskh Arabic, a Naskh design
  supporting Urdu; useful for exploring a different script style.
- `amiri/Amiri-Regular.ttf`: Amiri, a book-oriented Naskh design.
- `scheherazadenew/ScheherazadeNew-Regular.ttf`: Scheherazade New, a traditional
  Naskh design with broad Arabic-script coverage.
- `lateef/Lateef-Regular.ttf`: Lateef, a flowing Arabic-script design.
- `harmattan/Harmattan-Regular.ttf`: Harmattan, a simpler Arabic-script design.

The four additional regular fonts passed an isolated-glyph check against the
project's character set (no missing-glyph matches). This does not verify joined
Urdu shaping: inspect RAQM-rendered samples before using them for training.
These additions broaden script styles; they are not additional Nastaliq families.

Sources:

- https://github.com/google/fonts/tree/main/ofl/gulzar
- https://github.com/google/fonts/tree/main/ofl/notonastaliqurdu
- https://github.com/google/fonts/tree/main/ofl/notonaskharabic
- https://github.com/google/fonts/tree/main/ofl/amiri
- https://github.com/google/fonts/tree/main/ofl/scheherazadenew
- https://github.com/google/fonts/tree/main/ofl/lateef
- https://github.com/google/fonts/tree/main/ofl/harmattan

From the project root:

```bash
python -m src.render --font fonts/gulzar/Gulzar-Regular.ttf
python -m src.predict --checkpoint checkpoints/best.pt --font fonts/gulzar/Gulzar-Regular.ttf --text "پاکستان"
```

In Python, use `load_font(path="fonts/gulzar/Gulzar-Regular.ttf")`.
RAQM is the shaping engine; the font path selects the letter designs. Keep RAQM
for Urdu. BASIC is only useful for illustrating what missing shaping looks like.
Check support with:

```bash
python -c "from PIL import features; print(features.check_feature('raqm'))"
```

If this prints `False`, use the root README's native Windows FriBiDi setup
(`python -m misc.setup_raqm_windows`, requiring MinGW-w64 GCC and Ninja), or the
Linux/WSL setup with `python3-pil` and a system-site-packages venv.
The renderer rejects missing RAQM rather than silently generating unjoined text.

These options select fonts for rendering experiments; they do not change the
training cache or automatically train the model on multiple fonts. To build a
mixed-font training cache, run `python -m src.cache_fonts` with RAQM available,
then use `python -m src.train --cache data/renders/mixed --checkpoint-dir checkpoints/mixed`.
See the root README for Linux setup and portable-cache instructions. The current
fixed rendering band was tuned for Noto Nastaliq; check the size and clipping of
new-font samples before building a training dataset.
