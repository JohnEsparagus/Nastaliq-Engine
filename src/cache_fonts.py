"""Build a portable cache with one deterministically assigned font per sentence."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

from PIL import features

from .config import CORPUS, DATA, ROOT
from .render import ABOVE, BELOW, FONT_SIZE, HEIGHT, PAD, load_font, render_line
from .sequence import output_frames, required_frames, visual_order


def assign_fonts(indices, count, seed):
    indices = list(indices)
    random.Random(seed).shuffle(indices)
    return sorted((index, position % count) for position, index in enumerate(indices))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fonts", nargs="+", type=Path, help="font paths; default: all bundled TTFs")
    parser.add_argument("--output", type=Path, default=DATA / "renders" / "mixed")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, help="render a random subset for a smoke test")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if not features.check_feature("raqm"):
        parser.error("RAQM unavailable. On Ubuntu/Debian install python3-pil and libfribidi0; see README.")
    paths = args.fonts or sorted((ROOT / "fonts").rglob("*.ttf"))
    paths = list(dict.fromkeys(path.resolve() for path in paths))
    if not paths:
        parser.error("no fonts found")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("output must be empty; choose a new directory to preserve existing caches")
    fonts = [load_font(path=path) for path in paths]
    sentences = [line.split("\t", 1)[1] for line in CORPUS.read_text(encoding="utf-8").splitlines()]
    if not sentences:
        parser.error("corpus is empty")
    indices = list(range(len(sentences)))
    if args.limit:
        indices = random.Random(args.seed).sample(indices, min(args.limit, len(indices)))
    jobs = assign_fonts(indices, len(fonts), args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    kept, assignments, skipped = [], [], Counter()
    counts = Counter()
    for done, (index, font_id) in enumerate(jobs, 1):
        label = sentences[index]
        try:
            image = render_line(label, fonts[font_id])
        except ValueError:
            skipped[f"{font_id}: clipped or empty"] += 1
            continue
        if output_frames(image.width) < required_frames(visual_order(label)):
            skipped[f"{font_id}: too few CTC frames"] += 1
            continue
        image.save(args.output / f"{index:06d}.png")
        kept.append(f"{index}\t{image.width}\t{label}\n")
        assignments.append(f"{index}\t{font_id}\n")
        counts[font_id] += 1
        if done % 1000 == 0:
            print(f"{done:,}/{len(jobs):,} processed", flush=True)
    if not kept:
        raise RuntimeError(f"No usable renders: {dict(skipped)}")
    metadata = {
        "seed": args.seed,
        "corpus_sha256": hashlib.sha256(CORPUS.read_bytes()).hexdigest(),
        "raqm": features.version_feature("raqm"),
        "height": HEIGHT, "font_size": FONT_SIZE, "above": ABOVE, "below": BELOW, "pad": PAD,
        "fonts": [{"id": i, "name": p.name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                   "lines": counts[i]} for i, p in enumerate(paths)],
        "skipped": dict(skipped),
    }
    (args.output / "fonts.tsv").write_text("".join(assignments), encoding="utf-8")
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    # Publish the index last so an interrupted build is not mistaken for a complete cache.
    (args.output / "index.tsv").write_text("".join(kept), encoding="utf-8")
    print(f"Saved {len(kept):,} lines to {args.output}")
    for i, path in enumerate(paths):
        print(f"  {path.name}: {counts[i]:,}")
    print(f"Skipped: {dict(skipped)}")


if __name__ == "__main__":
    main()
