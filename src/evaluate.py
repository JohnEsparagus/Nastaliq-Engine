"""Evaluate a checkpoint on clean synthetic validation lines."""

import argparse

import torch
from torch.utils.data import DataLoader

from .cache import CACHE
from .dataset import LineDataset, pad_collate
from .metrics import cer, wer
from .predict import load_chars, load_model
from .sequence import from_reading_order
from .train import CHECKPOINTS, decode, split_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=str(CHECKPOINTS / "best.pt"))
    parser.add_argument("--lines", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--cache", default=str(CACHE))
    args = parser.parse_args()
    if args.lines < 1 or args.batch_size < 1:
        parser.error("--lines and --batch-size must be positive")

    _, rows = split_rows(cache=args.cache)
    rows = rows[:args.lines]
    if not rows:
        parser.error("no validation lines found")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    chars = load_chars()
    model = load_model(chars, args.checkpoint).to(device)
    loader = DataLoader(LineDataset(rows, cache=args.cache), batch_size=args.batch_size, collate_fn=pad_collate)

    print(f"Evaluating {len(rows):,} clean synthetic validation lines on {device}", flush=True)
    predictions = []
    with torch.inference_mode():
        for images, _, input_lengths, _ in loader:
            decoded = decode(model(images.to(device)), input_lengths, chars)
            predictions.extend(from_reading_order(text) for text in decoded)

    # Score returned text against original logical-order labels, including spaces
    # and punctuation. WER uses whitespace-separated words; no extra normalization.
    references = [label for _, _, label in rows]
    print(f"CER: {cer(predictions, references):.2%}")
    print(f"WER: {wer(predictions, references):.2%}")


if __name__ == "__main__":
    main()
