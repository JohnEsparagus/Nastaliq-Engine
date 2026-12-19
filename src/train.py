import argparse
import random
import time
from pathlib import Path

import torch
from torch import nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

from .cache import CACHE, load_index
from .config import CORPUS, ROOT
from .ctc import greedy_decode
from .dataset import LineDataset, pad_collate
from .metrics import cer
from .model import CRNN
from .predict import load_chars
from .sequence import from_reading_order

CHECKPOINTS = ROOT / "checkpoints"
VAL_SOURCE = "urd_news_2019_10K"


def split_rows(limit=None, cache=CACHE):
    sources = [line.split("\t", 1)[0] for line in CORPUS.read_text(encoding="utf-8").splitlines()]
    rows = load_index(cache)
    train = [row for row in rows if sources[row[0]] != VAL_SOURCE]
    val = [row for row in rows if sources[row[0]] == VAL_SOURCE]
    random.Random(0).shuffle(val)
    return train[:limit] if limit else train, val


def bucket_batches(rows, batch_size, rng):
    order = list(range(len(rows)))
    rng.shuffle(order)
    chunk = batch_size * 50
    batches = []
    for start in range(0, len(order), chunk):
        part = sorted(order[start:start + chunk], key=lambda i: rows[i][1])
        batches += [part[i:i + batch_size] for i in range(0, len(part), batch_size)]
    rng.shuffle(batches)
    return batches


def decode(log_probs, input_lengths, alphabet):
    scores = log_probs.detach().permute(1, 0, 2).cpu().numpy()
    return greedy_decode(scores, alphabet, lengths=input_lengths.numpy())


def ids_to_text(targets, target_lengths, alphabet):
    pieces = torch.split(targets, target_lengths.tolist())
    return ["".join(alphabet[i - 1] for i in ids.tolist()) for ids in pieces]


def train_step(model, batch, ctc, optimizer, device):
    images, targets, input_lengths, target_lengths = batch
    optimizer.zero_grad()
    log_probs = model(images.to(device))
    loss = ctc(log_probs, targets.to(device), input_lengths, target_lengths)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
    optimizer.step()
    return loss.item(), log_probs


def evaluate(model, loader, alphabet, device):
    model.eval()
    predictions, references = [], []
    with torch.no_grad():
        for images, targets, input_lengths, target_lengths in loader:
            predictions += decode(model(images.to(device)), input_lengths, alphabet)
            references += ids_to_text(targets, target_lengths, alphabet)
    model.train()
    return cer(predictions, references), predictions, references


def overfit(args, alphabet, device):
    rows = load_index(args.cache)[:16]
    batch = next(iter(DataLoader(LineDataset(rows, cache=args.cache), batch_size=16, collate_fn=pad_collate)))
    references = ids_to_text(batch[1], batch[3], alphabet)
    model = CRNN(len(alphabet) + 1).to(device)
    optimizer = Adam(model.parameters(), lr=args.lr)
    ctc = nn.CTCLoss(blank=0)
    print(f"overfitting 16 lines on {device}, {sum(p.numel() for p in model.parameters()):,} weights\n")

    start = time.perf_counter()
    for step in range(1, args.steps + 1):
        loss, log_probs = train_step(model, batch, ctc, optimizer, device)
        if step == 1 or step % 25 == 0:
            exact = sum(p == r for p, r in zip(decode(log_probs, batch[2], alphabet), references))
            print(f"step {step:4}  loss {loss:7.3f}  exact {exact:2}/16  {(time.perf_counter() - start) / step:.2f} s/step")
            if exact == 16:
                break

    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "step": step, "loss": loss}, args.checkpoint_dir / "overfit.pt")
    print(f"\nsaved {args.checkpoint_dir / 'overfit.pt'}")


def train(args, alphabet, device):
    train_rows, val_rows = split_rows(args.limit, args.cache)
    val_rows = val_rows[:args.val_lines]
    if not train_rows or not val_rows:
        raise ValueError("cache must contain both training and validation lines")
    print(f"train {len(train_rows):,} lines, val {len(val_rows):,} lines (2019), device {device}\n")

    train_ds = LineDataset(train_rows, augment=True, cache=args.cache)
    val_loader = DataLoader(LineDataset(val_rows, cache=args.cache), batch_size=args.batch_size, collate_fn=pad_collate,
                            num_workers=args.workers)
    model = CRNN(len(alphabet) + 1).to(device)
    optimizer = Adam(model.parameters(), lr=args.lr)
    scheduler = ReduceLROnPlateau(optimizer, factor=0.5, patience=2)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)

    first_epoch, best = 1, float("inf")
    if args.resume:
        state = torch.load(args.resume, map_location=device)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        first_epoch, best = state["epoch"] + 1, state["best_cer"]
        print(f"resumed from {args.resume} at epoch {state['epoch']}, best CER {best:.2%}\n")

    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    history = args.checkpoint_dir / "history.csv"
    if not history.exists():
        history.write_text("epoch,train_loss,val_cer,lr,minutes\n")

    for epoch in range(first_epoch, args.epochs + 1):
        train_ds.seed = epoch
        loader = DataLoader(train_ds, batch_sampler=bucket_batches(train_rows, args.batch_size, random.Random(epoch)),
                            collate_fn=pad_collate, num_workers=args.workers, pin_memory=device.type == "cuda")
        start, total = time.perf_counter(), 0.0
        for step, batch in enumerate(loader, 1):
            loss, _ = train_step(model, batch, ctc, optimizer, device)
            total += loss
            if step % args.log_every == 0:
                print(f"epoch {epoch}  step {step}/{len(loader)}  loss {total / step:.3f}  "
                      f"{(time.perf_counter() - start) / step:.2f} s/step")

        val_cer, predictions, references = evaluate(model, val_loader, alphabet, device)
        scheduler.step(val_cer)
        lr = optimizer.param_groups[0]["lr"]
        minutes = (time.perf_counter() - start) / 60
        print(f"\nepoch {epoch}: train loss {total / len(loader):.3f}  val CER {val_cer:.2%}  lr {lr:.0e}  {minutes:.1f} min")
        print(f"  read:     {from_reading_order(predictions[0])}")
        print(f"  expected: {from_reading_order(references[0])}")

        best = min(best, val_cer)
        state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "epoch": epoch, "cer": val_cer, "best_cer": best}
        torch.save(state, args.checkpoint_dir / "last.pt")
        if val_cer == best:
            torch.save(state, args.checkpoint_dir / "best.pt")
            print(f"  new best, saved {args.checkpoint_dir / 'best.pt'}")
        with open(history, "a") as f:
            f.write(f"{epoch},{total / len(loader):.4f},{val_cer:.4f},{lr:.2e},{minutes:.2f}\n")
        print()


def main():
    parser = argparse.ArgumentParser(description="Train the Nastaliq CRNN.")
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--checkpoint-dir", type=Path, default=CHECKPOINTS)
    parser.add_argument("--overfit", action="store_true", help="memorise 16 lines to check the pipeline")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--val-lines", type=int, default=2000)
    parser.add_argument("--limit", type=int, help="train on only the first N lines, for quick runs")
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--resume", help="checkpoints/last.pt to continue a run")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    alphabet = load_chars()
    if args.overfit:
        overfit(args, alphabet, device)
    else:
        train(args, alphabet, device)


if __name__ == "__main__":
    main()
