import argparse
import time

import torch
from torch import nn
from torch.optim import Adam
from torch.utils.data import DataLoader

from .cache import load_index
from .config import ROOT
from .ctc import greedy_decode
from .dataset import LineDataset, pad_collate
from .model import CRNN, num_classes
from .predict import load_chars


def main():
    rows = load_index()[:42]
    alphabet = load_chars()
    print(f"lines:     {len(rows)}, e.g. {rows[0][2][:50]}...")
    print(f"alphabet:  {len(alphabet)} characters + blank = {len(alphabet) + 1} classes\n")

    loader = DataLoader(LineDataset(rows), batch_size=16,shuffle=True ,collate_fn=pad_collate)
    images, targets, input_lengths, target_lengths = next(iter(loader))
    print("one batch from pad_collate:")
    print(f"  images          {tuple(images.shape)}   (N, 1, H, widest W)")
    print(f"  targets         {tuple(targets.shape)}   all 16 labels joined, ids 1..{len(alphabet)}")
    print(f"  input_lengths   {input_lengths.tolist()}   frames per line (width // 4)")
    print(f"  target_lengths  {target_lengths.tolist()}   characters per line\n")

    model = CRNN(num_classes())
    epochs = 1

    optimizer = Adam(model.parameters(), lr=1e-3)
    ctc = nn.CTCLoss(blank=0)
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        
        for images, targets, input_lengths, target_lengths in loader:
            optimizer.zero_grad()
            log_probs = model(images)
            scores = log_probs

            loss = ctc(log_probs, targets, input_lengths, target_lengths)
        

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)

            optimizer.step() 
            #so gradients dont explode

            total_loss += loss.item()
            print(loss.item())
        print(
            f"Epoch {epoch + 1}/{epochs}, "
            f"Loss: {total_loss / len(loader):.4f}"
        )

    model.eval()
    with torch.no_grad():
        log_probs = model(images)
        preds = greedy_decode(log_probs.transpose(0, 1).cpu().numpy(), alphabet, lengths=input_lengths.cpu().numpy())
    print(preds[0], "\n", rows[0][2])
    #training loops




if __name__ == "__main__":
    main()
