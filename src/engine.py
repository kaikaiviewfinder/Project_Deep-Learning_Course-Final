import os
import time
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from tqdm import tqdm

from .metrics import evaluate_captions


def set_seed(seed: int = 42):
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(device_arg: str = "auto"):
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def train_one_epoch(model_name: str, encoder, decoder, dataloader, optimizer, criterion, device, grad_clip: float = 5.0):
    encoder.train()
    decoder.train()
    total_loss = 0.0
    total_tokens = 0
    pbar = tqdm(dataloader, desc="train", leave=False)
    for images, captions, _ in pbar:
        images = images.to(device, non_blocking=True)
        captions = captions.to(device, non_blocking=True)
        targets = captions[:, 1:].contiguous()

        optimizer.zero_grad(set_to_none=True)
        if model_name == "baseline":
            features = encoder(images)
            logits = decoder(features, captions)
        elif model_name == "attention":
            encoder_out = encoder(images)
            logits = decoder(encoder_out, captions)
        else:
            raise ValueError(f"Unknown model_name: {model_name}")

        loss = criterion(logits.view(-1, logits.size(-1)), targets.view(-1))
        loss.backward()
        if grad_clip and grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(list(encoder.parameters()) + list(decoder.parameters()), grad_clip)
        optimizer.step()

        non_pad = targets.ne(criterion.ignore_index).sum().item()
        total_loss += float(loss.item()) * non_pad
        total_tokens += non_pad
        pbar.set_postfix(loss=float(loss.item()))
    return total_loss / max(total_tokens, 1)


@torch.no_grad()
def validate_loss(model_name: str, encoder, decoder, dataloader, criterion, device):
    encoder.eval()
    decoder.eval()
    total_loss = 0.0
    total_tokens = 0
    for images, captions, _ in tqdm(dataloader, desc="val_loss", leave=False):
        images = images.to(device, non_blocking=True)
        captions = captions.to(device, non_blocking=True)
        targets = captions[:, 1:].contiguous()
        if model_name == "baseline":
            features = encoder(images)
            logits = decoder(features, captions)
        else:
            encoder_out = encoder(images)
            logits = decoder(encoder_out, captions)
        loss = criterion(logits.view(-1, logits.size(-1)), targets.view(-1))
        non_pad = targets.ne(criterion.ignore_index).sum().item()
        total_loss += float(loss.item()) * non_pad
        total_tokens += non_pad
    return total_loss / max(total_tokens, 1)


@torch.no_grad()
def generate_predictions(model_name: str, encoder, decoder, dataloader, vocab, device, max_len: int = 30, limit: int = 0):
    encoder.eval()
    decoder.eval()
    image_names: List[str] = []
    candidates: List[str] = []
    references_list: List[List[str]] = []

    count = 0
    for images, batch_image_names, batch_refs in tqdm(dataloader, desc="generate", leave=False):
        images = images.to(device, non_blocking=True)
        if model_name == "baseline":
            features = encoder(images)
            generated_ids = decoder.generate(features, vocab.bos_idx, vocab.eos_idx, max_len=max_len)
        else:
            encoder_out = encoder(images)
            generated_ids = decoder.generate(encoder_out, vocab.bos_idx, vocab.eos_idx, max_len=max_len)

        for name, ids, refs in zip(batch_image_names, generated_ids, batch_refs):
            image_names.append(name)
            candidates.append(vocab.decode(ids))
            references_list.append(refs)
            count += 1
            if limit and count >= limit:
                return image_names, candidates, references_list
    return image_names, candidates, references_list


def evaluate_model(model_name: str, encoder, decoder, dataloader, vocab, device, max_len: int = 30, limit: int = 0) -> Tuple[Dict[str, float], List[Dict]]:
    image_names, candidates, references_list = generate_predictions(
        model_name, encoder, decoder, dataloader, vocab, device, max_len=max_len, limit=limit
    )
    metrics = evaluate_captions(candidates, references_list)
    rows = []
    for name, cand, refs in zip(image_names, candidates, references_list):
        rows.append({
            "image": name,
            "prediction": cand,
            "references": refs,
        })
    return metrics, rows


def save_checkpoint(path: str, epoch: int, model_name: str, encoder, decoder, optimizer, vocab, args_dict: Dict, best_score: float):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        "epoch": epoch,
        "model_name": model_name,
        "encoder_state_dict": encoder.state_dict(),
        "decoder_state_dict": decoder.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "vocab": vocab.to_dict(),
        "args": args_dict,
        "best_score": best_score,
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }, path)


def load_checkpoint(path: str, device):
    if not os.path.exists(path):
        raise FileNotFoundError(f"checkpoint not found: {path}")
    
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)
