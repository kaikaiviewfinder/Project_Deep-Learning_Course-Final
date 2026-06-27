import argparse
import json
import os
from functools import partial

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.data_utils import (
    CaptionEvalDataset,
    CaptionTrainDataset,
    eval_collate_fn,
    get_eval_transform,
    get_train_transform,
    read_caption_file,
    save_json,
    split_by_image,
    train_collate_fn,
)
from src.engine import (
    evaluate_model,
    get_device,
    save_checkpoint,
    set_seed,
    train_one_epoch,
    validate_loss,
)
from src.models import DecoderAttention, DecoderRNN, EncoderAttention, EncoderCNN
from src.text_utils import Vocabulary
from src.visualize import plot_metrics_bar, save_metrics_json


def str2bool(v):
    if isinstance(v, bool):
        return v
    return str(v).lower() in ("true", "1", "yes", "y")


def parse_args():
    parser = argparse.ArgumentParser(description="Train Flickr30k image captioning models.")
    parser.add_argument("--model", type=str, default="baseline", choices=["baseline", "attention"])
    parser.add_argument("--image-dir", type=str, default=os.path.join("Flickr30k", "Flickr30k-images"))
    parser.add_argument("--captions-file", type=str, default=os.path.join("Flickr30k", "captions.txt"))
    parser.add_argument("--output-dir", type=str, default="outputs")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--min-freq", type=int, default=3)
    parser.add_argument("--embed-size", type=int, default=256)
    parser.add_argument("--hidden-size", type=int, default=512)
    parser.add_argument("--attention-size", type=int, default=512)
    parser.add_argument("--num-layers", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--resnet", type=str, default="resnet50", choices=["resnet18", "resnet34", "resnet50"])
    parser.add_argument("--pretrained", type=str2bool, default=False, help="True requires torchvision weights available locally or internet.")
    parser.add_argument("--fine-tune-encoder", type=str2bool, default=False)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--max-len", type=int, default=30)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--eval-limit", type=int, default=500, help="0 means evaluate all validation images each epoch.")
    return parser.parse_args()


def build_dataloaders(args, vocab=None):
    captions_by_image = read_caption_file(args.captions_file, args.image_dir)
    splits = split_by_image(captions_by_image, seed=args.seed)

    if vocab is None:
        train_captions = []
        for image_name in splits["train"]:
            train_captions.extend(captions_by_image[image_name])
        vocab = Vocabulary(min_freq=args.min_freq)
        vocab.build(train_captions)

    train_dataset = CaptionTrainDataset(
        args.image_dir,
        captions_by_image,
        splits["train"],
        vocab,
        transform=get_train_transform(args.image_size),
    )
    val_train_style_dataset = CaptionTrainDataset(
        args.image_dir,
        captions_by_image,
        splits["val"],
        vocab,
        transform=get_eval_transform(args.image_size),
    )
    val_eval_dataset = CaptionEvalDataset(
        args.image_dir,
        captions_by_image,
        splits["val"],
        transform=get_eval_transform(args.image_size),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=partial(train_collate_fn, pad_idx=vocab.pad_idx),
    )
    val_loss_loader = DataLoader(
        val_train_style_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=partial(train_collate_fn, pad_idx=vocab.pad_idx),
    )
    val_eval_loader = DataLoader(
        val_eval_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=eval_collate_fn,
    )
    return captions_by_image, splits, vocab, train_loader, val_loss_loader, val_eval_loader


def build_model(args, vocab_size: int):
    if args.model == "baseline":
        encoder = EncoderCNN(
            embed_size=args.embed_size,
            resnet_name=args.resnet,
            pretrained=args.pretrained,
            fine_tune=args.fine_tune_encoder,
        )
        decoder = DecoderRNN(
            vocab_size=vocab_size,
            embed_size=args.embed_size,
            hidden_size=args.hidden_size,
            num_layers=args.num_layers,
            dropout=args.dropout,
        )
    else:
        encoder = EncoderAttention(
            attention_dim=args.attention_size,
            resnet_name=args.resnet,
            pretrained=args.pretrained,
            fine_tune=args.fine_tune_encoder,
        )
        decoder = DecoderAttention(
            vocab_size=vocab_size,
            embed_size=args.embed_size,
            encoder_dim=args.attention_size,
            hidden_size=args.hidden_size,
            attention_size=args.attention_size,
            dropout=args.dropout,
        )
    return encoder, decoder


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device(args.device)

    run_dir = os.path.join(args.output_dir, args.model)
    os.makedirs(run_dir, exist_ok=True)

    print(f"Using device: {device}")
    print(f"Model: {args.model}")
    print(f"Image dir: {args.image_dir}")
    print(f"Captions file: {args.captions_file}")

    captions_by_image, splits, vocab, train_loader, val_loss_loader, val_eval_loader = build_dataloaders(args)
    save_json(splits, os.path.join(run_dir, "splits.json"))
    save_json(vocab.to_dict(), os.path.join(run_dir, "vocab.json"))
    with open(os.path.join(run_dir, "train_args.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2)

    print(f"Images: train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])}")
    print(f"Train caption pairs: {len(train_loader.dataset)}")
    print(f"Vocabulary size: {len(vocab)}")

    encoder, decoder = build_model(args, len(vocab))
    encoder.to(device)
    decoder.to(device)

    params = list(filter(lambda p: p.requires_grad, encoder.parameters())) + list(decoder.parameters())
    optimizer = torch.optim.Adam(params, lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.CrossEntropyLoss(ignore_index=vocab.pad_idx)

    best_score = -1.0
    best_epoch = 0
    no_improve = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")
        train_loss = train_one_epoch(args.model, encoder, decoder, train_loader, optimizer, criterion, device, grad_clip=args.grad_clip)
        val_loss = validate_loss(args.model, encoder, decoder, val_loss_loader, criterion, device)
        metrics, _ = evaluate_model(
            args.model,
            encoder,
            decoder,
            val_eval_loader,
            vocab,
            device,
            max_len=args.max_len,
            limit=args.eval_limit,
        )

        # Combine BLEU-4 and CIDEr-lite as model selection score.
        score = metrics.get("BLEU-4", 0.0) + 0.1 * metrics.get("CIDEr-lite", 0.0)
        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "select_score": score,
            **metrics,
        }
        history.append(record)
        with open(os.path.join(run_dir, "history.json"), "w", encoding="utf-8") as f:
            json.dump(history, f, ensure_ascii=False, indent=2)

        print(f"train_loss={train_loss:.4f}, val_loss={val_loss:.4f}, score={score:.4f}")
        metric_text = ", ".join([f"{k}={v:.4f}" for k, v in metrics.items()])
        print(metric_text)

        last_path = os.path.join(run_dir, "last_model.pth")
        save_checkpoint(last_path, epoch, args.model, encoder, decoder, optimizer, vocab, vars(args), best_score)

        if score > best_score:
            best_score = score
            best_epoch = epoch
            no_improve = 0
            best_path = os.path.join(run_dir, "best_model.pth")
            save_checkpoint(best_path, epoch, args.model, encoder, decoder, optimizer, vocab, vars(args), best_score)
            save_metrics_json(metrics, os.path.join(run_dir, "best_val_metrics.json"))
            plot_metrics_bar(metrics, os.path.join(run_dir, "best_val_metrics_bar.png"), title=f"{args.model} validation metrics")
            print(f"Saved best checkpoint: {best_path}")
        else:
            no_improve += 1
            print(f"No improvement: {no_improve}/{args.patience}")

        if no_improve >= args.patience:
            print(f"Early stopping at epoch {epoch}. Best epoch: {best_epoch}, best score: {best_score:.4f}")
            break

    print("\nTraining finished.")
    print(f"Best epoch: {best_epoch}, best score: {best_score:.4f}")
    print(f"Outputs saved in: {run_dir}")


if __name__ == "__main__":
    main()
