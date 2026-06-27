import argparse
import os
from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader

from src.data_utils import CaptionEvalDataset, eval_collate_fn, get_eval_transform, read_caption_file, split_by_image
from src.engine import evaluate_model, get_device, load_checkpoint
from src.models import DecoderAttention, DecoderRNN, EncoderAttention, EncoderCNN
from src.text_utils import Vocabulary
from src.visualize import make_caption_grid, plot_metrics_bar, save_examples_txt, save_metrics_json, save_predictions_csv


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a trained image captioning model.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--model", type=str, default=None, choices=[None, "baseline", "attention"])
    parser.add_argument("--image-dir", type=str, default=None)
    parser.add_argument("--captions-file", type=str, default=None)
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--max-len", type=int, default=30)
    parser.add_argument("--limit", type=int, default=0, help="0 means evaluate all images in the selected split.")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--num-examples", type=int, default=10)
    return parser.parse_args()


def _cfg_value(cfg, name, default):
    return getattr(cfg, name, default)


def build_model_from_cfg(model_name, cfg, vocab_size):
    resnet = _cfg_value(cfg, "resnet", "resnet50")
    pretrained = False  # checkpoint already stores weights; do not download pretrained weights during evaluation
    fine_tune = _cfg_value(cfg, "fine_tune_encoder", False)
    embed_size = _cfg_value(cfg, "embed_size", 256)
    hidden_size = _cfg_value(cfg, "hidden_size", 512)
    num_layers = _cfg_value(cfg, "num_layers", 1)
    dropout = _cfg_value(cfg, "dropout", 0.3)
    attention_size = _cfg_value(cfg, "attention_size", 512)

    if model_name == "baseline":
        encoder = EncoderCNN(embed_size=embed_size, resnet_name=resnet, pretrained=pretrained, fine_tune=fine_tune)
        decoder = DecoderRNN(vocab_size=vocab_size, embed_size=embed_size, hidden_size=hidden_size, num_layers=num_layers, dropout=dropout)
    else:
        encoder = EncoderAttention(attention_dim=attention_size, resnet_name=resnet, pretrained=pretrained, fine_tune=fine_tune)
        decoder = DecoderAttention(vocab_size=vocab_size, embed_size=embed_size, encoder_dim=attention_size, hidden_size=hidden_size, attention_size=attention_size, dropout=dropout)
    return encoder, decoder


def main():
    args = parse_args()
    device = get_device(args.device)
    checkpoint = load_checkpoint(args.checkpoint, device)

    ckpt_cfg = SimpleNamespace(**checkpoint.get("args", {}))
    model_name = args.model or checkpoint.get("model_name") or _cfg_value(ckpt_cfg, "model", "baseline")
    image_dir = args.image_dir or _cfg_value(ckpt_cfg, "image_dir", os.path.join("Flickr30k", "Flickr30k-images"))
    captions_file = args.captions_file or _cfg_value(ckpt_cfg, "captions_file", os.path.join("Flickr30k", "captions.txt"))
    batch_size = args.batch_size or _cfg_value(ckpt_cfg, "batch_size", 64)
    image_size = _cfg_value(ckpt_cfg, "image_size", 224)
    seed = _cfg_value(ckpt_cfg, "seed", 42)

    vocab = Vocabulary.from_dict(checkpoint["vocab"])
    encoder, decoder = build_model_from_cfg(model_name, ckpt_cfg, len(vocab))
    encoder.load_state_dict(checkpoint["encoder_state_dict"])
    decoder.load_state_dict(checkpoint["decoder_state_dict"])
    encoder.to(device)
    decoder.to(device)

    captions_by_image = read_caption_file(captions_file, image_dir)
    splits = split_by_image(captions_by_image, seed=seed)
    image_names = splits[args.split]
    eval_dataset = CaptionEvalDataset(image_dir, captions_by_image, image_names, transform=get_eval_transform(image_size))
    eval_loader = DataLoader(eval_dataset, batch_size=batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True, collate_fn=eval_collate_fn)

    if args.output_dir is None:
        ckpt_dir = os.path.dirname(args.checkpoint)
        output_dir = os.path.join(ckpt_dir, "eval")
    else:
        output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    metrics, rows = evaluate_model(model_name, encoder, decoder, eval_loader, vocab, device, max_len=args.max_len, limit=args.limit)

    save_metrics_json(metrics, os.path.join(output_dir, "metrics.json"))
    save_predictions_csv(rows, os.path.join(output_dir, "predictions.csv"))
    plot_metrics_bar(metrics, os.path.join(output_dir, "metrics_bar.png"), title=f"{model_name} {args.split} metrics")
    make_caption_grid(image_dir, rows, os.path.join(output_dir, "caption_examples_grid.png"), num_examples=args.num_examples, title=f"{model_name} caption examples")
    save_examples_txt(rows, os.path.join(output_dir, "caption_examples.txt"), num_examples=args.num_examples)

    print(f"Model: {model_name}")
    print(f"Split: {args.split}, images evaluated: {len(rows)}")
    print("Metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")
    print(f"Evaluation outputs saved in: {output_dir}")


if __name__ == "__main__":
    main()
