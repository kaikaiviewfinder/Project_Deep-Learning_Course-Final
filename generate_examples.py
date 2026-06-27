import argparse
import os
import random
from types import SimpleNamespace

from torch.utils.data import DataLoader, Subset

from evaluate import build_model_from_cfg
from src.data_utils import CaptionEvalDataset, eval_collate_fn, get_eval_transform, read_caption_file, split_by_image
from src.engine import evaluate_model, get_device, load_checkpoint
from src.text_utils import Vocabulary
from src.visualize import make_caption_grid, save_examples_txt


def parse_args():
    parser = argparse.ArgumentParser(description="Generate at least 10 image-caption examples.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--model", type=str, default=None, choices=[None, "baseline", "attention"])
    parser.add_argument("--image-dir", type=str, default=None)
    parser.add_argument("--captions-file", type=str, default=None)
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--num-examples", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--max-len", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default=None)
    return parser.parse_args()


def cfg_value(cfg, name, default):
    return getattr(cfg, name, default)


def main():
    args = parse_args()
    device = get_device(args.device)
    checkpoint = load_checkpoint(args.checkpoint, device)
    ckpt_cfg = SimpleNamespace(**checkpoint.get("args", {}))

    model_name = args.model or checkpoint.get("model_name") or cfg_value(ckpt_cfg, "model", "baseline")
    image_dir = args.image_dir or cfg_value(ckpt_cfg, "image_dir", os.path.join("Flickr30k", "Flickr30k-images"))
    captions_file = args.captions_file or cfg_value(ckpt_cfg, "captions_file", os.path.join("Flickr30k", "captions.txt"))
    image_size = cfg_value(ckpt_cfg, "image_size", 224)
    split_seed = cfg_value(ckpt_cfg, "seed", 42)

    vocab = Vocabulary.from_dict(checkpoint["vocab"])
    encoder, decoder = build_model_from_cfg(model_name, ckpt_cfg, len(vocab))
    encoder.load_state_dict(checkpoint["encoder_state_dict"])
    decoder.load_state_dict(checkpoint["decoder_state_dict"])
    encoder.to(device)
    decoder.to(device)

    captions_by_image = read_caption_file(captions_file, image_dir)
    splits = split_by_image(captions_by_image, seed=split_seed)
    image_names = splits[args.split]
    dataset = CaptionEvalDataset(image_dir, captions_by_image, image_names, transform=get_eval_transform(image_size))

    rng = random.Random(args.seed)
    indices = list(range(len(dataset)))
    rng.shuffle(indices)
    indices = indices[:args.num_examples]
    subset = Subset(dataset, indices)
    loader = DataLoader(subset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True, collate_fn=eval_collate_fn)

    _, rows = evaluate_model(model_name, encoder, decoder, loader, vocab, device, max_len=args.max_len, limit=0)

    if args.output_dir is None:
        output_dir = os.path.dirname(args.checkpoint)
    else:
        output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    image_path = os.path.join(output_dir, f"examples_{args.num_examples}.png")
    txt_path = os.path.join(output_dir, f"examples_{args.num_examples}.txt")
    make_caption_grid(image_dir, rows, image_path, num_examples=args.num_examples, title=f"{model_name} {args.num_examples} caption examples")
    save_examples_txt(rows, txt_path, num_examples=args.num_examples)

    for i, row in enumerate(rows, start=1):
        print(f"[{i}] {row['image']}")
        print(f"Prediction: {row['prediction']}")
        print(f"Reference: {row['references'][0] if row['references'] else ''}")
        print()
    print(f"Examples image saved: {image_path}")
    print(f"Examples text saved: {txt_path}")


if __name__ == "__main__":
    main()
