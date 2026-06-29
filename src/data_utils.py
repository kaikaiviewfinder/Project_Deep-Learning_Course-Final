import csv
import json
import os
import random
from collections import defaultdict
from typing import Dict, List, Set, Tuple

import torch
from PIL import Image, UnidentifiedImageError
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset
from torchvision import transforms

from .text_utils import Vocabulary


def _is_readable_image(image_path: str) -> bool:
    try:
        with Image.open(image_path) as image:
            image.verify()
        return True
    except (OSError, UnidentifiedImageError):
        return False


def read_caption_file(captions_file: str, image_dir: str, validate_images: bool = True) -> Dict[str, List[str]]:
    """Read captions.txt in CSV format: image,caption."""
    if not os.path.exists(captions_file):
        raise FileNotFoundError(f"captions file not found: {captions_file}")
    if not os.path.isdir(image_dir):
        raise FileNotFoundError(f"image directory not found: {image_dir}")

    captions_by_image = defaultdict(list)
    skipped_missing = 0
    skipped_invalid = []
    invalid_images: Set[str] = set()
    with open(captions_file, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if "image" not in reader.fieldnames or "caption" not in reader.fieldnames:
            raise ValueError("captions.txt must contain columns: image,caption")
        for row in reader:
            image_name = str(row["image"]).strip()
            caption = str(row["caption"]).strip()
            if not image_name or not caption:
                continue
            image_path = os.path.join(image_dir, image_name)
            if not os.path.exists(image_path):
                skipped_missing += 1
                continue
            if image_name in invalid_images:
                continue
            if validate_images and image_name not in captions_by_image and not _is_readable_image(image_path):
                skipped_invalid.append(image_name)
                invalid_images.add(image_name)
                continue
            captions_by_image[image_name].append(caption)

    if not captions_by_image:
        raise RuntimeError("No valid image-caption pairs found. Check image names and paths.")
    if skipped_missing:
        print(f"Warning: skipped {skipped_missing} captions with missing image files.")
    if skipped_invalid:
        preview = ", ".join(skipped_invalid[:10])
        more = "" if len(skipped_invalid) <= 10 else f", ... (+{len(skipped_invalid) - 10} more)"
        print(f"Warning: skipped {len(skipped_invalid)} unreadable image files: {preview}{more}")
    return dict(captions_by_image)


def split_by_image(
    captions_by_image: Dict[str, List[str]],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> Dict[str, List[str]]:
    image_names = list(captions_by_image.keys())
    rng = random.Random(seed)
    rng.shuffle(image_names)

    n = len(image_names)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))
    return {
        "train": image_names[:train_end],
        "val": image_names[train_end:val_end],
        "test": image_names[val_end:],
    }


def save_json(obj, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_train_transform(image_size: int = 224):
    return transforms.Compose([
        transforms.Resize((image_size + 32, image_size + 32)),
        transforms.RandomCrop((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def get_eval_transform(image_size: int = 224):
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


class CaptionTrainDataset(Dataset):
    """Each item is one image-caption pair. One image appears multiple times if it has multiple captions."""

    def __init__(self, image_dir: str, captions_by_image: Dict[str, List[str]], image_names: List[str], vocab: Vocabulary, transform=None):
        self.image_dir = image_dir
        self.vocab = vocab
        self.transform = transform
        self.samples: List[Tuple[str, str]] = []
        for image_name in image_names:
            for caption in captions_by_image[image_name]:
                self.samples.append((image_name, caption))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        image_name, caption = self.samples[idx]
        image_path = os.path.join(self.image_dir, image_name)
        image = Image.open(image_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        caption_ids = torch.tensor(self.vocab.encode(caption), dtype=torch.long)
        return image, caption_ids, image_name


class CaptionEvalDataset(Dataset):
    """Each item is one image. All references are kept for metrics."""

    def __init__(self, image_dir: str, captions_by_image: Dict[str, List[str]], image_names: List[str], transform=None):
        self.image_dir = image_dir
        self.captions_by_image = captions_by_image
        self.image_names = list(image_names)
        self.transform = transform

    def __len__(self):
        return len(self.image_names)

    def __getitem__(self, idx):
        image_name = self.image_names[idx]
        image_path = os.path.join(self.image_dir, image_name)
        image = Image.open(image_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, image_name, self.captions_by_image[image_name]


def train_collate_fn(batch, pad_idx: int):
    images, captions, image_names = zip(*batch)
    images = torch.stack(images, dim=0)
    captions = pad_sequence(captions, batch_first=True, padding_value=pad_idx)
    return images, captions, list(image_names)


def eval_collate_fn(batch):
    images, image_names, references = zip(*batch)
    images = torch.stack(images, dim=0)
    return images, list(image_names), list(references)
