import csv
import json
import os
from typing import Dict, List

import matplotlib.pyplot as plt
from PIL import Image


def save_metrics_json(metrics: Dict[str, float], path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)


def save_predictions_csv(rows: List[Dict], path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "prediction", "reference_1", "reference_2", "reference_3", "reference_4", "reference_5"])
        for row in rows:
            refs = row["references"][:5]
            writer.writerow([row["image"], row["prediction"], *refs, *([""] * (5 - len(refs)))])


def plot_metrics_bar(metrics: Dict[str, float], path: str, title: str = "Evaluation Metrics"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    names = list(metrics.keys())
    values = [metrics[k] for k in names]
    plt.figure(figsize=(10, 5))
    plt.bar(names, values)
    plt.xticks(rotation=30, ha="right")
    plt.ylabel("Score")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def make_caption_grid(image_dir: str, rows: List[Dict], path: str, num_examples: int = 10, title: str = "Caption Examples"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    rows = rows[:num_examples]
    if not rows:
        return
    cols = 2
    grid_rows = (len(rows) + cols - 1) // cols
    fig = plt.figure(figsize=(14, 5 * grid_rows))
    fig.suptitle(title, fontsize=14)
    for idx, row in enumerate(rows):
        ax = fig.add_subplot(grid_rows, cols, idx + 1)
        image_path = os.path.join(image_dir, row["image"])
        img = Image.open(image_path).convert("RGB")
        ax.imshow(img)
        ax.axis("off")
        ref = row["references"][0] if row["references"] else ""
        caption_text = f"Pred: {row['prediction']}\nRef: {ref}"
        ax.set_title(caption_text, fontsize=9, loc="left", wrap=True)
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    plt.savefig(path, dpi=200)
    plt.close()


def save_examples_txt(rows: List[Dict], path: str, num_examples: int = 10):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for i, row in enumerate(rows[:num_examples], start=1):
            f.write(f"[{i}] Image: {row['image']}\n")
            f.write(f"Prediction: {row['prediction']}\n")
            for j, ref in enumerate(row["references"], start=1):
                f.write(f"Reference {j}: {ref}\n")
            f.write("\n")
