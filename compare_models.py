import argparse
import csv
import json
import os

import matplotlib.pyplot as plt


def parse_args():
    parser = argparse.ArgumentParser(description="Compare baseline and improved image captioning metrics.")
    parser.add_argument("--baseline", type=str, required=True, help="Path to baseline eval/metrics.json")
    parser.add_argument("--improved", type=str, required=True, help="Path to attention/improved eval/metrics.json")
    parser.add_argument("--baseline-name", type=str, default="CNN+LSTM")
    parser.add_argument("--improved-name", type=str, default="CNN+Attention+LSTM")
    parser.add_argument("--output-dir", type=str, default="outputs")
    return parser.parse_args()


def load_metrics(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    args = parse_args()
    baseline = load_metrics(args.baseline)
    improved = load_metrics(args.improved)
    keys = [k for k in baseline.keys() if k in improved]
    os.makedirs(args.output_dir, exist_ok=True)

    csv_path = os.path.join(args.output_dir, "model_comparison.csv")
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", args.baseline_name, args.improved_name, "improvement"])
        for k in keys:
            writer.writerow([k, baseline[k], improved[k], improved[k] - baseline[k]])

    x = list(range(len(keys)))
    width = 0.35
    plt.figure(figsize=(12, 5))
    plt.bar([i - width / 2 for i in x], [baseline[k] for k in keys], width=width, label=args.baseline_name)
    plt.bar([i + width / 2 for i in x], [improved[k] for k in keys], width=width, label=args.improved_name)
    plt.xticks(x, keys, rotation=30, ha="right")
    plt.ylabel("Score")
    plt.title("Baseline vs Improved Model")
    plt.legend()
    plt.tight_layout()
    fig_path = os.path.join(args.output_dir, "model_comparison.png")
    plt.savefig(fig_path, dpi=200)
    plt.close()

    print("Comparison:")
    for k in keys:
        print(f"{k}: {args.baseline_name}={baseline[k]:.4f}, {args.improved_name}={improved[k]:.4f}, diff={improved[k]-baseline[k]:.4f}")
    print(f"Saved: {csv_path}")
    print(f"Saved: {fig_path}")


if __name__ == "__main__":
    main()
