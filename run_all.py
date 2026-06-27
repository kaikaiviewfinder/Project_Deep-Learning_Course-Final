"""Optional helper: train and evaluate baseline and attention models sequentially.

This script simply calls train/evaluate commands. You can also run the commands
one by one in PyCharm terminal for better control.
"""
import subprocess
import sys


def run(cmd):
    print("\n>>> " + " ".join(cmd))
    subprocess.check_call(cmd)


def main():
    py = sys.executable
    common = ["--epochs", "20", "--batch-size", "64"]

    run([py, "train.py", "--model", "baseline", *common])
    run([py, "evaluate.py", "--checkpoint", "outputs/baseline/best_model.pth", "--model", "baseline"])

    run([py, "train.py", "--model", "attention", *common])
    run([py, "evaluate.py", "--checkpoint", "outputs/attention/best_model.pth", "--model", "attention"])

    run([py, "generate_examples.py", "--checkpoint", "outputs/attention/best_model.pth", "--model", "attention", "--num-examples", "10"])
    run([py, "compare_models.py", "--baseline", "outputs/baseline/eval/metrics.json", "--improved", "outputs/attention/eval/metrics.json"])


if __name__ == "__main__":
    main()
