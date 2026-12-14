"""Evaluate models/best.pt on the held-out data/test_session set (run on the Mac).

    python scripts/evaluate.py
    python scripts/evaluate.py --data data/raw   # sanity check on training data

Writes models/confusion_matrix.png and models/misclassified.png.
Test folders for classes the model was not trained on are skipped with a warning.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from sklearn.metrics import classification_report, confusion_matrix  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

import common  # noqa: E402
import config  # noqa: E402


def plot_confusion(cm: np.ndarray, labels: list[str], path: Path) -> None:
    n = len(labels)
    size = max(5, 0.45 * n + 2)
    fig, ax = plt.subplots(figsize=(size, size))
    row_sums = cm.sum(axis=1, keepdims=True)
    norm = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums > 0)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(n), labels, rotation=90)
    ax.set_yticks(range(n), labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix (counts; colour = row fraction)")
    for i in range(n):
        for j in range(n):
            if cm[i, j]:
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=7,
                        color="white" if norm[i, j] > 0.5 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_errors(errors, labels, path: Path, max_errors: int) -> None:
    errors = errors[:max_errors]
    cols = min(6, len(errors))
    rows = math.ceil(len(errors) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(2.6 * cols, 2.9 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (img_path, t, p, conf) in zip(axes.flat, errors):
        with Image.open(img_path) as im:
            img = common.CenterSquareCrop()(im.convert("RGB"))
        ax.imshow(img)
        ax.set_title(f"{labels[t]} -> {labels[p]} ({conf:.2f})", fontsize=8, color="red")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(config.TEST_DIR))
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-errors", type=int, default=36)
    args = ap.parse_args()

    device = common.get_device()
    model, labels, ckpt = common.load_trained_model(device=device)
    print(f"Model: {ckpt['arch']}, {len(labels)} classes, val acc at save {ckpt['val_acc']:.3f}")

    data_dir = Path(args.data)
    if not data_dir.is_dir():
        sys.exit(f"ERROR: {data_dir} not found. Capture a test set with "
                 "`python scripts/capture.py --split test_session`.")
    ds = common.CelestialDataset(data_dir, labels, common.build_val_transform())
    if len(ds) == 0:
        sys.exit(f"ERROR: no test images for the trained classes in {data_dir}.")
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    probs = []
    with torch.no_grad():
        for x, _ in loader:
            probs.append(torch.softmax(model(x.to(device)), 1).cpu().numpy())
    probs = np.concatenate(probs)
    y_pred = probs.argmax(1)
    y_true = np.array(ds.targets)

    acc = (y_pred == y_true).mean()
    print(f"\nTest accuracy: {acc:.3f} ({(y_pred == y_true).sum()}/{len(y_true)})\n")
    idx = list(range(len(labels)))
    print(classification_report(y_true, y_pred, labels=idx, target_names=labels,
                                zero_division=0, digits=3))
    untested = [labels[i] for i in idx if i not in set(y_true)]
    if untested:
        print(f"No test images for: {', '.join(untested)}")

    cm = confusion_matrix(y_true, y_pred, labels=idx)
    cm_path = config.MODELS_DIR / "confusion_matrix.png"
    plot_confusion(cm, labels, cm_path)
    print(f"Saved {cm_path}")

    errors = [(ds.samples[i][0], int(y_true[i]), int(y_pred[i]), float(probs[i, y_pred[i]]))
              for i in np.flatnonzero(y_pred != y_true)]
    errors.sort(key=lambda e: -e[3])  # most confident mistakes first
    err_path = config.MODELS_DIR / "misclassified.png"
    if errors:
        plot_errors(errors, labels, err_path, args.max_errors)
        print(f"Saved {err_path} ({min(len(errors), args.max_errors)} of {len(errors)} errors)")
    else:
        if err_path.exists():
            err_path.unlink()
        print("No misclassified images.")


if __name__ == "__main__":
    main()
