"""Train the celestial classifier (run on the Mac).

    python scripts/train.py
    python scripts/train.py --arch mobilenet_v3_small --rotation 30

Trains on whichever classes in config.CLASSES have images in data/raw, in
config.CLASSES order, and writes models/best.pt + models/labels.txt.
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

import common
import config


def stratified_split(targets: list[int], val_frac: float, seed: int):
    rng = random.Random(seed)
    by_class: dict[int, list[int]] = {}
    for i, t in enumerate(targets):
        by_class.setdefault(t, []).append(i)
    train_idx, val_idx = [], []
    for t in sorted(by_class):
        idxs = by_class[t][:]
        rng.shuffle(idxs)
        n_val = max(1, round(len(idxs) * val_frac)) if len(idxs) >= 2 else 0
        val_idx += idxs[:n_val]
        train_idx += idxs[n_val:]
    return train_idx, val_idx


def set_trainable(model: nn.Module, trainable: list[nn.Module]) -> None:
    for p in model.parameters():
        p.requires_grad = False
    for m in trainable:
        for p in m.parameters():
            p.requires_grad = True


def set_train_mode(model: nn.Module, trainable: list[nn.Module]) -> None:
    """Frozen parts stay in eval mode so their BatchNorm statistics don't drift."""
    model.eval()
    for m in trainable:
        m.train()


def run_epoch(model, loader, criterion, device, optimizer=None, trainable=None):
    training = optimizer is not None
    if training:
        set_train_mode(model, trainable)
    else:
        model.eval()
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * y.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            n += y.size(0)
    return total_loss / max(n, 1), correct / max(n, 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(config.RAW_DIR))
    ap.add_argument("--arch", choices=config.ARCHS, default=config.DEFAULT_ARCH)
    ap.add_argument("--epochs-head", type=int, default=5)
    ap.add_argument("--epochs-ft", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--lr-ft", type=float, default=1e-4)
    ap.add_argument("--unfreeze-blocks", type=int, default=4,
                    help="number of final feature blocks to fine-tune in stage 2")
    ap.add_argument("--rotation", type=float, default=180,
                    help="max random rotation in degrees (180 = any angle; 30 = cards held upright)")
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-pretrained", action="store_true",
                    help="random init (offline testing only; much worse accuracy)")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    data_dir = Path(args.data)
    active = common.get_active_classes(data_dir)
    if len(active) < 2:
        sys.exit(f"ERROR: need images for at least 2 classes in {data_dir} "
                 f"(found: {active or 'none'}). Collect data with scripts/capture.py.")

    train_full = common.CelestialDataset(data_dir, active,
                                         common.build_train_transform(args.rotation))
    val_full = common.CelestialDataset(data_dir, active, common.build_val_transform(),
                                       verbose=False)
    counts = Counter(train_full.targets)
    print(f"Active classes ({len(active)}/{len(config.CLASSES)}), {len(train_full)} images:")
    for i, c in enumerate(active):
        flag = "   <- fewer than 50, collect more" if counts[i] < 50 else ""
        print(f"  {i:2d} {c:12s} {counts[i]:5d}{flag}")
    missing = [c for c in config.CLASSES if c not in active]
    if missing:
        print(f"Not yet collected: {', '.join(missing)}")

    train_idx, val_idx = stratified_split(train_full.targets, args.val_frac, args.seed)
    if not val_idx:
        sys.exit("ERROR: validation split is empty -- need at least 2 images per class.")
    train_ds, val_ds = Subset(train_full, train_idx), Subset(val_full, val_idx)

    device = common.get_device()
    pin = device == "cuda"
    loader_kw = dict(batch_size=args.batch_size, num_workers=args.num_workers,
                     pin_memory=pin, persistent_workers=args.num_workers > 0)
    train_loader = DataLoader(train_ds, shuffle=True, drop_last=len(train_ds) > args.batch_size,
                              **loader_kw)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kw)
    print(f"Train {len(train_ds)} / val {len(val_ds)} images, device={device}, "
          f"arch={args.arch}, rotation=±{args.rotation:g}°")

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    common.write_labels(config.LABELS_PATH, active)

    model = common.build_model(args.arch, len(active), pretrained=not args.no_pretrained)
    model.to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    best = {"acc": -1.0, "loss": float("inf")}

    def maybe_save(epoch_label, val_loss, val_acc):
        if val_acc > best["acc"] or (val_acc == best["acc"] and val_loss < best["loss"]):
            best.update(acc=val_acc, loss=val_loss)
            torch.save({
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "classes": active,
                "img_size": config.IMG_SIZE,
                "arch": args.arch,
                "val_acc": val_acc,
                "epoch": epoch_label,
            }, config.CHECKPOINT_PATH)
            return "  * saved"
        return ""

    def log(stage, ep, total, tr, va, t0, note):
        print(f"[{stage} {ep:2d}/{total}] train loss {tr[0]:.3f} acc {tr[1]:.3f} | "
              f"val loss {va[0]:.3f} acc {va[1]:.3f} | {time.time() - t0:5.1f}s{note}")

    # ---- Stage 1: train the classifier head only
    head = [model.classifier]
    set_trainable(model, head)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr_head)
    for ep in range(1, args.epochs_head + 1):
        t0 = time.time()
        tr = run_epoch(model, train_loader, criterion, device, opt, head)
        va = run_epoch(model, val_loader, criterion, device)
        log("head", ep, args.epochs_head, tr, va, t0, maybe_save(f"head-{ep}", *va))

    # ---- Stage 2: fine-tune the last feature blocks + head
    tuned = [model.features[-args.unfreeze_blocks:], model.classifier]
    set_trainable(model, tuned)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr_ft)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs_ft, 1))
    for ep in range(1, args.epochs_ft + 1):
        t0 = time.time()
        tr = run_epoch(model, train_loader, criterion, device, opt, tuned)
        va = run_epoch(model, val_loader, criterion, device)
        sched.step()
        log("fine", ep, args.epochs_ft, tr, va, t0, maybe_save(f"fine-{ep}", *va))

    print(f"\nBest val accuracy {best['acc']:.3f}. Saved {config.CHECKPOINT_PATH} "
          f"and {config.LABELS_PATH}.")
    print("Next: python scripts/evaluate.py")


if __name__ == "__main__":
    main()
