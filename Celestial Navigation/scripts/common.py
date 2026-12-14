"""Shared dataset, transforms, model construction and label I/O.

Key guarantees
--------------
* Class indices come from config.CLASSES order (filtered to classes that have
  images), never from alphabetical folder order.
* Validation / calibration preprocessing is done by `preprocess_rgb`, which is
  a line-for-line twin of `preprocess` in pi/infer.py, so what the network sees
  on the Pi matches what it was validated on.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import Dataset
from torchvision import models, transforms

import config

# python.org builds of Python on macOS ship without root certificates, which
# breaks the download of pretrained weights. Use certifi's bundle if present.
try:
    import certifi
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
except ImportError:
    pass

_MEAN = np.array(config.MEAN, dtype=np.float32)
_STD = np.array(config.STD, dtype=np.float32)


# ======================================================================
# Files and classes
# ======================================================================
def list_images(folder: Path) -> list[Path]:
    folder = Path(folder)
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir()
                  if p.is_file() and p.suffix.lower() in config.IMG_EXTS)


def has_images(split_dir: Path, cls: str) -> bool:
    return len(list_images(Path(split_dir) / cls)) > 0


def get_active_classes(split_dir: Path) -> list[str]:
    """Classes from config.CLASSES that have >=1 image, in master order."""
    return [c for c in config.CLASSES if has_images(split_dir, c)]


def write_labels(path: Path, classes: list[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(classes) + "\n")


def read_labels(path: Path) -> list[str]:
    path = Path(path)
    if not path.exists():
        sys.exit(f"ERROR: {path} not found. Run scripts/train.py first.")
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


# ======================================================================
# Dataset
# ======================================================================
class CelestialDataset(Dataset):
    """(image, index) pairs where index = classes.index(folder name).

    Folders not in `classes` are ignored; folders that are not in
    config.CLASSES at all get a warning (probably a typo).
    """

    def __init__(self, split_dir: Path, classes: list[str], transform=None,
                 verbose: bool = True):
        self.split_dir = Path(split_dir)
        self.classes = list(classes)
        self.transform = transform
        self.samples: list[tuple[Path, int]] = []

        if not self.split_dir.is_dir():
            raise FileNotFoundError(f"{self.split_dir} does not exist")

        for d in sorted(p for p in self.split_dir.iterdir() if p.is_dir()):
            if d.name not in config.CLASSES:
                if verbose:
                    print(f"WARNING: folder '{d.name}' in {self.split_dir} is not in "
                          f"config.CLASSES (typo?) -- ignored.")
                continue
            if d.name not in self.classes:
                if verbose and list_images(d):
                    print(f"WARNING: '{d.name}' has images in {self.split_dir} but the "
                          f"model was not trained on it -- skipped.")
                continue
            idx = self.classes.index(d.name)
            self.samples.extend((p, idx) for p in list_images(d))

        self.targets = [t for _, t in self.samples]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int):
        path, target = self.samples[i]
        with Image.open(path) as im:
            img = im.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, target


# ======================================================================
# Preprocessing
# ======================================================================
def center_square_np(img: np.ndarray) -> np.ndarray:
    """Centre square crop of an HxWxC array (side = min(h, w))."""
    h, w = img.shape[:2]
    s = min(h, w)
    y0, x0 = (h - s) // 2, (w - s) // 2
    return img[y0:y0 + s, x0:x0 + s]


def preprocess_rgb(rgb: np.ndarray) -> np.ndarray:
    """uint8 RGB HxWx3 -> float32 1x3x224x224. Twin of pi/infer.py:preprocess."""
    sq = center_square_np(rgb)
    r = cv2.resize(sq, (config.RESIZE, config.RESIZE), interpolation=cv2.INTER_AREA)
    off = (config.RESIZE - config.IMG_SIZE) // 2
    c = r[off:off + config.IMG_SIZE, off:off + config.IMG_SIZE]
    x = c.astype(np.float32) / 255.0
    x = (x - _MEAN) / _STD
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


class CenterSquareCrop:
    """Deterministic centre square crop for PIL images (no-op on squares)."""

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        s = min(w, h)
        left, top = (w - s) // 2, (h - s) // 2
        return img.crop((left, top, left + s, top + s))

    def __repr__(self) -> str:
        return "CenterSquareCrop()"


class ValTransform:
    """CenterSquareCrop -> Resize(256) -> CenterCrop(224) -> Normalize,
    implemented with the exact same code path the Pi uses."""

    def __call__(self, img: Image.Image) -> torch.Tensor:
        x = preprocess_rgb(np.asarray(img.convert("RGB")))
        return torch.from_numpy(x[0])

    def __repr__(self) -> str:
        return "ValTransform(square->resize256(INTER_AREA)->crop224->normalize)"


def build_train_transform(rotation: float) -> transforms.Compose:
    return transforms.Compose([
        CenterSquareCrop(),
        transforms.RandomRotation(degrees=rotation, fill=config.ROTATION_FILL),
        transforms.RandomResizedCrop(config.IMG_SIZE, scale=(0.75, 1.0), ratio=(0.9, 1.1)),
        # No flips: a mirrored constellation is a different constellation.
        # Tiny hue jitter: colour separates Uranus/Neptune and Mars/Venus.
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.02),
        transforms.RandomApply([transforms.GaussianBlur(3)], p=0.2),
        transforms.ToTensor(),
        transforms.Normalize(config.MEAN, config.STD),
    ])


def build_val_transform() -> ValTransform:
    return ValTransform()


# ======================================================================
# Model
# ======================================================================
def build_model(arch: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    if arch == "mobilenet_v3_large":
        weights = models.MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None
        model = models.mobilenet_v3_large(weights=weights)
    elif arch == "mobilenet_v3_small":
        weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.mobilenet_v3_small(weights=weights)
    else:
        raise ValueError(f"Unknown arch '{arch}'. Choices: {config.ARCHS}")
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    return model


def load_trained_model(checkpoint_path: Path = config.CHECKPOINT_PATH,
                       labels_path: Path = config.LABELS_PATH,
                       device: str = "cpu") -> tuple[nn.Module, list[str], dict]:
    """Rebuild the model from labels.txt + best.pt and verify they agree."""
    labels = read_labels(labels_path)
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        sys.exit(f"ERROR: {checkpoint_path} not found. Run scripts/train.py first.")
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if list(ckpt["classes"]) != labels:
        sys.exit("ERROR: labels.txt does not match the classes stored in best.pt.\n"
                 f"  labels.txt: {labels}\n  best.pt:    {ckpt['classes']}\n"
                 "Re-run scripts/train.py so both are written together.")
    model = build_model(ckpt["arch"], len(labels), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, labels, ckpt


def get_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"
