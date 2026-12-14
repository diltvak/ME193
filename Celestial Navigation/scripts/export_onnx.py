"""Export models/best.pt to ONNX for the Raspberry Pi (run on the Mac).

    python scripts/export_onnx.py              # -> models/model.onnx (fp32)
    python scripts/export_onnx.py --quantize   # + models/model_int8.onnx

The fp32 export is checked against PyTorch on real images. With --quantize,
int8 static quantization is calibrated on preprocessed images from data/raw,
the final classifier layer is kept in fp32, and fp32 vs int8 accuracy and
latency are reported. (Latency here is the Mac's; benchmark on the Pi too.)
"""
from __future__ import annotations

import argparse
import random
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

import common
import config

OPSET = 17


# ----------------------------------------------------------------- helpers
def sample_paths(split_dir: Path, labels: list[str], n: int, seed: int = 0) -> list[Path]:
    """Up to n image paths spread evenly across the given classes."""
    rng = random.Random(seed)
    per_class = {c: common.list_images(split_dir / c) for c in labels}
    for paths in per_class.values():
        rng.shuffle(paths)
    out, i = [], 0
    while len(out) < n and any(i < len(p) for p in per_class.values()):
        for paths in per_class.values():
            if i < len(paths) and len(out) < n:
                out.append(paths[i])
        i += 1
    return out


def load_input(path: Path) -> np.ndarray:
    from PIL import Image
    with Image.open(path) as im:
        return common.preprocess_rgb(np.asarray(im.convert("RGB")))  # (1,3,224,224) float32


def make_session(path: Path) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.log_severity_level = 3
    return ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])


def export(model: torch.nn.Module, path: Path) -> None:
    dummy = torch.randn(1, 3, config.IMG_SIZE, config.IMG_SIZE)
    kw = dict(input_names=["input"], output_names=["logits"], opset_version=OPSET)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            torch.onnx.export(model, (dummy,), str(path), dynamo=False, **kw)
        except Exception as e:  # TorchScript exporter unavailable -> dynamo exporter
            print(f"(legacy exporter unavailable: {type(e).__name__}; using dynamo exporter)")
            torch.onnx.export(model, (dummy,), str(path), dynamo=True,
                              external_data=False, **kw)
    m = onnx.load(str(path))
    onnx.checker.check_model(m)
    ins = [(i.name, [d.dim_value for d in i.type.tensor_type.shape.dim]) for i in m.graph.input]
    outs = [o.name for o in m.graph.output]
    print(f"Exported {path} ({path.stat().st_size / 1e6:.1f} MB) inputs={ins} outputs={outs}")


def verify(model, onnx_path: Path, paths: list[Path]) -> None:
    sess = make_session(onnx_path)
    worst = 0.0
    for p in paths:
        x = load_input(p)
        with torch.no_grad():
            ref = model(torch.from_numpy(x)).numpy()
        out = sess.run(["logits"], {"input": x})[0]
        worst = max(worst, float(np.abs(ref - out).max()))
    print(f"PyTorch vs ONNX on {len(paths)} images: max |diff| = {worst:.2e}")
    assert worst < 1e-3, "ONNX output does not match PyTorch!"


def accuracy_and_latency(onnx_path: Path, items: list[tuple[np.ndarray, int]],
                         runs: int = 50) -> tuple[float, float]:
    sess = make_session(onnx_path)
    correct = sum(int(sess.run(["logits"], {"input": x})[0].argmax() == y) for x, y in items)
    x = items[0][0]
    for _ in range(5):
        sess.run(["logits"], {"input": x})
    t0 = time.perf_counter()
    for _ in range(runs):
        sess.run(["logits"], {"input": x})
    return correct / len(items), (time.perf_counter() - t0) / runs * 1000


# ----------------------------------------------------------------- quantization
class CalibrationReader:
    """Feeds {"input": (1,3,224,224) float32} produced by the exact val transform."""

    def __init__(self, paths: list[Path]):
        self.paths = paths
        self.i = 0

    def get_next(self):
        if self.i >= len(self.paths):
            return None
        x = load_input(self.paths[self.i])
        self.i += 1
        return {"input": x}

    def rewind(self):
        self.i = 0


def nodes_to_keep_fp32(model_path: Path, extra_op_types: list[str]) -> list[str]:
    """Final Linear layer (Gemm, or MatMul + bias Add) plus any extra op types."""
    graph = onnx.load(str(model_path)).graph
    linear = [n for n in graph.node if n.op_type in ("Gemm", "MatMul")]
    exclude = []
    if linear:
        last = linear[-1]
        exclude.append(last.name)
        if last.op_type == "MatMul":  # bias add that consumes the MatMul output
            exclude += [n.name for n in graph.node
                        if n.op_type == "Add" and last.output[0] in n.input]
    exclude += [n.name for n in graph.node if n.op_type in extra_op_types]
    if any(not name for name in exclude):
        print("WARNING: some nodes to exclude have no name; they may be quantized.")
    return [name for name in exclude if name]


def quantize(fp32_path: Path, int8_path: Path, calib_paths: list[Path],
             extra_op_types: list[str]) -> None:
    from onnxruntime.quantization import (QuantFormat, QuantType, quant_pre_process,
                                          quantize_static)
    pre_path = fp32_path.with_name("model_preprocessed.onnx")
    quant_pre_process(str(fp32_path), str(pre_path))
    exclude = nodes_to_keep_fp32(pre_path, extra_op_types)
    print(f"Keeping in fp32: {exclude}")
    quantize_static(
        model_input=str(pre_path),
        model_output=str(int8_path),
        calibration_data_reader=CalibrationReader(calib_paths),
        quant_format=QuantFormat.QDQ,
        per_channel=True,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        nodes_to_exclude=exclude,
    )
    pre_path.unlink(missing_ok=True)
    print(f"Wrote {int8_path} ({int8_path.stat().st_size / 1e6:.1f} MB), "
          f"calibrated on {len(calib_paths)} images")


# ----------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quantize", action="store_true", help="also write model_int8.onnx")
    ap.add_argument("--data", default=str(config.RAW_DIR), help="calibration/verify images")
    ap.add_argument("--test-data", default=str(config.TEST_DIR), help="fp32 vs int8 comparison")
    ap.add_argument("--calib-images", type=int, default=100)
    ap.add_argument("--exclude-op-types", nargs="*", default=[],
                    help="extra op types to keep in fp32, e.g. HardSwish")
    args = ap.parse_args()

    model, labels, ckpt = common.load_trained_model(device="cpu")
    print(f"Loaded {ckpt['arch']} with {len(labels)} classes: {labels}")

    raw_dir, test_dir = Path(args.data), Path(args.test_data)
    export(model, config.ONNX_PATH)
    verify_paths = sample_paths(raw_dir, labels, 10)
    if not verify_paths:
        sys.exit(f"ERROR: no images in {raw_dir} to verify the export with.")
    verify(model, config.ONNX_PATH, verify_paths)

    if not args.quantize:
        print("\nCopy models/model.onnx and models/labels.txt to the Pi.")
        return

    calib = sample_paths(raw_dir, labels, args.calib_images, seed=1)
    quantize(config.ONNX_PATH, config.ONNX_INT8_PATH, calib, args.exclude_op_types)

    # Compare fp32 vs int8 on the held-out test set (fallback: a raw sample).
    eval_paths, source = [], str(test_dir)
    for i, c in enumerate(labels):
        eval_paths += [(p, i) for p in common.list_images(test_dir / c)]
    if not eval_paths:
        source = f"{raw_dir} sample (no test images yet -- optimistic)"
        eval_paths = [(p, labels.index(p.parent.name))
                      for p in sample_paths(raw_dir, labels, 300, seed=2)]
    items = [(load_input(p), y) for p, y in eval_paths]
    print(f"\nComparison on {len(items)} images from {source}:")
    for name, path in (("fp32", config.ONNX_PATH), ("int8", config.ONNX_INT8_PATH)):
        acc, ms = accuracy_and_latency(path, items)
        size = path.stat().st_size / 1e6
        print(f"  {name}: accuracy {acc:.3f}  latency {ms:6.2f} ms (this machine)  size {size:.1f} MB")
    print("Benchmark both on the Pi (README step 9) before choosing one.")


if __name__ == "__main__":
    main()
