#!/usr/bin/env python3
"""Live celestial-object recognition on the Raspberry Pi 4.

    python infer.py                          # window with overlay (needs a desktop)
    python infer.py --headless               # terminal only (SSH / systemd)
    python infer.py --headless --save-misses --model model_int8.onnx
    python infer.py --headless --only planets   # report only Sun, Moon, planets, none

Keys: 's' save the current frame to misses/ (with --save-misses), 'q' quit.
In --headless mode the keys are read from the terminal.

Needs only onnxruntime, opencv and numpy -- no PyTorch.
"""
from __future__ import annotations

import argparse
import collections
import os
import select
import signal
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

try:
    import termios
    import tty
except ImportError:  # non-POSIX
    termios = tty = None

# ---------------------------------------------------------------------------
# MUST MATCH scripts/config.py and scripts/common.py:preprocess_rgb
IMG_SIZE = 224
RESIZE = 256
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)  # RGB
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
SAVE_SIDE = 480
CAPTURE_WIDTH, CAPTURE_HEIGHT = 640, 480
# ---------------------------------------------------------------------------

HERE = Path(__file__).resolve().parent

# Presets for --only
PRESETS = {
    "planets": ["moon", "sun", "mercury", "venus", "mars", "jupiter", "saturn",
                "uranus", "neptune", "none"],
}


# ======================================================================
# Preprocessing and decision
# ======================================================================
def center_square(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    s = min(h, w)
    y0, x0 = (h - s) // 2, (w - s) // 2
    return img[y0:y0 + s, x0:x0 + s]


def preprocess(frame_bgr: np.ndarray) -> np.ndarray:
    """BGR frame -> (1,3,224,224) float32, identical to the training val transform."""
    sq = center_square(frame_bgr)
    r = cv2.resize(sq, (RESIZE, RESIZE), interpolation=cv2.INTER_AREA)
    off = (RESIZE - IMG_SIZE) // 2
    c = r[off:off + IMG_SIZE, off:off + IMG_SIZE]
    rgb = cv2.cvtColor(c, cv2.COLOR_BGR2RGB)
    x = rgb.astype(np.float32) / 255.0
    x = (x - MEAN) / STD
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


def softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max())
    return e / e.sum()


def decide_label(avg_probs: np.ndarray, labels: list[str], threshold: float,
                 allowed: set[str] | None = None):
    """Return (stable_label, confidence, top_class).

    stable_label is the top class if its time-averaged probability is at least
    `threshold`, otherwise "unknown". If `allowed` is given and the top class is
    not in it (e.g. a constellation when only planets are wanted), the answer is
    also "unknown": probabilities are NOT renormalised, so an ignored object is
    never forced into an allowed label. Call this from other code (serial,
    MQTT...) to get a debounced answer.
    """
    i = int(np.argmax(avg_probs))
    conf = float(avg_probs[i])
    top = labels[i]
    if allowed is not None and top not in allowed:
        return "unknown", conf, top
    return (top if conf >= threshold else "unknown"), conf, top


def on_label_change(label: str, conf: float) -> None:
    """Hook called whenever the stable label changes. Replace the print with
    serial / MQTT / GPIO output for the rest of your system."""
    print(f"[{time.strftime('%H:%M:%S')}] DETECTED: {label} ({conf:.2f})", flush=True)


# ======================================================================
# Resources
# ======================================================================
def rss_mb() -> float | None:
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024
    except OSError:
        pass
    return None


def apply_limits(max_mem_mb: int, nice: int) -> None:
    if max_mem_mb > 0:
        try:
            import resource
            limit = max_mem_mb * 1024 * 1024
            resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
            print(f"Memory cap: {max_mem_mb} MB (RLIMIT_AS)")
        except (ImportError, ValueError, OSError) as e:
            print(f"Memory cap not applied on this OS ({e}); rely on systemd MemoryMax.")
    if nice:
        try:
            os.nice(nice)
            print(f"Process niceness +{nice}")
        except OSError as e:
            print(f"Could not change niceness: {e}")


# ======================================================================
# Camera
# ======================================================================
def try_set(cap, prop, value, name) -> bool:
    accepted = cap.set(prop, value)
    print(f"  {name} -> {value}: {'accepted' if accepted else 'IGNORED'} "
          f"(reads back {cap.get(prop)})")
    return accepted


def open_camera(args) -> cv2.VideoCapture:
    backend = cv2.CAP_V4L2 if sys.platform.startswith("linux") else cv2.CAP_ANY
    cap = cv2.VideoCapture(args.camera, backend)
    if not cap.isOpened():
        sys.exit(f"ERROR: cannot open camera {args.camera}. Check `v4l2-ctl --list-devices` "
                 "and that your user is in the 'video' group.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAPTURE_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAPTURE_HEIGHT)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if args.lock_exposure:
        print("Locking exposure:")
        if not try_set(cap, cv2.CAP_PROP_AUTO_EXPOSURE, 1, "AUTO_EXPOSURE (manual=1)"):
            try_set(cap, cv2.CAP_PROP_AUTO_EXPOSURE, 0.25, "AUTO_EXPOSURE (manual=0.25)")
        if args.exposure is not None:
            try_set(cap, cv2.CAP_PROP_EXPOSURE, args.exposure, "EXPOSURE")
    if args.lock_wb:
        print("Locking white balance:")
        try_set(cap, cv2.CAP_PROP_AUTO_WB, 0, "AUTO_WB")
        if args.wb_temp is not None:
            try_set(cap, cv2.CAP_PROP_WB_TEMPERATURE, args.wb_temp, "WB_TEMPERATURE")
    return cap


# ======================================================================
# Terminal keys for headless mode
# ======================================================================
class TerminalKeys:
    """Non-blocking single-key reads from a terminal (select + termios)."""

    def __init__(self):
        self.enabled = termios is not None and sys.stdin.isatty()
        self.fd = sys.stdin.fileno() if self.enabled else None
        self.old = None

    def __enter__(self):
        if self.enabled:
            self.old = termios.tcgetattr(self.fd)
            tty.setcbreak(self.fd)
        return self

    def read_key(self) -> str | None:
        if not self.enabled:
            return None
        r, _, _ = select.select([sys.stdin], [], [], 0)
        if r:
            return os.read(self.fd, 1).decode(errors="ignore")
        return None

    def __exit__(self, *exc):
        if self.old is not None:
            termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old)
        return False


# ======================================================================
# Main loop
# ======================================================================
def resolve(path_arg: str | None, name: str) -> Path:
    if path_arg:
        return Path(path_arg)
    for candidate in (HERE / name, HERE.parent / "models" / name):
        if candidate.exists():
            return candidate
    return HERE / name


def save_frame(frame, misses_dir: Path, top: str, conf: float, tag: str) -> Path:
    sq = center_square(frame)
    if sq.shape[0] != SAVE_SIDE:
        sq = cv2.resize(sq, (SAVE_SIDE, SAVE_SIDE), interpolation=cv2.INTER_AREA)
    misses_dir.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d-%H%M%S") + f"-{int(time.time() * 1000) % 1000:03d}"
    path = misses_dir / f"{ts}_{top}_{conf:.2f}_{tag}.jpg"
    cv2.imwrite(str(path), sq, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return path


def draw_overlay(frame, label, conf, fps):
    h, w = frame.shape[:2]
    s = min(h, w)
    x0, y0 = (w - s) // 2, (h - s) // 2
    cv2.rectangle(frame, (x0, y0), (x0 + s - 1, y0 + s - 1), (0, 255, 0), 1)
    color = (0, 200, 0) if label != "unknown" else (0, 165, 255)
    text = f"{label} {conf:.2f}"
    cv2.putText(frame, text, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5)
    cv2.putText(frame, text, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
    cv2.putText(frame, f"{fps:4.1f} fps", (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (255, 255, 255), 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=None, help="default: model.onnx next to this script")
    ap.add_argument("--labels", default=None, help="default: labels.txt next to this script")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--threshold", type=float, default=0.55)
    ap.add_argument("--smooth", type=int, default=8, help="frames to average")
    ap.add_argument("--threads", type=int, default=2, help="onnxruntime intra-op threads")
    ap.add_argument("--max-fps", type=float, default=10, help="0 = unlimited")
    ap.add_argument("--nice", type=int, default=10)
    ap.add_argument("--max-mem-mb", type=int, default=4096, help="0 = no cap")
    ap.add_argument("--only", default=None,
                    help="report only these classes: 'planets' or a comma list, e.g. moon,mars,none")
    ap.add_argument("--mirror", action="store_true",
                    help="flip the camera image left-right (if text on the cards reads differently than on the Mac)")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--save-misses", action="store_true")
    ap.add_argument("--misses-dir", default="misses")
    ap.add_argument("--auto-save-low", type=float, default=0.35,
                    help="auto-save frames with auto_save_low <= conf < threshold")
    ap.add_argument("--auto-save-cooldown", type=float, default=2.0, help="seconds")
    ap.add_argument("--lock-exposure", action="store_true")
    ap.add_argument("--exposure", type=float, default=None)
    ap.add_argument("--lock-wb", action="store_true")
    ap.add_argument("--wb-temp", type=float, default=None)
    args = ap.parse_args()

    model_path, labels_path = resolve(args.model, "model.onnx"), resolve(args.labels, "labels.txt")
    for p in (model_path, labels_path):
        if not p.exists():
            sys.exit(f"ERROR: {p} not found.")
    labels = [l.strip() for l in labels_path.read_text().splitlines() if l.strip()]

    allowed = None
    if args.only:
        allowed = set(PRESETS.get(args.only, [c.strip() for c in args.only.split(",") if c.strip()]))
        unknown_names = allowed - set(labels)
        if unknown_names:
            sys.exit(f"ERROR: --only names not in {labels_path.name}: {sorted(unknown_names)}")
        print(f"Reporting only: {', '.join(l for l in labels if l in allowed)} "
              f"(anything else -> unknown)")

    apply_limits(args.max_mem_mb, args.nice)

    so = ort.SessionOptions()
    so.intra_op_num_threads = args.threads
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.enable_cpu_mem_arena = False
    so.enable_mem_pattern = False
    so.log_severity_level = 3
    try:
        sess = ort.InferenceSession(str(model_path), sess_options=so,
                                    providers=["CPUExecutionProvider"])
    except (MemoryError, Exception) as e:
        hint = (f" If this is a memory error, raise --max-mem-mb (now {args.max_mem_mb})"
                " or pass --max-mem-mb 0.") if args.max_mem_mb else ""
        sys.exit(f"ERROR: could not load {model_path}: {e}.{hint}")
    input_name = sess.get_inputs()[0].name
    n_out = sess.get_outputs()[0].shape[-1]
    if isinstance(n_out, int) and n_out != len(labels):
        sys.exit(f"ERROR: model has {n_out} outputs but {labels_path} has {len(labels)} labels.")

    print(f"Model {model_path.name}: {len(labels)} classes, threads={args.threads}, "
          f"threshold={args.threshold}, smooth={args.smooth}, max_fps={args.max_fps}")
    rss = rss_mb()
    if rss is not None:
        print(f"Memory (RSS) after load: {rss:.0f} MB")

    # SIGTERM (systemd stop) -> normal exit so cleanup runs.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))

    cap = open_camera(args)
    misses_dir = Path(args.misses_dir)
    history = collections.deque(maxlen=max(1, args.smooth))
    frame_interval = 1.0 / args.max_fps if args.max_fps > 0 else 0.0
    window = "celestial"
    stable = None
    fps, last_t = 0.0, time.monotonic()
    last_print = last_mem = last_auto = 0.0
    fails = 0

    with TerminalKeys() as keys:
        if args.headless:
            print("Headless: press 's' to save a frame, 'q' to quit."
                  if keys.enabled else "Headless without a terminal: key input disabled "
                  "(stop with Ctrl+C or systemctl stop).")
        try:
            while True:
                t0 = time.monotonic()
                ok, frame = cap.read()
                if not ok:
                    fails += 1
                    if fails > 50:
                        sys.exit("ERROR: camera stopped returning frames.")
                    time.sleep(0.1)
                    continue
                fails = 0
                if args.mirror:
                    frame = cv2.flip(frame, 1)

                logits = sess.run(None, {input_name: preprocess(frame)})[0][0]
                history.append(softmax(logits))
                avg = np.mean(history, axis=0)
                label, conf, top = decide_label(avg, labels, args.threshold, allowed)
                if label != stable:
                    stable = label
                    on_label_change(label, conf)

                now = time.monotonic()
                dt, last_t = now - last_t, now
                fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps else 1.0 / max(dt, 1e-6)

                if (args.save_misses and args.auto_save_low <= conf < args.threshold
                        and now - last_auto >= args.auto_save_cooldown):
                    last_auto = now
                    print(f"auto-saved {save_frame(frame, misses_dir, top, conf, 'auto')}")

                if args.headless:
                    key = keys.read_key()
                    if now - last_print >= 1.0:
                        last_print = now
                        print(f"{label:12s} conf {conf:.2f} (top: {top})  {fps:4.1f} fps",
                              flush=True)
                else:
                    draw_overlay(frame, label, conf, fps)
                    try:
                        cv2.imshow(window, frame)
                    except cv2.error:
                        sys.exit("ERROR: no display support (opencv-python-headless or no "
                                 "desktop). Run with --headless.")
                    k = cv2.waitKey(1) & 0xFF
                    key = chr(k) if k != 255 else None

                if key == "q":
                    break
                if key == "s":
                    if args.save_misses:
                        print(f"saved {save_frame(frame, misses_dir, top, conf, 'manual')}")
                    else:
                        print("Start with --save-misses to enable saving.")

                if now - last_mem >= 30:
                    last_mem = now
                    rss = rss_mb()
                    if rss is not None:
                        print(f"Memory (RSS): {rss:.0f} MB", flush=True)

                if frame_interval:
                    remaining = frame_interval - (time.monotonic() - t0)
                    if remaining > 0:
                        time.sleep(remaining)
        except KeyboardInterrupt:
            pass
        finally:
            cap.release()
            if not args.headless:
                cv2.destroyAllWindows()
    print("Stopped.")


if __name__ == "__main__":
    main()
