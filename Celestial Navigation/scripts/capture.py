"""Webcam data-collection tool (run on the Mac).

    python scripts/capture.py                      # save to data/raw
    python scripts/capture.py --split test_session # held-out test set
    python scripts/capture.py --camera 1 --lock-exposure --lock-wb

Keys (click the preview window first):
    n / p   next / previous class
    SPACE   save one frame
    b       toggle burst mode (--burst-fps, default 15 photos per second)
    q       quit

Saved images are the centre 480x480 square of the frame (the green box),
with no overlay, as JPEG quality 95:
    data/<split>/<class>/<class>_<timestamp>_<counter>.jpg
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

import config



# ----------------------------------------------------------------- camera
def try_set(cap: cv2.VideoCapture, prop: int, value: float, name: str) -> bool:
    accepted = cap.set(prop, value)
    actual = cap.get(prop)
    status = "accepted" if accepted else "IGNORED by driver"
    print(f"  {name} -> {value}: {status} (reads back {actual})")
    return accepted


def apply_camera_locks(cap: cv2.VideoCapture, args) -> None:
    """Best-effort exposure / white-balance locks. macOS usually ignores these."""
    if args.lock_exposure:
        print("Locking exposure:")
        # V4L2 uses 1 = manual; some backends use the legacy 0.25 = manual.
        if not try_set(cap, cv2.CAP_PROP_AUTO_EXPOSURE, 1, "AUTO_EXPOSURE (manual=1)"):
            try_set(cap, cv2.CAP_PROP_AUTO_EXPOSURE, 0.25, "AUTO_EXPOSURE (manual=0.25)")
        if args.exposure is not None:
            try_set(cap, cv2.CAP_PROP_EXPOSURE, args.exposure, "EXPOSURE")
    if args.lock_wb:
        print("Locking white balance:")
        try_set(cap, cv2.CAP_PROP_AUTO_WB, 0, "AUTO_WB")
        if args.wb_temp is not None:
            try_set(cap, cv2.CAP_PROP_WB_TEMPERATURE, args.wb_temp, "WB_TEMPERATURE")


def center_square(frame):
    h, w = frame.shape[:2]
    s = min(h, w)
    y0, x0 = (h - s) // 2, (w - s) // 2
    return frame[y0:y0 + s, x0:x0 + s], (x0, y0, s)


def count_images(folder: Path) -> int:
    if not folder.is_dir():
        return 0
    return sum(1 for p in folder.iterdir() if p.suffix.lower() in config.IMG_EXTS)


# ----------------------------------------------------------------- overlay
def draw_overlay(preview, cls, idx, count, split, burst, box, flash, cam_fps, burst_fps):
    x0, y0, s = box
    color = (0, 0, 255) if flash else (0, 255, 0)
    cv2.rectangle(preview, (x0, y0), (x0 + s - 1, y0 + s - 1), color, 2)
    lines = [
        f"[{idx + 1}/{len(config.CLASSES)}] {cls}   saved: {count}",
        f"split: {split}   burst: {'ON' if burst else 'off'} ({burst_fps:g}/s)   camera: {cam_fps:4.1f} fps",
        "n/p class  SPACE save  b burst  q quit",
    ]
    for i, text in enumerate(lines):
        y = 25 + i * 24
        cv2.putText(preview, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
        cv2.putText(preview, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    if burst:
        cv2.circle(preview, (preview.shape[1] - 20, 20), 8, (0, 0, 255), -1)


# ----------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--split", choices=["raw", "test_session"], default="raw")
    ap.add_argument("--start-class", default=None, help="class to start on, e.g. moon")
    ap.add_argument("--burst-fps", type=float, default=15,
                    help="photos per second in burst mode (limited by the camera's frame rate)")
    ap.add_argument("--lock-exposure", action="store_true")
    ap.add_argument("--exposure", type=float, default=None)
    ap.add_argument("--lock-wb", action="store_true")
    ap.add_argument("--wb-temp", type=float, default=None, help="kelvin, e.g. 4500")
    args = ap.parse_args()

    out_root = config.DATA_DIR / args.split
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        sys.exit(f"ERROR: cannot open camera {args.camera}. On macOS, allow camera "
                 "access for your terminal/VS Code in System Settings > Privacy.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAPTURE_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAPTURE_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, 30)
    apply_camera_locks(cap, args)

    idx = config.CLASSES.index(args.start_class) if args.start_class else 0
    counts = {c: count_images(out_root / c) for c in config.CLASSES}
    burst = False
    burst_interval = 1.0 / max(args.burst_fps, 0.1)
    cam_fps, last_frame_t = 0.0, time.monotonic()
    last_save = 0.0
    flash_until = 0.0
    session_counter = 0
    fails = 0
    window = "capture"
    print(f"Saving to {out_root}. Click the preview window, then use the keys.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                fails += 1
                if fails > 50:
                    sys.exit("ERROR: camera stopped returning frames.")
                time.sleep(0.05)
                continue
            fails = 0
            t = time.monotonic()
            dt, last_frame_t = t - last_frame_t, t
            cam_fps = 0.9 * cam_fps + 0.1 / max(dt, 1e-6) if cam_fps else 1.0 / max(dt, 1e-6)

            square, box = center_square(frame)
            cls = config.CLASSES[idx]
            now = time.monotonic()

            def save():
                nonlocal session_counter, last_save, flash_until
                img = square
                if img.shape[0] != config.SAVE_SIDE:
                    img = cv2.resize(img, (config.SAVE_SIDE, config.SAVE_SIDE),
                                     interpolation=cv2.INTER_AREA)
                folder = out_root / cls
                folder.mkdir(parents=True, exist_ok=True)
                ts = time.strftime("%Y%m%d-%H%M%S") + f"-{int(time.time() * 1000) % 1000:03d}"
                path = folder / f"{cls}_{ts}_{session_counter:05d}.jpg"
                cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                session_counter += 1
                counts[cls] += 1
                last_save = now
                flash_until = now + 0.08

            # small tolerance so a 30 fps camera reliably gives 15/s instead of 10/s
            if burst and now - last_save >= burst_interval * 0.9:
                save()

            preview = frame.copy()  # overlay goes on the copy only
            draw_overlay(preview, cls, idx, counts[cls], args.split, burst, box,
                         flash=now < flash_until, cam_fps=cam_fps, burst_fps=args.burst_fps)
            cv2.imshow(window, preview)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("n"):
                idx = (idx + 1) % len(config.CLASSES)
                burst = False
            elif key == ord("p"):
                idx = (idx - 1) % len(config.CLASSES)
                burst = False
            elif key == ord("b"):
                burst = not burst
            elif key == ord(" "):
                save()
    finally:
        cap.release()
        cv2.destroyAllWindows()

    print("\nImages per class in", out_root)
    for c in config.CLASSES:
        if counts[c]:
            print(f"  {c:12s} {counts[c]}")


if __name__ == "__main__":
    main()
