# Celestial Navigation: recognizing planets and constellations

A USB webcam recognizes 22 celestial objects (painted 3D-printed planets and printed constellation cards), plus a "none" class. You train the model on the Mac and run it on a Raspberry Pi 4.

**Classes:** orion, delphinus, cygnus, aquarius, capricornus, pisces, aries, taurus, gemini, cancer, leo, virgo, libra, moon, sun, mercury, venus, mars, jupiter, saturn, uranus, neptune, none

**Pipeline:** `capture.py` → `train.py` → `evaluate.py` → `export_onnx.py` → copy to the Pi → `pi/infer.py`

| File | Runs on | Purpose |
|---|---|---|
| `scripts/config.py` | Mac | Single source of truth: class order, image sizes, normalization, paths |
| `scripts/common.py` | Mac | Dataset, transforms, model builder, labels I/O |
| `scripts/capture.py` | Mac | Collect webcam photos |
| `scripts/train.py` | Mac | Transfer learning with MobileNetV3 → `models/best.pt`, `models/labels.txt` |
| `scripts/evaluate.py` | Mac | Test-set accuracy, confusion matrix, grid of mistakes |
| `scripts/export_onnx.py` | Mac | `models/model.onnx` (+ optional `model_int8.onnx`) |
| `pi/infer.py` | Pi | Live recognition |
| `pi/celestial.service` | Pi | Optional systemd service with memory and CPU limits |

**Start small.** First run the whole pipeline with only 3 classes (for example moon, mars, none), then collect the rest. Every script trains on and reads only the classes that have photos, so nothing needs to change as you add classes.

---

## 1. Mac setup
```bash
cd "Celestial Navigation"
python3 -m venv .venv            # skip if .venv already exists
source .venv/bin/activate
pip install -r requirements-mac.txt
```
Give your terminal or VS Code camera access in **System Settings → Privacy & Security → Camera**.

## 2. Collect photos
```bash
python scripts/capture.py                        # training photos  -> data/raw/<class>/
python scripts/capture.py --split test_session   # held-out test set -> data/test_session/<class>/
python scripts/capture.py --start-class moon --camera 1
```
Keys (click the preview window first): `n`/`p` change class, `SPACE` saves one photo, `b` turns burst on or off (15 photos per second; change with `--burst-fps`), `q` quits. The overlay shows the camera's real frame rate. Burst mode can't save faster than the camera delivers frames, and in dim light many webcams slow down to about 15 fps or less. Only the area inside the green square is saved, as a 480×480 image. The Pi sees exactly the same square.

**Guidelines (these matter more than any training setting):**
- **About 200–300 photos per class, and 300+ for `none`.** Capture **about 30 per class in `test_session`** on a *different day or in different lighting*. Never train on the test session.
- **Vary everything, for every class:** distance, angle, rotation, position inside the square, held in your hand vs. on a stand, and especially the **background**. If one class is always photographed against the same backdrop, the model learns the backdrop instead of the object.
- **`none` must include:** empty backgrounds, your empty hands, unrelated objects (your Earth and ISS prints are good examples), and target objects that are only partly visible or mostly out of frame.
- **Classes that are easy to confuse need extra photos:** Mercury vs. Moon, Uranus vs. Neptune, Venus vs. Mars vs. Sun, and constellations with similar patterns.
- **Lighting and finish:** use consistent, diffuse light. Use **matte** paint or a matte clear coat on the 3D prints and matte paper for the cards. Glare on the flat low-poly faces changes from one angle to the next and confuses the model.
- **Camera locks:** `--lock-exposure [--exposure N]` and `--lock-wb [--wb-temp K]` try to stop the camera from adjusting automatically. The script prints whether the driver accepted each setting. macOS often ignores them; Linux/V4L2 (the Pi) usually doesn't. If you lock them on the Pi, use similar lighting when you collect photos.
- **Rotation policy:** by default, training rotates photos randomly by **up to ±180°**, so cards can be held at any angle. If you will always hold cards upright, train with `--rotation 30` for slightly better accuracy. Then **hold every card upright**, both when collecting photos and on the Pi.
- No mirrored photos are ever used: a mirrored constellation is a different constellation.

## 3. Train
```bash
python scripts/train.py                              # MobileNetV3-Large, 5 + 15 epochs
python scripts/train.py --arch mobilenet_v3_small    # smaller and faster, slightly less accurate
python scripts/train.py --rotation 30                # cards always held upright
```
- Trains on the classes in `config.CLASSES` that have photos, keeping that order. Writes `models/labels.txt` and `models/best.pt`, and saves `best.pt` each time validation accuracy improves.
- **Stage 1** trains only the new final layer. **Stage 2** also fine-tunes the last 4 blocks of the network. Training uses the Apple GPU (MPS) when available.
- Augmentation (random changes applied fresh each epoch, so no extra files are saved):
  1. Rotation
  2. Zoom/crop to between 75% and 100% of the square
  3. Brightness, contrast and saturation changes, with almost no hue shift (color is what separates Uranus from Neptune)
  4. Occasional blur
- `--num-workers 0` is the default and is best for small datasets on macOS.
- The first run downloads the ImageNet-pretrained weights (about 20 MB).

## 4. Evaluate
```bash
python scripts/evaluate.py
```
Prints the test accuracy and the precision and recall for each class. Saves `models/confusion_matrix.png` and `models/misclassified.png`, which shows the mistakes the model was most confident about. **Goal: at least 95%.** If two classes get confused, photograph more of those two, varying conditions, and retrain.

## 5. Export
```bash
python scripts/export_onnx.py              # models/model.onnx (~16 MB), checked against PyTorch
python scripts/export_onnx.py --quantize   # also models/model_int8.onnx (~5 MB)
```
`--quantize` converts the model to 8-bit integers. It calibrates with 100 preprocessed photos, keeps the final classifier layer at full precision, and prints accuracy and speed for both versions (speed measured on the Mac). `--exclude-op-types HardSwish` keeps more layers at full precision if the 8-bit model loses accuracy.

## 6. Pi setup (Raspberry Pi OS 64-bit, Bookworm)
```bash
sudo apt update && sudo apt install -y python3-venv v4l-utils
mkdir -p ~/celestial && cd ~/celestial
python3 -m venv venv && source venv/bin/activate
pip install onnxruntime opencv-python-headless numpy   # or: pip install -r requirements.txt
v4l2-ctl --list-devices                     # find the webcam (usually /dev/video0 -> --camera 0)
v4l2-ctl -d /dev/video0 --list-ctrls        # which exposure / white-balance controls exist
```
It must be the **64-bit** OS, because onnxruntime doesn't publish 32-bit Arm wheels. Your user must be in the `video` group (the default user is).

## 7. Copy the files to the Pi
```bash
scp models/model.onnx models/model_int8.onnx models/labels.txt pi/infer.py pi/requirements.txt pi/celestial.service \
    <user>@<pi-address>:~/celestial/
```

## 8. Run on the Pi
```bash
cd ~/celestial && source venv/bin/activate
python infer.py --headless                          # SSH / no display
python infer.py --headless --save-misses            # 's' saves a frame; unsure frames are saved automatically
python infer.py                                     # window (needs a desktop + opencv-python)
python infer.py --headless --model model_int8.onnx
```
Main options:

| Option | Default | Meaning |
|---|---|---|
| `--only` | all | `planets` reports only Sun, Moon, planets and none; anything else (e.g. a constellation) becomes "unknown". A comma list also works: `--only moon,mars,none` |
| `--mirror` | off | Flip the image left-right. Use it if card text reads the opposite way round on the Pi compared with the Mac photos |
| `--threshold` | 0.55 | Minimum averaged confidence to report a label; below it you get "unknown" |
| `--smooth` | 8 | Number of frames whose probabilities are averaged |
| `--threads` | 2 | Number of CPU threads onnxruntime uses |
| `--max-fps` | 10 | Maximum frame rate (protects other programs) |
| `--nice` | 10 | Lower CPU priority than other programs |
| `--max-mem-mb` | 4096 | Hard memory cap; 0 turns it off |
| `--save-misses` | off | `s` saves a frame. Frames with confidence between `--auto-save-low` (0.35) and `--threshold` are saved automatically, at most once every `--auto-save-cooldown` (2 s) |

- Headless mode reads `s` and `q` directly from the terminal. Under systemd there is no terminal, so key input is turned off.
- Each time the stable label changes, `on_label_change()` in `infer.py` is called. Replace its `print` with serial, MQTT or GPIO output. `decide_label()` can also be imported and used on its own.

## 9. Choose fp32 or int8 on the Pi
Run each model for about 30 seconds and compare the fps printed in headless mode:
```bash
python infer.py --headless --max-fps 0 --model model.onnx
python infer.py --headless --max-fps 0 --model model_int8.onnx
```
On the Pi 4's Cortex-A72 cores, the full-precision (fp32) model is often about as fast as the 8-bit one, and it avoids any accuracy loss from the conversion. Use fp32 unless the 8-bit model is clearly faster *and* just as accurate on your objects.

## 10. Improvement loop
1. Run with `--save-misses`. Press `s` when the model is wrong; unsure frames are saved automatically.
2. Copy them back: `scp -r <user>@<pi-address>:~/celestial/misses .`
3. Look through them and move each image into `data/raw/<true_class>/`. File names show what the model *guessed*, not the true class.
4. Retrain, evaluate, export, and copy the new model to the Pi.

## Resource limits (the Pi is shared)
- The model file is about 16 MB (fp32) or about 5 MB (int8). The whole process uses roughly **150–300 MB of RAM**, far below the 4 GB budget. `infer.py` prints its memory use (RSS) at startup and every 30 seconds.
- Limits in `infer.py`:
  - `--max-mem-mb` (default 4096) sets a hard memory cap
  - onnxruntime's memory pre-allocation is turned off
  - 2 CPU threads, at most 10 fps, and niceness +10 (lower priority)

### Running as a service
`pi/celestial.service` starts the recognizer at boot. The operating system enforces `MemoryMax=4G` and `CPUQuota=200%` (at most two cores' worth of CPU), and the service restarts on failure.
```bash
nano ~/celestial/celestial.service         # set User= and the paths
sudo cp ~/celestial/celestial.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now celestial
systemctl status celestial                 # shows memory use and CPU time
journalctl -u celestial -f                 # live output (detections, fps, memory)
htop                                       # overall Pi load
```

---

## Troubleshooting
- **Much worse on the Pi than in `evaluate.py`:**
  - Almost always a **preprocessing mismatch**. `pi/infer.py:preprocess` must match `scripts/common.py:preprocess_rgb` exactly: square crop, resize to 256 with INTER_AREA, crop 224, BGR→RGB, ImageNet mean and std. If you change one, change both, and keep the constants in sync with `config.py`.
  - The other common cause is that lighting or background at the Pi differs from your training photos. Collect some photos there.
- **"labels.txt does not match best.pt":** they're written together by `train.py`; re-run it. Always copy the `labels.txt` from the same training run as the model.
- **"model has N outputs but labels.txt has M":** the model and labels on the Pi come from different training runs. Copy both again.
- **Label keeps flickering to "unknown":** lower `--threshold` (e.g. 0.45) or raise `--smooth`. If one class in particular keeps flickering, it needs more and more varied photos.
- **Wrong label shown confidently on an empty scene:** add more `none` photos taken in that scene.
- **Camera controls show "IGNORED":** the driver doesn't support that setting. Check `v4l2-ctl --list-ctrls` on the Pi, or rely on steady lighting.
- **Slow fps:** try `--threads 3`, the int8 model, or train with `--arch mobilenet_v3_small`. Close the GUI window (`--headless`), which saves CPU.
- **"no display support":** you're using `opencv-python-headless` or there's no desktop. Use `--headless`.
- **Certificate error when downloading the pretrained weights on the Mac:** `pip install certifi` (included in `requirements-mac.txt`), or run "Install Certificates.command" in `/Applications/Python 3.13/`.
