"""Single source of truth for the Celestial Navigation classifier.

Everything that must stay identical between capture, training, evaluation,
export and the Raspberry Pi lives here. pi/infer.py duplicates the
preprocessing constants (the Pi does not get this folder) -- if you change
IMG_SIZE, RESIZE, MEAN, STD or SAVE_SIDE here, change them there too.
"""
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
TEST_DIR = DATA_DIR / "test_session"
MODELS_DIR = ROOT / "models"
CHECKPOINT_PATH = MODELS_DIR / "best.pt"
LABELS_PATH = MODELS_DIR / "labels.txt"
ONNX_PATH = MODELS_DIR / "model.onnx"
ONNX_INT8_PATH = MODELS_DIR / "model_int8.onnx"

# ---------------------------------------------------------------- classes
# Master order. Training uses the subset that has images, in THIS order.
CLASSES = [
    "orion", "delphinus", "cygnus", "aquarius", "capricornus", "pisces",
    "aries", "taurus", "gemini", "cancer", "leo", "virgo", "libra",
    "moon", "sun", "mercury", "venus", "mars", "jupiter", "saturn",
    "uranus", "neptune",
    "none",
]

# ---------------------------------------------------------------- images
CAPTURE_WIDTH = 640
CAPTURE_HEIGHT = 480
SAVE_SIDE = 480              # saved photos are the centre SAVE_SIDE x SAVE_SIDE square
IMG_SIZE = 224               # network input
RESIZE = 256                 # val/inference: resize square to RESIZE, centre-crop IMG_SIZE
MEAN = (0.485, 0.456, 0.406)  # ImageNet, RGB
STD = (0.229, 0.224, 0.225)
ROTATION_FILL = (124, 116, 104)  # neutral grey (ImageNet mean * 255) for rotated corners
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

# ---------------------------------------------------------------- model
ARCHS = ("mobilenet_v3_large", "mobilenet_v3_small")
DEFAULT_ARCH = "mobilenet_v3_large"
