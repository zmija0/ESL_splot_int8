# Wspolne sciezki i wczytywanie MNIST (sciezki wzgledem katalogu repo).
import gzip
import os

import numpy as np

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
SRC_DIR = os.path.join(ROOT, "plikipliki")          # oryginalne pliki, tylko odczyt
DATA_DIR = os.path.join(ROOT, "data")
RESULTS_DIR = os.path.join(ROOT, "results")
HLS_COMMON_DIR = os.path.join(ROOT, "hls", "common")

MODEL_PATH = os.path.join(SRC_DIR, "mnist-12-int8.onnx")
IMAGES_PATH = os.path.join(SRC_DIR, "t10k-images-idx3-ubyte.gz")
LABELS_PATH = os.path.join(SRC_DIR, "t10k-labels-idx1-ubyte.gz")

TAP_MODEL_PATH = os.path.join(DATA_DIR, "mnist-12-int8_conv2_taps.onnx")
CONV2_PARAMS_PATH = os.path.join(DATA_DIR, "conv2_params.npz")
CONV2_ORT_PATH = os.path.join(DATA_DIR, "conv2_ort_io.npz")
CONV2_BIT_PATH = os.path.join(DATA_DIR, "conv2_bit_out.npz")

N_IMAGES_ORT = 1000  # obrazki do porownania z onnxruntime
N_TV = 10            # wektory testowe dla HLS


def ensure_dirs():
    for d in (DATA_DIR, RESULTS_DIR, HLS_COMMON_DIR):
        os.makedirs(d, exist_ok=True)


def load_idx_images(path=IMAGES_PATH):
    with gzip.open(path, "rb") as f:
        raw = f.read()
    magic, n, rows, cols = np.frombuffer(raw[:16], dtype=">u4")
    assert magic == 2051, f"zly magic {magic}"
    return np.frombuffer(raw[16:], dtype=np.uint8).reshape(n, rows, cols)


def load_idx_labels(path=LABELS_PATH):
    with gzip.open(path, "rb") as f:
        raw = f.read()
    magic, n = np.frombuffer(raw[:8], dtype=">u4")
    assert magic == 2049, f"zly magic {magic}"
    return np.frombuffer(raw[8:], dtype=np.uint8)


def preprocess(img_u8):
    # model oczekuje surowych pikseli 0..255 jako float32 (sprawdzone w inspect_model.py)
    return img_u8.astype(np.float32).reshape(1, 1, 28, 28)
