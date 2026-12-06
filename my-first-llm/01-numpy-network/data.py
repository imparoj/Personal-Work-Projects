"""Download and load the MNIST handwritten-digit dataset as NumPy arrays.

MNIST: 70,000 grayscale images (28x28 pixels) of digits 0-9.
60,000 for training, 10,000 for testing.
"""
import gzip
import urllib.request
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "mnist"

# Two public mirrors of the original files; the second is tried if the first fails.
MIRRORS = [
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
]
FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}


def _download(filename: str) -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / filename
    if path.exists():
        return path
    for mirror in MIRRORS:
        try:
            print(f"Downloading {filename} ...")
            urllib.request.urlretrieve(mirror + filename, path)
            return path
        except Exception as err:  # try the next mirror
            print(f"  failed from {mirror}: {err}")
    raise RuntimeError(f"Could not download {filename} from any mirror.")


def _read_images(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        raw = np.frombuffer(f.read(), dtype=np.uint8, offset=16)  # 16-byte header
    return raw.reshape(-1, 28 * 28)


def _read_labels(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        return np.frombuffer(f.read(), dtype=np.uint8, offset=8)  # 8-byte header


def load_mnist():
    """Return (x_train, y_train, x_test, y_test).

    x: float32 arrays of shape (N, 784), pixel values scaled to 0..1
    y: int64 arrays of shape (N,), digit labels 0..9
    """
    p = {k: _download(v) for k, v in FILES.items()}
    x_train = _read_images(p["train_images"]).astype(np.float32) / 255.0
    x_test = _read_images(p["test_images"]).astype(np.float32) / 255.0
    y_train = _read_labels(p["train_labels"]).astype(np.int64)
    y_test = _read_labels(p["test_labels"]).astype(np.int64)
    return x_train, y_train, x_test, y_test
