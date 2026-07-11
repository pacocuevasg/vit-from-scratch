"""MNIST loader: downloads the idx files once (~11 MB), caches locally.

Returns train/test subsets sized for CPU training. Falls back to
scikit-learn's bundled 8x8 digits (upscaled) if offline.
"""

import gzip
import os
import struct
import urllib.request

import numpy as np

MIRRORS = [
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
]
FILES = {
    "train_x": "train-images-idx3-ubyte.gz",
    "train_y": "train-labels-idx1-ubyte.gz",
    "test_x": "t10k-images-idx3-ubyte.gz",
    "test_y": "t10k-labels-idx1-ubyte.gz",
}
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mnist_cache")


def _fetch(fname):
    path = os.path.join(CACHE, fname)
    if os.path.exists(path):
        return path
    os.makedirs(CACHE, exist_ok=True)
    last_err = None
    for mirror in MIRRORS:
        try:
            urllib.request.urlretrieve(mirror + fname, path)
            return path
        except Exception as e:            # try the next mirror
            last_err = e
    raise last_err


def _read_idx(path):
    with gzip.open(path, "rb") as f:
        magic = struct.unpack(">I", f.read(4))[0]
        ndim = magic & 0xFF
        dims = struct.unpack(">" + "I" * ndim, f.read(4 * ndim))
        return np.frombuffer(f.read(), dtype=np.uint8).reshape(dims)


def load_mnist(n_train=12000, n_test=2000, seed=0):
    try:
        Xtr = _read_idx(_fetch(FILES["train_x"]))
        ytr = _read_idx(_fetch(FILES["train_y"]))
        Xte = _read_idx(_fetch(FILES["test_x"]))
        yte = _read_idx(_fetch(FILES["test_y"]))
    except Exception:
        print("(offline? falling back to sklearn digits, upscaled to 28x28)")
        return _digits_fallback(seed)

    rng = np.random.default_rng(seed)
    itr = rng.permutation(len(Xtr))[:n_train]
    ite = rng.permutation(len(Xte))[:n_test]
    to_f = lambda X: X.astype(np.float32) / 255.0
    return to_f(Xtr[itr]), ytr[itr].astype(int), to_f(Xte[ite]), yte[ite].astype(int)


def _digits_fallback(seed):
    from sklearn.datasets import load_digits
    X, y = load_digits(return_X_y=True)
    X = (X / 16.0).reshape(-1, 8, 8).repeat(4, axis=1).repeat(4, axis=2)[:, 2:30, 2:30]
    X = np.pad(X, ((0, 0), (1, 1), (1, 1)))  # 28x28
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    X, y = X[idx].astype(np.float32), y[idx]
    return X[:1400], y[:1400], X[1400:], y[1400:]
