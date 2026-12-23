"""Validated, non-pickled dataset inputs and reproducible identity checks."""
import hashlib
from pathlib import Path
import numpy as np

def read_partition(path, labeled=True):
    with np.load(path, allow_pickle=False) as f:
        x = f["x"]
        y = f["y"] if labeled else None
    if x.dtype != np.float32 or x.ndim < 2 or len(x) == 0:
        raise ValueError("x must be a nonempty float32 array with a batch axis")
    if not np.isfinite(x).all() or any(s == 0 for s in x.shape):
        raise ValueError("invalid or non-finite input")
    if labeled:
        if y.shape != (len(x),) or y.dtype.kind not in "iu" or (y < 0).any():
            raise ValueError("y must be one nonnegative integer class index per sample")
        y = y.astype(np.int64)
    return np.ascontiguousarray(x), y

def sample_keys(x):
    return {hashlib.sha256(np.ascontiguousarray(row).tobytes()).digest() for row in x}

def check_partitions(*arrays):
    seen = set()
    shape = arrays[0].shape[1:]
    for arr in arrays:
        if arr.shape[1:] != shape:
            raise ValueError("partition sample shapes differ")
        keys = sample_keys(arr)
        if seen & keys:
            raise ValueError("exact sample overlap between partitions")
        seen.update(keys)

def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()
