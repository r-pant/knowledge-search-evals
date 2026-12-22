"""Turn text into vectors with a small model that runs on a CPU."""

import hashlib
import tarfile
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import numpy as np
import onnxruntime
from tokenizers import Tokenizer, Truncation

DIMENSIONS = 384
MODEL = "all-MiniLM-L6-v2"
# The ONNX build published by the Chroma project. It needs no account to download.
URL = "https://chroma-onnx-models.s3.amazonaws.com/all-MiniLM-L6-v2/onnx.tar.gz"
SHA256 = "913d7300ceae3b2dbc2c50d1de4baacab4be7b9380491c27fab7418616a16ec3"
MAX_TOKENS = 256
BATCH_SIZE = 32


class Embedder(Protocol):
    def embed(self, texts: Sequence[str]) -> np.ndarray: ...


def download_model(folder: Path) -> Path:
    """Download and verify the model once, then reuse it."""
    target = folder / MODEL
    if target.exists():
        return target / "onnx"
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder / f"{MODEL}.tar.gz"
    urllib.request.urlretrieve(URL, archive)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA256:
        archive.unlink()
        raise RuntimeError(f"The model downloaded from {URL} does not match its checksum.")
    partial = folder / f"{MODEL}.partial"
    with tarfile.open(archive) as tar:
        tar.extractall(partial, filter="data")
    partial.rename(target)
    archive.unlink()
    return target / "onnx"


class MiniLM:
    def __init__(self, folder: Path) -> None:
        model = download_model(folder)
        tokenizer = Tokenizer.from_file(model / "tokenizer.json")
        tokenizer.padding = None
        tokenizer.truncation = Truncation(max_length=MAX_TOKENS)
        self._tokenizer = tokenizer.compile()
        self._session = onnxruntime.InferenceSession(
            model / "model.onnx", providers=["CPUExecutionProvider"]
        )

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Return one unit-length vector per text, in the order given."""
        tokens = [encoding.ids for encoding in self._tokenizer.encode_batch(list(texts))]
        vectors = np.zeros((len(texts), DIMENSIONS), dtype=np.float32)
        # Similar lengths go together, so little time is spent on padding.
        order = sorted(range(len(tokens)), key=lambda i: len(tokens[i]))
        for start in range(0, len(order), BATCH_SIZE):
            batch = order[start : start + BATCH_SIZE]
            ids = np.zeros((len(batch), max(len(tokens[i]) for i in batch)), dtype=np.int64)
            mask = np.zeros_like(ids)
            for row, i in enumerate(batch):
                ids[row, : len(tokens[i])] = tokens[i]
                mask[row, : len(tokens[i])] = 1
            inputs = {
                "input_ids": ids,
                "attention_mask": mask,
                "token_type_ids": np.zeros_like(ids),
            }
            hidden = self._session.run(None, inputs)[0]
            means = (hidden * mask[..., None]).sum(axis=1) / mask.sum(axis=1, keepdims=True)
            vectors[batch] = means / np.linalg.norm(means, axis=1, keepdims=True)
        return vectors
