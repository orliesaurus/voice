"""Embedding backends. fastembed is the real one; hash is a deterministic stand-in for tests."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol

# bge-small-en-v1.5 is 384-d. The hash embedder uses the same width so a test index
# and a real index have the same shape; the vectors themselves are not compatible.
BGE_MODEL = "BAAI/bge-small-en-v1.5"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
HASH_DIM = 384


class Embedder(Protocol):
    name: str
    model_name: str
    dim: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed passage texts. No query instruction prefix."""

    def embed_query(self, text: str) -> list[float]:
        """Embed a search query."""


class HashEmbedder:
    """Bag-of-tokens hashing trick. Shared words land in the same dimensions, so
    overlap survives L2 search. It is not a substitute for bge-small on a real corpus.
    """

    def __init__(self, dim: int = HASH_DIM) -> None:
        self.name = "hash"
        self.model_name = "hash"
        self.dim = dim

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [_hash_embed(text, self.dim) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return _hash_embed(text, self.dim)


class FastEmbedEmbedder:
    """Local ONNX embeddings via fastembed. The model downloads on first use."""

    def __init__(self, model_name: str = BGE_MODEL) -> None:
        from fastembed import TextEmbedding

        self.name = "fastembed"
        self.model_name = model_name
        # Dim is part of the model list, so the schema can be created before the first batch.
        self.dim = TextEmbedding.get_embedding_size(model_name)
        self._model = TextEmbedding(model_name=model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return [_as_floats(vector) for vector in self._model.passage_embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        # fastembed does not add bge's query instruction. Passages stay unprefixed.
        vector = next(iter(self._model.query_embed(BGE_QUERY_PREFIX + text)))
        return _as_floats(vector)


def open_embedder(name: str, *, model_name: str | None = None) -> Embedder:
    if name == "hash":
        return HashEmbedder()
    if name == "fastembed":
        return FastEmbedEmbedder(model_name or BGE_MODEL)
    raise ValueError(f"unknown embedder {name!r} (expected 'fastembed' or 'hash')")


def _hash_embed(text: str, dim: int) -> list[float]:
    vector = [0.0] * dim
    tokens = re.findall(r"[a-z0-9']+", text.lower()) or ["empty"]
    for token in tokens:
        digest = hashlib.sha256(token.encode()).digest()
        index = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vector[index] += sign
    norm = math.sqrt(sum(value * value for value in vector)) or 1.0
    return [value / norm for value in vector]


def _as_floats(vector: object) -> list[float]:
    return [float(value) for value in vector]  # type: ignore[arg-type]
