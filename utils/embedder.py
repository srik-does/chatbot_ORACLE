"""
embedder.py
===========
Embedding generation for Oracle, powered by fastembed (ONNX runtime).

fastembed runs the ``all-MiniLM-L6-v2`` model through ONNX instead of
PyTorch. That keeps the dependency footprint tiny and memory use low, so the
app installs in seconds and runs within the limits of free hosting tiers such
as Streamlit Community Cloud — no ``torch`` required, no extra API key.

Vectors are L2-normalised so that cosine similarity reduces to a plain dot
product (see ``retriever.py``).
"""

from functools import lru_cache

import numpy as np
from fastembed import TextEmbedding

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=2)
def _load_model(model_name):
    """Load (and cache) a fastembed embedding model by name.

    The model files (~90 MB for MiniLM) are downloaded once on first use and
    cached on disk for subsequent runs.
    """
    return TextEmbedding(model_name=model_name)


class Embedder:
    """Thin wrapper around a fastembed ONNX embedding model."""

    def __init__(self, model_name=DEFAULT_MODEL):
        self.model_name = model_name
        self.model = _load_model(model_name)
        self._dimension = None

    @property
    def dimension(self):
        """Embedding vector size for the loaded model."""
        if self._dimension is None:
            self._dimension = int(self.embed("dimension probe").shape[1])
        return self._dimension

    def embed(self, texts, batch_size=32):
        """
        Embed one or many strings.

        Parameters
        ----------
        texts : str | list[str]
            The text(s) to embed.
        batch_size : int
            How many texts to encode per batch.

        Returns
        -------
        numpy.ndarray
            A ``(n, dim)`` float32 array of L2-normalised embeddings.
        """
        if isinstance(texts, str):
            texts = [texts]

        # fastembed yields one numpy vector per input document.
        vectors = list(self.model.embed(texts, batch_size=batch_size))
        arr = np.asarray(vectors, dtype="float32")

        # L2-normalise so dot product == cosine similarity.
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return arr / norms
