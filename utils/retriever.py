"""
retriever.py
============
Retrieval logic for Oracle.

A lightweight, in-memory vector store. Chunks and their embeddings are kept
in NumPy arrays; retrieval is an exact cosine-similarity search. Because the
embeddings from ``embedder.py`` are already L2-normalised, cosine similarity
is just a dot product, which is fast enough for the document sizes a single
Streamlit session will handle (tens of thousands of chunks).

No external vector database is required, which keeps the app trivially easy
to run on Python 3.9.
"""

import numpy as np


class Retriever:
    """An in-memory store of chunks + embeddings supporting top-k search."""

    def __init__(self):
        self.chunks = []          # list[str]
        self.sources = []         # list[str] – where each chunk came from
        self.embeddings = None    # np.ndarray of shape (n, dim) or None

    # ------------------------------------------------------------------ #
    #  Mutation
    # ------------------------------------------------------------------ #
    def add(self, chunks, embeddings, source="unknown"):
        """
        Add a batch of chunks and their embeddings to the store.

        Parameters
        ----------
        chunks : list[str]
            The text chunks.
        embeddings : np.ndarray
            A ``(len(chunks), dim)`` array of embeddings.
        source : str
            A human-readable label for where these chunks came from
            (a filename, URL, or "Pasted text").
        """
        if len(chunks) == 0:
            return

        embeddings = np.asarray(embeddings, dtype="float32")
        self.chunks.extend(chunks)
        self.sources.extend([source] * len(chunks))

        if self.embeddings is None:
            self.embeddings = embeddings
        else:
            self.embeddings = np.vstack([self.embeddings, embeddings])

    def clear(self):
        """Forget everything in the store."""
        self.chunks = []
        self.sources = []
        self.embeddings = None

    # ------------------------------------------------------------------ #
    #  Inspection
    # ------------------------------------------------------------------ #
    def is_empty(self):
        return self.embeddings is None or len(self.chunks) == 0

    def __len__(self):
        return len(self.chunks)

    def source_summary(self):
        """Return ``{source: chunk_count}`` for display in the UI."""
        summary = {}
        for src in self.sources:
            summary[src] = summary.get(src, 0) + 1
        return summary

    # ------------------------------------------------------------------ #
    #  Retrieval
    # ------------------------------------------------------------------ #
    def retrieve(self, query_embedding, top_k=4):
        """
        Return the ``top_k`` most similar chunks to a query embedding.

        Parameters
        ----------
        query_embedding : np.ndarray
            A single embedding vector (shape ``(dim,)`` or ``(1, dim)``).
        top_k : int
            How many chunks to return.

        Returns
        -------
        list[dict]
            Each dict has keys ``chunk``, ``score`` and ``source``, sorted
            by descending similarity.
        """
        if self.is_empty():
            return []

        q = np.asarray(query_embedding, dtype="float32").reshape(-1)
        # Embeddings are normalised, so dot product == cosine similarity.
        scores = self.embeddings @ q

        top_k = max(1, min(top_k, len(self.chunks)))
        # argpartition for speed, then sort the small slice.
        top_idx = np.argpartition(-scores, top_k - 1)[:top_k]
        top_idx = top_idx[np.argsort(-scores[top_idx])]

        return [
            {
                "chunk": self.chunks[i],
                "score": float(scores[i]),
                "source": self.sources[i],
            }
            for i in top_idx
        ]
