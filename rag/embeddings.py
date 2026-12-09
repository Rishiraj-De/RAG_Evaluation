"""
STEP 3 - EMBEDDING
==================
An "embedding" is a list of numbers (a vector) that represents the MEANING of a text.
Texts with similar meaning get vectors that point in a similar direction.

    "How tall is Mount Everest?"   -> [0.12, -0.03, 0.88, ...]   (384 numbers)
    "Everest's height is 8,849 m"  -> [0.10, -0.01, 0.85, ...]   (very similar!)
    "I like pizza"                 -> [-0.6, 0.44, 0.02, ...]    (very different)

We use FastEmbed (made by the Qdrant team). It is free, runs on your CPU and
downloads the model (~70 MB) automatically the first time you use it.
"""
import numpy as np
from fastembed import TextEmbedding

from rag import config

# The model is big, so we load it only ONCE and then reuse it (a "singleton").
_model = None


def get_model() -> TextEmbedding:
    global _model
    if _model is None:
        _model = TextEmbedding(model_name=config.EMBEDDING_MODEL)
    return _model


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Turn a list of texts into a list of vectors."""
    if not texts:
        return []
    model = get_model()
    return [vector.tolist() for vector in model.embed(texts)]


def embed_text(text: str) -> list[float]:
    """Turn ONE text into ONE vector."""
    return embed_texts([text])[0]


def get_vector_size() -> int:
    """How many numbers are in each vector (needed when we create a Qdrant collection)."""
    return len(embed_text("hello"))


def cosine_similarity(a, b) -> float:
    """
    How similar are two vectors?  1.0 = same meaning, 0 = unrelated.
    Formula: (a . b) / (|a| * |b|)
    """
    a, b = np.array(a), np.array(b)
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    if denominator == 0:
        return 0.0
    return float(np.dot(a, b) / denominator)
