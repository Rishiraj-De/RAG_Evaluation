"""
STEP 4 - VECTOR DATABASE (QDRANT)
=================================
Qdrant stores our chunk vectors and can quickly find the vectors that are most
similar to a question vector ("nearest neighbour search").

Words you will see:
  - collection : like a table. We create ONE collection per chunking strategy,
                 e.g. "rag_fixed_size", "rag_semantic", ...
  - point      : one row = id + vector + payload
  - payload    : extra data stored next to the vector (here: the chunk text + file name)

By default Qdrant runs INSIDE Python and saves its data in the ./qdrant_storage folder,
so you don't need Docker. Set QDRANT_URL in .env to use a Qdrant server or Qdrant Cloud.
"""
import atexit

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from rag import config
from rag.embeddings import embed_text, embed_texts, get_vector_size

# Local Qdrant allows only ONE client per folder, so we create it once and reuse it.
_client = None


def get_client() -> QdrantClient:
    global _client
    if _client is None:
        if config.QDRANT_URL:
            _client = QdrantClient(url=config.QDRANT_URL, api_key=config.QDRANT_API_KEY)
        else:
            _client = QdrantClient(path=str(config.QDRANT_PATH))
        atexit.register(_client.close)       # close the database cleanly when Python stops
    return _client


def collection_name(strategy: str) -> str:
    return f"{config.COLLECTION_PREFIX}{strategy}"


def create_collection(strategy: str) -> None:
    """(Re)create an empty collection for a strategy. Old data is deleted."""
    client = get_client()
    name = collection_name(strategy)
    if client.collection_exists(name):
        client.delete_collection(name)
    client.create_collection(
        collection_name=name,
        # COSINE distance = compare the direction of the vectors (= meaning)
        vectors_config=VectorParams(size=get_vector_size(), distance=Distance.COSINE),
    )


def add_chunks(strategy: str, chunks: list[dict], batch_size: int = 64) -> None:
    """Embed every chunk and upload it to the strategy's collection."""
    client = get_client()
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start:start + batch_size]
        vectors = embed_texts([c["text"] for c in batch])
        points = [
            PointStruct(id=start + i, vector=vector, payload=chunk)
            for i, (chunk, vector) in enumerate(zip(batch, vectors))
        ]
        client.upsert(collection_name=collection_name(strategy), points=points)


def search(strategy: str, question: str, top_k: int = 3) -> list[dict]:
    """
    Find the `top_k` chunks most similar to the question.
    Returns: [{"text": ..., "source": ..., "score": 0.83, ...}, ...]  (best first)
    """
    client = get_client()
    question_vector = embed_text(question)
    response = client.query_points(
        collection_name=collection_name(strategy),
        query=question_vector,
        limit=top_k,
        with_payload=True,
    )
    return [{**point.payload, "score": point.score} for point in response.points]


def list_indexed_strategies() -> list[str]:
    """Which strategies already have a collection in Qdrant?"""
    names = [c.name for c in get_client().get_collections().collections]
    return sorted(n[len(config.COLLECTION_PREFIX):] for n in names
                  if n.startswith(config.COLLECTION_PREFIX))


def get_all_chunks(strategy: str) -> list[dict]:
    """Read back every chunk of a strategy (used for statistics and test-set generation)."""
    client = get_client()
    chunks, offset = [], None
    while True:
        points, offset = client.scroll(collection_name=collection_name(strategy),
                                       limit=256, offset=offset, with_payload=True)
        chunks.extend(p.payload for p in points)
        if offset is None:
            break
    return chunks


def count_chunks(strategy: str) -> int:
    return get_client().count(collection_name=collection_name(strategy)).count


def delete_all() -> None:
    """Remove every RAG collection (used by the 'reset' button)."""
    for strategy in list_indexed_strategies():
        get_client().delete_collection(collection_name(strategy))
