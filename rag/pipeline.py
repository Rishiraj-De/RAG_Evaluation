"""
THE FULL RAG PIPELINE
=====================

  Data Ingestion -> Chunking -> Embedding -> Vector DB -> Context -> LLM
     (step 1)       (step 2)    (step 3)     (step 4)    (step 5)   (step 6)

`build_index()`  runs steps 1-4 once, when you upload documents.
`RAGPipeline.ask()` runs steps 5-6 every time you ask a question.

One RAGPipeline = one chunking strategy. To compare strategies we simply create
one RAGPipeline per strategy and ask them all the same questions.
"""
import time

from rag import vector_store
from rag.chunking import chunk_documents
from rag.llm import LLM

# The instructions we give the LLM. {context} and {question} are filled in later.
PROMPT_TEMPLATE = """Answer the question using ONLY the context below.
If the answer is not in the context, say "I don't know".
Keep the answer short (1-3 sentences).

CONTEXT:
{context}

QUESTION: {question}

ANSWER:"""


def build_index(documents: list[dict], strategy: str,
                chunk_size: int, chunk_overlap: int) -> dict:
    """
    Steps 2-4 for ONE strategy: chunk the documents, embed the chunks, store them in Qdrant.
    (Step 1, reading the files, already happened in ingestion.py.)
    Returns some statistics that we show in the dashboard.
    """
    start = time.perf_counter()

    chunks = chunk_documents(documents, strategy, chunk_size, chunk_overlap)   # step 2
    vector_store.create_collection(strategy)                                   # step 4 (empty table)
    vector_store.add_chunks(strategy, chunks)                                  # step 3 + 4

    lengths = [len(c["text"]) for c in chunks] or [0]
    return {
        "strategy": strategy,
        "num_chunks": len(chunks),
        "avg_chunk_chars": round(sum(lengths) / len(lengths), 1),
        "min_chunk_chars": min(lengths),
        "max_chunk_chars": max(lengths),
        "indexing_seconds": round(time.perf_counter() - start, 2),
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
    }


class RAGPipeline:
    def __init__(self, strategy: str, llm: LLM, top_k: int = 3):
        self.strategy = strategy
        self.llm = llm
        self.top_k = top_k

    def retrieve(self, question: str) -> list[dict]:
        """Step 5a: find the most similar chunks in Qdrant."""
        return vector_store.search(self.strategy, question, self.top_k)

    @staticmethod
    def build_context(chunks: list[dict]) -> str:
        """Step 5b: glue the chunks together into one context text for the LLM."""
        return "\n\n".join(f"[{i + 1}] (from {c['source']})\n{c['text']}"
                           for i, c in enumerate(chunks))

    def ask(self, question: str) -> dict:
        """Run the question through the whole pipeline and time each part."""
        t0 = time.perf_counter()
        chunks = self.retrieve(question)
        t1 = time.perf_counter()

        prompt = PROMPT_TEMPLATE.format(context=self.build_context(chunks), question=question)
        answer = self.llm.generate(prompt)                                     # step 6
        t2 = time.perf_counter()

        return {
            "strategy": self.strategy,
            "question": question,
            "answer": answer,
            "contexts": chunks,
            "retrieval_seconds": t1 - t0,
            "generation_seconds": t2 - t1,
        }
