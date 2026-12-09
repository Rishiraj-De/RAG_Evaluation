"""
STEP 2 - CHUNKING
=================
LLMs and embedding models work best with SMALL pieces of text, so we cut every
document into "chunks". HOW we cut changes what the retriever can find later,
and that is exactly what this project evaluates.

We implement 5 strategies by hand (no LangChain magic) so you can read every line:

  1. fixed_size  - cut every N characters, with some overlap.          (simplest)
  2. recursive   - try to cut at paragraphs, then lines, then sentences, then words.
  3. sentence    - group N whole sentences together, with overlap.
  4. paragraph   - one chunk per paragraph (small paragraphs are merged).
  5. semantic    - cut where the MEANING changes (uses embeddings).    (smartest)

Every strategy has the same signature:

    strategy(text, chunk_size, chunk_overlap) -> list of strings
"""
import re

import numpy as np

from rag.embeddings import embed_texts


# ---------------------------------------------------------------------------
# Small helper: split text into sentences
# ---------------------------------------------------------------------------
def split_into_sentences(text: str) -> list[str]:
    """
    Split after '.', '!' or '?' when followed by whitespace, and also at line breaks.
    Not perfect (e.g. "Dr. Smith"), but simple and good enough for this project.
    """
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [p.strip() for p in parts if p.strip()]


# ---------------------------------------------------------------------------
# 1. FIXED-SIZE CHUNKING
# ---------------------------------------------------------------------------
def fixed_size_chunking(text: str, chunk_size: int = 500, chunk_overlap: int = 50) -> list[str]:
    """
    Take `chunk_size` characters, then move forward by (chunk_size - chunk_overlap).

    Example with chunk_size=10, overlap=3:
        "abcdefghijklmnopqrstuvwxyz"
         -> "abcdefghij", "hijklmnopq", "opqrstuvwx", "vwxyz"

    + very fast and predictable
    - can cut a word or a sentence in half
    """
    step = max(1, chunk_size - chunk_overlap)
    chunks = []
    for start in range(0, len(text), step):
        chunk = text[start:start + chunk_size].strip()
        if chunk:
            chunks.append(chunk)
        if start + chunk_size >= len(text):   # we reached the end of the text
            break
    return chunks


# ---------------------------------------------------------------------------
# 2. RECURSIVE CHUNKING
# ---------------------------------------------------------------------------
SEPARATORS = ["\n\n", "\n", ". ", " "]   # from "biggest" to "smallest" natural break


def _split_until_small(text: str, chunk_size: int, separators: list[str]) -> list[str]:
    """Break `text` into pieces that are each <= chunk_size, using the biggest separator possible."""
    if len(text) <= chunk_size:
        return [text]
    if not separators:                       # nothing left to try -> hard cut
        return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]

    separator, smaller_separators = separators[0], separators[1:]
    if separator not in text:                # this separator does not help, try the next one
        return _split_until_small(text, chunk_size, smaller_separators)

    pieces = []
    for part in text.split(separator):
        if part:
            # a part can still be too big -> split it again with smaller separators (recursion!)
            pieces.extend(_split_until_small(part + separator, chunk_size, smaller_separators))
    return pieces


def recursive_chunking(text: str, chunk_size: int = 500, chunk_overlap: int = 50) -> list[str]:
    """
    1) Break the text into small pieces at natural boundaries (paragraph > line > sentence > word).
    2) Glue neighbouring pieces back together until a chunk is almost `chunk_size` long.
    3) Start each new chunk with the last piece of the previous one if it fits in `chunk_overlap`.

    + keeps paragraphs/sentences together when possible
    + the most popular default in RAG tutorials (LangChain's RecursiveCharacterTextSplitter)
    """
    pieces = _split_until_small(text, chunk_size, SEPARATORS)

    chunks, current = [], ""
    for i, piece in enumerate(pieces):
        if len(current) + len(piece) <= chunk_size:
            current += piece
        else:
            if current.strip():
                chunks.append(current.strip())
            # overlap: carry the previous piece over if it is small enough
            previous = pieces[i - 1] if i > 0 else ""
            fits = len(previous) <= chunk_overlap and len(previous) + len(piece) <= chunk_size
            carry = previous if fits else ""
            current = carry + piece
    if current.strip():
        chunks.append(current.strip())
    return chunks


# ---------------------------------------------------------------------------
# 3. SENTENCE CHUNKING
# ---------------------------------------------------------------------------
def sentence_chunking(text: str, chunk_size: int = 500, chunk_overlap: int = 50) -> list[str]:
    """
    Add whole sentences to a chunk until the next one would make it longer than `chunk_size`.
    The next chunk starts with the last sentence of the previous chunk (overlap),
    as long as that sentence is not longer than `chunk_overlap` * 3 characters.

    + never cuts a sentence in half
    - chunks can be a bit uneven in size
    """
    sentences = split_into_sentences(text)
    chunks, current = [], []

    for sentence in sentences:
        current_length = sum(len(s) + 1 for s in current)
        if current and current_length + len(sentence) > chunk_size:
            chunks.append(" ".join(current))
            last = current[-1]
            current = [last] if len(last) <= chunk_overlap * 3 else []   # sentence overlap
        current.append(sentence)

    if current:
        chunks.append(" ".join(current))
    return chunks


# ---------------------------------------------------------------------------
# 4. PARAGRAPH CHUNKING
# ---------------------------------------------------------------------------
def paragraph_chunking(text: str, chunk_size: int = 500, chunk_overlap: int = 50) -> list[str]:
    """
    Paragraphs are separated by an empty line. Each paragraph becomes a chunk.
    - Tiny paragraphs (like headings) are merged with the next one.
    - Huge paragraphs (bigger than 2 x chunk_size) are split by sentences.

    + respects the structure the author gave the document
    - paragraph sizes can vary a lot
    """
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks, current = [], ""

    for paragraph in paragraphs:
        if len(paragraph) > 2 * chunk_size:                  # too big -> fall back to sentences
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(sentence_chunking(paragraph, chunk_size, chunk_overlap))
            continue

        current = f"{current}\n\n{paragraph}" if current else paragraph
        if len(current) >= chunk_size / 2:                   # big enough -> close the chunk
            chunks.append(current)
            current = ""

    if current:
        chunks.append(current)
    return chunks


# ---------------------------------------------------------------------------
# 5. SEMANTIC CHUNKING
# ---------------------------------------------------------------------------
def semantic_chunking(text: str, chunk_size: int = 500, chunk_overlap: int = 50,
                      breakpoint_percentile: int = 25) -> list[str]:
    """
    Idea: neighbouring sentences about the SAME topic have similar embeddings.
    When the similarity between two neighbouring sentences drops a lot, the topic
    probably changed -> start a new chunk there.

      1) split into sentences and embed each sentence
      2) similarity[i] = cosine(sentence i, sentence i+1)
      3) threshold = the 25th percentile of all similarities (the lowest 25% are "topic changes")
      4) walk through the sentences, start a new chunk at every topic change
         (or when the chunk would get longer than chunk_size).
         A chunk must have at least chunk_size/4 characters before we cut at a topic change.

    + chunks follow the meaning of the text
    - slower: it has to embed every sentence first
    """
    sentences = split_into_sentences(text)
    if len(sentences) <= 1:
        return sentences

    vectors = np.array(embed_texts(sentences))
    vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)   # normalise -> dot = cosine
    similarities = (vectors[:-1] * vectors[1:]).sum(axis=1)              # sentence i vs i+1
    threshold = np.percentile(similarities, breakpoint_percentile)

    min_chunk_chars = chunk_size // 4     # don't create tiny chunks (e.g. just a heading)
    chunks, current = [], [sentences[0]]
    for i, sentence in enumerate(sentences[1:]):
        current_length = sum(len(s) + 1 for s in current)
        topic_changed = similarities[i] < threshold and current_length >= min_chunk_chars
        too_long = current_length + len(sentence) > chunk_size
        if topic_changed or too_long:
            chunks.append(" ".join(current))
            current = []
        current.append(sentence)

    if current:
        chunks.append(" ".join(current))
    return chunks


# ---------------------------------------------------------------------------
# Registry: name -> (function, short description). The app reads this dictionary.
# ---------------------------------------------------------------------------
CHUNKING_STRATEGIES = {
    "fixed_size": (fixed_size_chunking, "Cut every N characters with overlap"),
    "recursive": (recursive_chunking, "Cut at paragraphs > lines > sentences > words"),
    "sentence": (sentence_chunking, "Group whole sentences up to N characters"),
    "paragraph": (paragraph_chunking, "One chunk per paragraph (small ones merged)"),
    "semantic": (semantic_chunking, "Cut where the meaning changes (embeddings)"),
}


def chunk_documents(documents: list[dict], strategy: str,
                    chunk_size: int, chunk_overlap: int) -> list[dict]:
    """
    Run one strategy on all documents.
    Returns a list of chunk dictionaries:
        {"text": "...", "source": "file.pdf", "chunk_index": 0, "strategy": "semantic"}
    """
    chunk_function, _ = CHUNKING_STRATEGIES[strategy]
    all_chunks = []
    for doc in documents:
        for i, chunk_text in enumerate(chunk_function(doc["text"], chunk_size, chunk_overlap)):
            all_chunks.append({
                "text": chunk_text,
                "source": doc["source"],
                "chunk_index": i,
                "strategy": strategy,
            })
    return all_chunks
