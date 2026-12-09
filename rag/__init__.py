"""
The `rag` package contains every step of the RAG pipeline, one file per step:

    ingestion.py     -> Step 1: Data Ingestion   (read PDF / DOCX / TXT / MD files into text)
    chunking.py      -> Step 2: Chunking         (5 different strategies to cut text into pieces)
    embeddings.py    -> Step 3: Embedding        (turn each piece of text into a vector of numbers)
    vector_store.py  -> Step 4: Vector DB        (store and search those vectors in Qdrant)
    pipeline.py      -> Step 5 + 6: Context + LLM (find the best chunks, then ask the LLM)
    llm.py           -> the free LLM client (Groq / Ollama / offline)
    evaluation.py    -> test the pipelines and compute the evaluation metrics
"""
