"""
config.py - All the settings of the project in ONE place.

Values are read from environment variables (or from a `.env` file),
so you can change them without touching the code.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

# Read the .env file (if it exists) and put its values into os.environ
load_dotenv()

# ---------------------------------------------------------------------------
# Folders
# ---------------------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent.parent
QDRANT_PATH = PROJECT_DIR / "qdrant_storage"   # local Qdrant database lives here
RESULTS_DIR = PROJECT_DIR / "results"          # evaluation results are saved here
SAMPLE_DIR = PROJECT_DIR / "sample_data"       # example document + example test set
RESULTS_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Embedding model (free, runs on your CPU, downloaded automatically the first time)
# ---------------------------------------------------------------------------
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")

# ---------------------------------------------------------------------------
# Qdrant vector database
# ---------------------------------------------------------------------------
QDRANT_URL = os.getenv("QDRANT_URL", "").strip()        # empty -> use local folder
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", "").strip() or None
COLLECTION_PREFIX = "rag_"   # each chunking strategy gets its own collection, e.g. "rag_semantic"

# ---------------------------------------------------------------------------
# LLM (Large Language Model) - all options are FREE
# ---------------------------------------------------------------------------
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq")        # "groq", "ollama" or "offline"
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")

# ---------------------------------------------------------------------------
# Default chunking / retrieval settings (you can change them in the app too)
# ---------------------------------------------------------------------------
DEFAULT_CHUNK_SIZE = 500      # max characters per chunk
DEFAULT_CHUNK_OVERLAP = 50    # characters shared between neighbouring chunks
DEFAULT_TOP_K = 3             # how many chunks we give to the LLM as context
