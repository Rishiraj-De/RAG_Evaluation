"""
Small helpers shared by all Streamlit pages (so we don't repeat code on every page).
"""
import streamlit as st

from rag import config
from rag.chunking import CHUNKING_STRATEGIES
from rag.llm import LLM

# One fixed colour per strategy, so a strategy has the SAME colour in every chart.
STRATEGY_COLORS = dict(zip(CHUNKING_STRATEGIES,
                           ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]))

PROVIDERS = ["groq", "ollama", "offline"]
PROVIDER_HELP = {
    "groq": "Free cloud LLM. Get a key at console.groq.com/keys",
    "ollama": "Free local LLM. Install ollama.com, then run `ollama pull llama3.2`",
    "offline": "No LLM: the answer is the best matching sentences. Good for testing.",
}


def llm_sidebar() -> LLM:
    """
    Draws the LLM settings in the sidebar and returns a ready-to-use LLM object.
    We keep the settings in st.session_state["llm_cfg"] so they survive page changes.
    """
    if "llm_cfg" not in st.session_state:
        default_provider = config.LLM_PROVIDER if config.LLM_PROVIDER in PROVIDERS else "groq"
        if default_provider == "groq" and not config.GROQ_API_KEY:
            default_provider = "offline"            # no key yet -> start in offline mode
        st.session_state["llm_cfg"] = {
            "provider": default_provider,
            "groq_model": config.GROQ_MODEL,
            "groq_key": config.GROQ_API_KEY,
            "ollama_model": config.OLLAMA_MODEL,
            "ollama_url": config.OLLAMA_URL,
        }
    cfg = st.session_state["llm_cfg"]

    with st.sidebar:
        st.header("🤖 LLM settings")
        cfg["provider"] = st.selectbox("Provider (all free)", PROVIDERS,
                                       index=PROVIDERS.index(cfg["provider"]))
        st.caption(PROVIDER_HELP[cfg["provider"]])

        if cfg["provider"] == "groq":
            cfg["groq_model"] = st.text_input("Groq model", cfg["groq_model"])
            cfg["groq_key"] = st.text_input("Groq API key", cfg["groq_key"], type="password")
            if not cfg["groq_key"]:
                st.warning("Add your free Groq key here or in the .env file.")
            llm = LLM("groq", model=cfg["groq_model"], api_key=cfg["groq_key"])
        elif cfg["provider"] == "ollama":
            cfg["ollama_url"] = st.text_input("Ollama URL", cfg["ollama_url"])
            cfg["ollama_model"] = st.text_input("Ollama model", cfg["ollama_model"])
            llm = LLM("ollama", model=cfg["ollama_model"], base_url=cfg["ollama_url"])
        else:
            llm = LLM("offline")

        if llm.is_real_llm and st.button("Test LLM connection"):
            try:
                st.success(llm.generate("Say only the word: hello"))
            except Exception as error:
                st.error(f"Connection failed: {error}")

        st.divider()
        st.caption(f"Embeddings: `{config.EMBEDDING_MODEL}`  \n"
                   f"Qdrant: `{config.QDRANT_URL or 'local folder ./qdrant_storage'}`")
    return llm


def strategy_description(strategy: str) -> str:
    return CHUNKING_STRATEGIES[strategy][1]
