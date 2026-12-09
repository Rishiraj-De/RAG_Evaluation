"""
THE LLM (Large Language Model) - 100% free options
===================================================
  - "groq"    : free cloud API, very fast. Needs a free key from https://console.groq.com/keys
                Models: llama-3.1-8b-instant, llama-3.3-70b-versatile, ...
  - "ollama"  : runs models on YOUR computer. Install https://ollama.com then `ollama pull llama3.2`
  - "offline" : no LLM at all. It returns the context sentences that share the most words
                with the question. Useful to try the app without any key.

Groq and Ollama both speak the same "OpenAI-compatible" HTTP format, so ONE function
(`_chat_completion`) talks to both. We use plain `requests` so you can see the real HTTP call.
"""
import re
import time

import requests

from rag import config


class LLM:
    def __init__(self, provider: str = None, model: str = None, api_key: str = None,
                 base_url: str = None, temperature: float = 0.0):
        self.provider = (provider or config.LLM_PROVIDER).lower()
        self.temperature = temperature

        if self.provider == "groq":
            self.base_url = "https://api.groq.com/openai/v1"
            self.model = model or config.GROQ_MODEL
            self.api_key = api_key or config.GROQ_API_KEY
        elif self.provider == "ollama":
            self.base_url = (base_url or config.OLLAMA_URL).rstrip("/") + "/v1"
            self.model = model or config.OLLAMA_MODEL
            self.api_key = "ollama"            # Ollama ignores the key, but the format needs one
        elif self.provider == "offline":
            self.base_url, self.model, self.api_key = None, "offline-extractive", None
        else:
            raise ValueError(f"Unknown LLM provider: {self.provider}")

    @property
    def is_real_llm(self) -> bool:
        """False for the offline mode (it can't write new text, it only copies sentences)."""
        return self.provider != "offline"

    # ------------------------------------------------------------------
    def generate(self, prompt: str, system: str = "You are a helpful assistant.") -> str:
        """Send a prompt to the LLM and return its text answer."""
        if self.provider == "offline":
            return _offline_answer(prompt)
        return self._chat_completion(system, prompt)

    def _chat_completion(self, system: str, prompt: str, max_retries: int = 5) -> str:
        url = f"{self.base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}"}
        body = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
        }

        for attempt in range(max_retries):
            response = requests.post(url, headers=headers, json=body, timeout=120)
            # 429 = "too many requests". Free tiers have rate limits, so we wait and retry.
            if response.status_code == 429 or response.status_code >= 500:
                wait = float(response.headers.get("retry-after", 2 ** attempt))
                time.sleep(min(wait, 30))
                continue
            if response.status_code != 200:
                raise RuntimeError(f"LLM error {response.status_code}: {response.text[:300]}")
            return response.json()["choices"][0]["message"]["content"].strip()

        raise RuntimeError("LLM is rate-limited. Wait a minute and try again (or use fewer questions).")


# ----------------------------------------------------------------------
# Offline "LLM": pick the context sentences that best match the question
# ----------------------------------------------------------------------
STOPWORDS = set("""a an the is are was were be been being of to in on at for by with from and or not
what which who whom whose when where why how does do did this that these those it its as into than
then there their they them he she his her you your we our i me my can could should would will""".split())


def keywords(text: str) -> set[str]:
    """Lower-case words without punctuation and without very common words."""
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS}


def _offline_answer(prompt: str, n_sentences: int = 2) -> str:
    # Our RAG prompt always contains "CONTEXT:" ... "QUESTION:" (see pipeline.py)
    context = prompt.split("CONTEXT:")[-1].split("QUESTION:")[0]
    question = prompt.split("QUESTION:")[-1].split("ANSWER:")[0]
    question_words = keywords(question)

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", context)
                 if len(s.strip()) > 20 and not s.strip().startswith(("[", "#"))]
    if not sentences:
        return "I don't know."
    ranked = sorted(sentences, key=lambda s: len(question_words & keywords(s)), reverse=True)
    return " ".join(ranked[:n_sentences])
