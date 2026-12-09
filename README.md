# RAG Chunking Strategy Evaluation

Build **5 RAG pipelines** that differ only in **how they cut documents into chunks**, ask them all
the same questions, and compare them in a **Streamlit dashboard**.

```
Data Ingestion → Chunking (5 strategies) → Embedding → Qdrant Vector DB → Context → LLM
```

Everything is **free**:

| Part | Tool | Cost |
|---|---|---|
| LLM | [Groq](https://console.groq.com) (cloud, free key) **or** [Ollama](https://ollama.com) (on your PC) | free |
| Embeddings | [FastEmbed](https://github.com/qdrant/fastembed) with `BAAI/bge-small-en-v1.5` (runs on CPU) | free |
| Vector DB | [Qdrant](https://qdrant.tech), local mode (runs inside Python, no Docker) | free |
| Dashboard | Streamlit + Plotly | free |

---

## 1. Setup (5 minutes)

```bash
python -m venv .venv
```

```bash
source .venv/bin/activate        # Windows: .venv\Scripts\activate
```

```bash
pip install -r requirements.txt
```

```bash
cp .env.example .env             # Windows: copy .env.example .env
```

Open `.env` and choose your LLM:

- **Groq (easiest):** create a free key at <https://console.groq.com/keys> and paste it into `GROQ_API_KEY`.
- **Ollama (fully local):** install Ollama, run `ollama pull llama3.2`, and set `LLM_PROVIDER=ollama`.
- **No LLM:** set `LLM_PROVIDER=offline` to try everything. The "answer" is then just the best-matching sentences.

You can also change the LLM later in the app's sidebar.

## 2. Run the app

```bash
streamlit run Home.py
```

The first time, the embedding model (~70 MB) is downloaded automatically.

## 3. How to use it

| Page | What you do |
|---|---|
| **Home** | See the pipeline and the current status |
| **Upload Documents** | Upload PDF / DOCX / TXT / MD (or tick the sample handbook), pick the chunk size, click **Build pipelines** |
| **Chat** | Ask a question and see every strategy's answer and retrieved chunks side by side |
| **Run Evaluation** | Make a test set (LLM-generated, CSV upload, or sample), then click **Run evaluation** |
| **Dashboard** | Leaderboard, metric charts, heatmaps, speed, chunk stats, per-question drill-down |

**Quick demo:** Upload Documents → *Build pipelines* (sample handbook is pre-selected) →
Run Evaluation → *Sample test set* → *Run evaluation* → Dashboard.

---

## 4. Project structure (read the code in this order)

```
Home.py                      Streamlit home page (start here)
app_utils.py                 sidebar with LLM settings, shared by all pages
pages/
  1_Upload_Documents.py      upload files -> build the 5 pipelines
  2_Chat.py                  ask questions, compare strategies
  3_Run_Evaluation.py        test set + run the evaluation
  4_Dashboard.py             all metrics as charts and tables
rag/
  config.py                  all settings (read from .env)
  ingestion.py               STEP 1  read PDF/DOCX/TXT/MD into text
  chunking.py                STEP 2  the 5 chunking strategies
  embeddings.py              STEP 3  text -> vector (FastEmbed)
  vector_store.py            STEP 4  store/search vectors in Qdrant
  pipeline.py                STEP 5+6 build context and ask the LLM
  llm.py                     the free LLM client (Groq / Ollama / offline)
  evaluation.py              test sets + every metric
sample_data/
  nimbus_employee_handbook.md   a made-up document (so the LLM can't answer from memory)
  sample_testset.csv            15 questions + correct answers for it
```

Each file starts with a comment that explains what it does, so you can read them one by one.

## 5. The 5 chunking strategies

| Strategy | Idea | Good | Bad |
|---|---|---|---|
| `fixed_size` | Cut every N characters, with overlap | simple, fast | cuts words and sentences in half |
| `recursive` | Cut at paragraph → line → sentence → word | keeps text natural | sizes still uneven |
| `sentence` | Group whole sentences up to N characters | never breaks a sentence | ignores topics |
| `paragraph` | One chunk per paragraph (small ones merged) | follows the author's structure | sizes vary a lot |
| `semantic` | Cut where the embedding similarity of neighbouring sentences drops | chunks follow the meaning | slower (embeds every sentence) |

Every strategy is stored in its own Qdrant collection (`rag_fixed_size`, `rag_semantic`, ...).

## 6. The evaluation metrics (all 0 → 1, higher is better)

**Retrieval: did we find the right chunks?** (no LLM needed)

- **Hit Rate**: at least one retrieved chunk contains the answer.
- **MRR**: 1 / rank of the first chunk that contains the answer.
- **Context Precision**: share of retrieved chunks that contain the answer.
- **Context Recall**: share of the correct answer's keywords that appear in the retrieved context.

**Answer quality: is the final answer good?**

- **Answer Similarity**: embedding cosine similarity between the generated and the correct answer.
- **Answer F1**: word overlap between the generated and the correct answer.
- **Groundedness**: share of the answer's words that come from the context (a low value suggests hallucination).
- **LLM Faithfulness / LLM Relevance** (optional): an LLM judge scores the answer from 1 to 5.

**Speed:** retrieval time, LLM time, indexing time.

The **overall score** is the average of the quality metrics.

> "Contains the answer" means the chunk holds at least 50% of the correct answer's keywords.
> This is a simple, transparent rule. It works best when the correct answers reuse words from the
> document, which is true for LLM-generated test sets.

## 7. Using a Qdrant server instead of the local folder (optional)

```bash
docker run -p 6333:6333 qdrant/qdrant
```

Then set `QDRANT_URL=http://localhost:6333` in `.env`. A free [Qdrant Cloud](https://cloud.qdrant.io)
cluster works the same way (also set `QDRANT_API_KEY`). You can then browse your collections at
<http://localhost:6333/dashboard>.

## 8. Ideas to try next

- Change the chunk size (e.g. 200 vs 500 vs 1000) and compare the dashboard runs.
- Change `top_k` on the evaluation page.
- Add your own strategy in `rag/chunking.py`: write a function and add it to `CHUNKING_STRATEGIES`.
- Try a bigger LLM (e.g. `llama-3.3-70b-versatile` on Groq) as the judge.

## Troubleshooting

| Problem | Fix |
|---|---|
| `Storage folder ... is already accessed by another instance` | Only one app can use `./qdrant_storage` at a time. Stop the other Streamlit process. |
| `LLM error 401` | Your Groq key is wrong or missing. |
| `LLM is rate-limited` | Free tier limit reached. Use fewer questions, turn off the LLM judge, or wait a minute. |
| Groq says a model doesn't exist | Groq renames models from time to time. Pick a current one at <https://console.groq.com/docs/models> and set it in the sidebar. |
| Ollama connection refused | Start Ollama (`ollama serve`) and pull the model (`ollama pull llama3.2`). |
| PDF has no text | Scanned PDFs are images. They need OCR first. |
