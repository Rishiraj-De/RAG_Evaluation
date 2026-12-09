"""
EVALUATION - which chunking strategy gives the best RAG?
========================================================
To grade a RAG system we need a TEST SET: questions + the correct ("ground truth") answers.
You can (a) let the LLM write questions from your documents, (b) upload a CSV,
or (c) use the sample test set.

Then every strategy answers every question and we compute these metrics (all 0 -> 1, higher = better):

RETRIEVAL metrics - "did we find the right chunks?"  (no LLM needed)
  - Hit Rate          : 1 if at least one retrieved chunk is relevant, else 0
  - MRR               : Mean Reciprocal Rank = 1 / position of the first relevant chunk
                        (relevant chunk at rank 1 -> 1.0, rank 2 -> 0.5, rank 3 -> 0.33, none -> 0)
  - Context Precision : share of the retrieved chunks that are relevant
  - Context Recall    : share of the ground-truth answer's keywords found in the retrieved context

  A chunk counts as "relevant" when it contains at least half of the ground-truth answer's keywords.

GENERATION metrics - "is the final answer good?"
  - Answer Similarity : cosine similarity of the embeddings of (generated answer, ground truth)
  - Answer F1         : word overlap between generated answer and ground truth (precision/recall mix)
  - Groundedness      : share of the answer's keywords that appear in the context
                        (low = the LLM may be inventing things = hallucination)
  - LLM Faithfulness  : (optional) an LLM "judge" grades if the answer is supported by the context
  - LLM Relevance     : (optional) the LLM judge grades if the answer actually answers the question

SPEED metrics
  - retrieval / generation time in seconds (lower = better)
"""
import json
import random
import re
import time
from datetime import datetime

import pandas as pd

from rag import config
from rag.chunking import recursive_chunking
from rag.embeddings import cosine_similarity, embed_texts
from rag.llm import LLM, STOPWORDS, keywords
from rag.pipeline import RAGPipeline

# The metrics that are averaged into one "overall score" (speed is shown separately)
QUALITY_METRICS = ["hit_rate", "mrr", "context_precision", "context_recall",
                   "answer_similarity", "answer_f1", "groundedness",
                   "llm_faithfulness", "llm_relevance"]

METRIC_LABELS = {
    "hit_rate": "Hit Rate",
    "mrr": "MRR",
    "context_precision": "Context Precision",
    "context_recall": "Context Recall",
    "answer_similarity": "Answer Similarity",
    "answer_f1": "Answer F1",
    "groundedness": "Groundedness",
    "llm_faithfulness": "LLM Faithfulness",
    "llm_relevance": "LLM Relevance",
    "retrieval_seconds": "Retrieval time (s)",
    "generation_seconds": "Generation time (s)",
}


# =====================================================================
# Part 1 - TEST SET
# =====================================================================
QUESTION_PROMPT = """Read the text below and write ONE question that can be answered using only this text,
plus its short correct answer (one sentence, copy facts from the text).

Return ONLY JSON like this: {{"question": "...", "answer": "..."}}

TEXT:
{passage}"""


def _parse_json(text: str) -> dict:
    """LLMs sometimes wrap JSON in ```json ... ``` or add words. Grab the first {...} block."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"No JSON found in: {text[:200]}")
    return json.loads(match.group(0))


def _pick_passages(documents: list[dict], n: int, seed: int) -> list[str]:
    """
    Cut the documents into ~800 character passages (independent of the strategies we test,
    so the test is fair) and pick `n` random ones.
    """
    passages = []
    for doc in documents:
        for passage in recursive_chunking(doc["text"], 800, 0):
            # drop markdown headings like "## 3. Leave" - we want real sentences
            passage = "\n".join(line for line in passage.splitlines() if not line.startswith("#"))
            if len(passage) > 200:
                passages.append(passage)
    random.Random(seed).shuffle(passages)
    return passages[:n]


def generate_testset(documents: list[dict], llm: LLM, n_questions: int = 10, seed: int = 42,
                     progress_callback=None) -> list[dict]:
    """Ask the LLM to write one question + answer for each random passage."""
    testset = []
    passages = _pick_passages(documents, n_questions, seed)
    for i, passage in enumerate(passages):
        try:
            qa = _parse_json(llm.generate(QUESTION_PROMPT.format(passage=passage)))
            testset.append({"question": qa["question"], "ground_truth": qa["answer"]})
        except Exception as error:          # one bad answer should not stop everything
            print(f"Skipping passage {i}: {error}")
        if progress_callback:
            progress_callback((i + 1) / len(passages))
    return testset


def generate_testset_offline(documents: list[dict], n_questions: int = 10, seed: int = 42) -> list[dict]:
    """
    No LLM available? Make simple questions: pick a long sentence, use it as the
    ground truth, and build a question from its most important words.
    (Good enough to compare RETRIEVAL; real LLM questions are better.)
    """
    testset = []
    for passage in _pick_passages(documents, n_questions, seed):
        sentences = [s for s in re.split(r"(?<=[.!?])\s+", passage) if 60 < len(s) < 300]
        if not sentences:
            continue
        sentence = max(sentences, key=len)
        words = [w for w in re.findall(r"[A-Za-z][A-Za-z0-9-]+", sentence)
                 if w.lower() not in STOPWORDS]
        topic = " ".join(sorted(set(words), key=len, reverse=True)[:4])
        testset.append({"question": f"What does the document say about {topic}?",
                        "ground_truth": sentence.strip()})
    return testset


def load_testset_csv(file) -> list[dict]:
    """A CSV with the columns `question` and `ground_truth`."""
    df = pd.read_csv(file)
    missing = {"question", "ground_truth"} - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing the column(s): {missing}")
    return df[["question", "ground_truth"]].dropna().to_dict("records")


# =====================================================================
# Part 2 - METRICS for one question
# =====================================================================
def keyword_coverage(reference: str, text: str) -> float:
    """What share of the reference's keywords appear in `text`?  (0 -> 1)"""
    ref_words = keywords(reference)
    if not ref_words:
        return 0.0
    return len(ref_words & keywords(text)) / len(ref_words)


def token_f1(prediction: str, reference: str) -> float:
    """Classic F1 on words: harmonic mean of precision and recall."""
    pred, ref = keywords(prediction), keywords(reference)
    common = len(pred & ref)
    if common == 0:
        return 0.0
    precision, recall = common / len(pred), common / len(ref)
    return 2 * precision * recall / (precision + recall)


def retrieval_metrics(contexts: list[dict], ground_truth: str, relevance_threshold: float = 0.5) -> dict:
    relevant = [keyword_coverage(ground_truth, c["text"]) >= relevance_threshold for c in contexts]
    first_hit = relevant.index(True) + 1 if any(relevant) else None
    all_context = " ".join(c["text"] for c in contexts)
    return {
        "hit_rate": 1.0 if first_hit else 0.0,
        "mrr": 1.0 / first_hit if first_hit else 0.0,
        "context_precision": sum(relevant) / len(relevant) if relevant else 0.0,
        "context_recall": keyword_coverage(ground_truth, all_context),
    }


JUDGE_PROMPT = """You are grading an AI assistant. Give two scores from 1 (very bad) to 5 (perfect).

faithfulness: is every claim in the ANSWER supported by the CONTEXT? (5 = fully supported, 1 = made up)
relevance: does the ANSWER actually answer the QUESTION? (5 = fully, 1 = not at all)

QUESTION: {question}

CONTEXT:
{context}

ANSWER: {answer}

Return ONLY JSON like this: {{"faithfulness": 4, "relevance": 5}}"""


def llm_judge(judge: LLM, question: str, context: str, answer: str) -> dict:
    """Ask an LLM to grade the answer. Scores 1-5 are converted to 0-1."""
    try:
        scores = _parse_json(judge.generate(JUDGE_PROMPT.format(
            question=question, context=context, answer=answer)))
        to_01 = lambda s: (min(max(float(s), 1), 5) - 1) / 4
        return {"llm_faithfulness": to_01(scores["faithfulness"]),
                "llm_relevance": to_01(scores["relevance"])}
    except Exception as error:
        print(f"Judge failed: {error}")
        return {"llm_faithfulness": None, "llm_relevance": None}


# =====================================================================
# Part 3 - RUN THE WHOLE EVALUATION
# =====================================================================
def run_evaluation(testset: list[dict], strategies: list[str], llm: LLM, top_k: int = 3,
                   use_llm_judge: bool = False, progress_callback=None) -> pd.DataFrame:
    """
    Every strategy answers every question. Returns a table (DataFrame) with
    one row per (strategy, question) and one column per metric.
    """
    rows = []
    total = len(testset) * len(strategies)
    done = 0

    for strategy in strategies:
        pipeline = RAGPipeline(strategy, llm, top_k)
        for item in testset:
            result = pipeline.ask(item["question"])
            context_text = "\n\n".join(c["text"] for c in result["contexts"])

            row = {
                "strategy": strategy,
                "question": item["question"],
                "ground_truth": item["ground_truth"],
                "answer": result["answer"],
                "retrieved_context": context_text,
                "retrieval_seconds": result["retrieval_seconds"],
                "generation_seconds": result["generation_seconds"],
            }
            row.update(retrieval_metrics(result["contexts"], item["ground_truth"]))

            answer_vec, truth_vec = embed_texts([result["answer"], item["ground_truth"]])
            row["answer_similarity"] = max(0.0, cosine_similarity(answer_vec, truth_vec))
            row["answer_f1"] = token_f1(result["answer"], item["ground_truth"])
            row["groundedness"] = keyword_coverage(result["answer"], context_text)

            if use_llm_judge and llm.is_real_llm:
                row.update(llm_judge(llm, item["question"], context_text, result["answer"]))
            else:
                row.update({"llm_faithfulness": None, "llm_relevance": None})

            rows.append(row)
            done += 1
            if progress_callback:
                progress_callback(done / total, f"{strategy}: question {done}/{total}")

    return pd.DataFrame(rows)


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """Average every metric per strategy and add an overall score. Best strategy first."""
    metric_cols = [m for m in QUALITY_METRICS if results[m].notna().any()]
    summary = results.groupby("strategy")[metric_cols + ["retrieval_seconds", "generation_seconds"]].mean()
    summary["overall_score"] = summary[metric_cols].mean(axis=1)
    return summary.sort_values("overall_score", ascending=False).reset_index()


# =====================================================================
# Part 4 - SAVE / LOAD results so the dashboard can show them later
# =====================================================================
def save_results(results: pd.DataFrame, settings: dict) -> str:
    run_id = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    path = config.RESULTS_DIR / f"eval_{run_id}.json"
    payload = {"run_id": run_id, "settings": settings,
               "rows": json.loads(results.to_json(orient="records"))}
    path.write_text(json.dumps(payload, indent=2))
    return run_id


def list_runs() -> list[str]:
    """All saved evaluation runs, newest first."""
    return sorted((p.stem.replace("eval_", "") for p in config.RESULTS_DIR.glob("eval_*.json")),
                  reverse=True)


def load_run(run_id: str) -> tuple[pd.DataFrame, dict]:
    payload = json.loads((config.RESULTS_DIR / f"eval_{run_id}.json").read_text())
    return pd.DataFrame(payload["rows"]), payload["settings"]


# Index statistics (number of chunks, sizes, time) written when documents are indexed
INDEX_STATS_FILE = config.RESULTS_DIR / "index_stats.json"


def save_index_stats(stats: list[dict], sources: list[str]) -> None:
    INDEX_STATS_FILE.write_text(json.dumps({"sources": sources, "stats": stats,
                                            "time": time.strftime("%Y-%m-%d %H:%M")}, indent=2))


DOCUMENTS_FILE = config.RESULTS_DIR / "documents.json"


def save_documents(documents: list[dict]) -> None:
    """Keep a copy of the uploaded documents' text (needed to generate a test set later)."""
    DOCUMENTS_FILE.write_text(json.dumps(documents))


def load_documents() -> list[dict]:
    return json.loads(DOCUMENTS_FILE.read_text()) if DOCUMENTS_FILE.exists() else []


def load_index_stats() -> dict | None:
    if INDEX_STATS_FILE.exists():
        return json.loads(INDEX_STATS_FILE.read_text())
    return None
