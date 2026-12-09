"""
PAGE 3 - Evaluate all RAG pipelines.

  Step A: build a TEST SET (questions + correct answers)
  Step B: every strategy answers every question -> we compute the metrics
  Step C: results are saved in the results/ folder and shown on the Dashboard page
"""
import pandas as pd
import streamlit as st

from app_utils import llm_sidebar
from rag import config, evaluation, vector_store

st.set_page_config(page_title="Run Evaluation", page_icon="🧪", layout="wide")
llm = llm_sidebar()
st.title("🧪 Run Evaluation")

indexed = vector_store.list_indexed_strategies()
if not indexed:
    st.warning("No pipelines yet. Build them on the **Upload Documents** page first.")
    st.stop()

# ---------------------------------------------------------------------------
# Step A - Test set
# ---------------------------------------------------------------------------
st.header("A. Test set (questions + correct answers)")
source = st.radio("Where do the questions come from?", [
    "Generate with the LLM from my documents",
    "Upload a CSV (columns: question, ground_truth)",
    "Sample test set (only for the sample handbook)",
    "Simple offline questions (no LLM needed)",
])

if source.startswith("Generate"):
    n = st.slider("Number of questions", 3, 30, 10)
    if not llm.is_real_llm:
        st.warning("Pick **groq** or **ollama** in the sidebar to generate questions.")
    elif st.button("✨ Generate questions"):
        bar = st.progress(0.0, text="The LLM is writing questions...")
        st.session_state["testset"] = evaluation.generate_testset(
            evaluation.load_documents(), llm, n, progress_callback=lambda p: bar.progress(p))
elif source.startswith("Upload"):
    file = st.file_uploader("CSV file", type="csv")
    if file:
        try:
            st.session_state["testset"] = evaluation.load_testset_csv(file)
        except ValueError as error:
            st.error(str(error))
elif source.startswith("Sample"):
    if st.button("Load sample test set"):
        st.session_state["testset"] = evaluation.load_testset_csv(config.SAMPLE_DIR / "sample_testset.csv")
else:
    n = st.slider("Number of questions", 3, 30, 10)
    if st.button("Create offline questions"):
        st.session_state["testset"] = evaluation.generate_testset_offline(evaluation.load_documents(), n)

testset = st.session_state.get("testset", [])
if not testset:
    st.info("Create or load a test set to continue.")
    st.stop()

st.write(f"**{len(testset)} questions.** You can edit, add or delete rows below.")
edited = st.data_editor(pd.DataFrame(testset), num_rows="dynamic",
                        column_config={"question": st.column_config.TextColumn(width="large"),
                                       "ground_truth": st.column_config.TextColumn(width="large")})
testset = edited.dropna().to_dict("records")
st.download_button("Download test set as CSV", edited.to_csv(index=False), "testset.csv")

# ---------------------------------------------------------------------------
# Step B - Run
# ---------------------------------------------------------------------------
st.header("B. Evaluate")
col1, col2 = st.columns(2)
strategies = col1.multiselect("Strategies", indexed, default=indexed)
top_k = col2.slider("Top-k chunks per question", 1, 10, config.DEFAULT_TOP_K)
use_judge = st.checkbox("Also use the LLM as a judge (faithfulness + relevance). "
                        "Doubles the number of LLM calls.", value=False, disabled=not llm.is_real_llm)

n_calls = len(testset) * len(strategies) * (2 if use_judge else 1)
st.caption(f"This will make about **{n_calls} LLM calls** with `{llm.provider}`."
           + (" Free tiers have rate limits; the app waits and retries automatically."
              if llm.provider == "groq" else ""))

if st.button("▶️ Run evaluation", type="primary", disabled=not strategies):
    bar = st.progress(0.0, text="Starting...")
    try:
        results = evaluation.run_evaluation(
            testset, strategies, llm, top_k, use_judge,
            progress_callback=lambda p, msg: bar.progress(p, text=msg))
    except Exception as error:
        st.error(f"Evaluation stopped: {error}")
        st.stop()

    settings = {"top_k": top_k, "llm_provider": llm.provider, "llm_model": llm.model,
                "llm_judge": use_judge, "n_questions": len(testset),
                "embedding_model": config.EMBEDDING_MODEL}
    stats = evaluation.load_index_stats()
    if stats and stats["stats"]:
        settings["chunk_size"] = stats["stats"][0]["chunk_size"]
        settings["chunk_overlap"] = stats["stats"][0]["chunk_overlap"]
        settings["documents"] = stats["sources"]
    run_id = evaluation.save_results(results, settings)

    st.success(f"Saved as run **{run_id}**. Open the **Dashboard** page for all charts.")
    summary = evaluation.summarize(results)
    st.dataframe(summary.round(3), hide_index=True)
