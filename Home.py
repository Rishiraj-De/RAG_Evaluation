"""
HOME PAGE of the Streamlit app.   Start the app with:   streamlit run Home.py

Streamlit automatically turns every file in the `pages/` folder into a page in the sidebar:
    pages/1_Upload_Documents.py  -> upload files and build one RAG pipeline per chunking strategy
    pages/2_Chat.py              -> ask questions and compare the strategies side by side
    pages/3_Run_Evaluation.py    -> create a test set and evaluate all strategies
    pages/4_Dashboard.py         -> charts and tables with all evaluation metrics
"""
import streamlit as st

from app_utils import llm_sidebar, strategy_description
from rag import evaluation, vector_store
from rag.chunking import CHUNKING_STRATEGIES

st.set_page_config(page_title="RAG Chunking Evaluation", page_icon="🔎", layout="wide")
llm_sidebar()

st.title("🔎 RAG Chunking Strategy Evaluation")
st.write(
    "This app builds **one RAG pipeline per chunking strategy**, asks them all the same questions "
    "and measures which one works best for *your* documents."
)

# ---------------------------------------------------------------------------
# The pipeline as a diagram (Graphviz "DOT" language, drawn by Streamlit)
# ---------------------------------------------------------------------------
st.subheader("The pipeline")
st.graphviz_chart("""
digraph {
    rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#eef4fc", fontname="Helvetica"];
    A [label="1. Data Ingestion\\nPDF / DOCX / TXT / MD"];
    B [label="2. Chunking\\n5 strategies"];
    C [label="3. Embedding\\nFastEmbed (bge-small)"];
    D [label="4. Vector DB\\nQdrant"];
    E [label="5. Context\\ntop-k similar chunks"];
    F [label="6. LLM\\nGroq / Ollama (free)"];
    A -> B -> C -> D -> E -> F;
    Q [label="Your question", shape=ellipse, fillcolor="#fff4e5"];
    Q -> E [style=dashed];
}
""")

# ---------------------------------------------------------------------------
# Current status
# ---------------------------------------------------------------------------
st.subheader("Status")
indexed = vector_store.list_indexed_strategies()
runs = evaluation.list_runs()
stats = evaluation.load_index_stats()

col1, col2, col3 = st.columns(3)
col1.metric("Documents indexed", len(stats["sources"]) if stats and indexed else 0)
col2.metric("RAG pipelines ready", f"{len(indexed)} / {len(CHUNKING_STRATEGIES)}")
col3.metric("Evaluation runs saved", len(runs))

if not indexed:
    st.info("👉 Start on the **Upload Documents** page (left sidebar).")
elif not runs:
    st.info("👉 Pipelines are ready. Try the **Chat** page, then **Run Evaluation**.")
else:
    st.success("👉 Results are ready. Open the **Dashboard** page.")

# ---------------------------------------------------------------------------
# Short explanation of each strategy
# ---------------------------------------------------------------------------
st.subheader("The 5 chunking strategies")
for name in CHUNKING_STRATEGIES:
    st.markdown(f"- **{name}** – {strategy_description(name)}")

with st.expander("How to use this app"):
    st.markdown("""
1. **Upload Documents** – upload your files (or use the sample handbook), pick the chunk size,
   and press *Build*. Each strategy gets its own Qdrant collection.
2. **Chat** – ask a question and see how every strategy answers and which chunks it found.
3. **Run Evaluation** – make a test set (questions + correct answers) and run all strategies on it.
4. **Dashboard** – compare the strategies with retrieval, answer-quality and speed metrics.

The LLM is chosen in the sidebar. Without any key you can use **offline** mode to try everything.
""")
