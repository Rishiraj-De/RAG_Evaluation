"""
PAGE 1 - Upload documents and build the RAG pipelines.

Here we run steps 1-4 of the pipeline:
  1. Data Ingestion  (ingestion.load_document)
  2. Chunking        (one run per strategy)
  3. Embedding       (FastEmbed)
  4. Vector DB       (one Qdrant collection per strategy)
"""
import pandas as pd
import plotly.express as px
import streamlit as st

from app_utils import STRATEGY_COLORS, llm_sidebar, strategy_description
from rag import config, evaluation, vector_store
from rag.chunking import CHUNKING_STRATEGIES
from rag.ingestion import SUPPORTED_EXTENSIONS, load_document, load_document_from_path
from rag.pipeline import build_index

st.set_page_config(page_title="Upload Documents", page_icon="📤", layout="wide")
llm_sidebar()
st.title("📤 Upload Documents")
st.write("Your files go through **Ingestion → Chunking → Embedding → Qdrant**, "
         "once for every chunking strategy you select.")

# ---------------------------------------------------------------------------
# STEP 1: Data ingestion
# ---------------------------------------------------------------------------
st.header("1. Choose your files")
uploaded_files = st.file_uploader("Upload PDF, Word, text or markdown files",
                                  type=SUPPORTED_EXTENSIONS, accept_multiple_files=True)
use_sample = st.checkbox("Also use the sample document (fictional *Nimbus Coffee* employee handbook)",
                         value=not uploaded_files)

documents = []
for file in uploaded_files or []:
    try:
        documents.append(load_document(file.name, file.getvalue()))
    except Exception as error:
        st.error(f"Could not read {file.name}: {error}")
if use_sample:
    documents.append(load_document_from_path(config.SAMPLE_DIR / "nimbus_employee_handbook.md"))

if documents:
    st.dataframe(pd.DataFrame([{"file": d["source"], "characters": len(d["text"]),
                                "words": len(d["text"].split())} for d in documents]),
                 hide_index=True)
    for doc in documents:
        with st.expander(f"Preview the extracted text of {doc['source']}"):
            st.text(doc["text"][:3000] + (" ..." if len(doc["text"]) > 3000 else ""))
        if not doc["text"].strip():
            st.warning(f"No text found in {doc['source']}. Scanned PDFs (images) are not supported.")

# ---------------------------------------------------------------------------
# STEP 2-4: Chunking, embedding, storing in Qdrant
# ---------------------------------------------------------------------------
st.header("2. Chunking settings")
col1, col2 = st.columns(2)
chunk_size = col1.slider("Chunk size (max characters per chunk)", 100, 2000,
                         config.DEFAULT_CHUNK_SIZE, step=50)
chunk_overlap = col2.slider("Chunk overlap (characters)", 0, 400, config.DEFAULT_CHUNK_OVERLAP, step=10,
                            help="How much text neighbouring chunks share. Used by fixed_size, "
                                 "recursive and sentence.")
strategies = st.multiselect("Chunking strategies to build", list(CHUNKING_STRATEGIES),
                            default=list(CHUNKING_STRATEGIES))
for s in strategies:
    st.caption(f"**{s}** – {strategy_description(s)}")

st.header("3. Build the RAG pipelines")
if st.button("🚀 Build pipelines", type="primary", disabled=not (documents and strategies)):
    if chunk_overlap >= chunk_size:
        st.error("The overlap must be smaller than the chunk size.")
        st.stop()
    progress = st.progress(0.0, text="Loading the embedding model (first time can take a minute)...")
    all_stats = []
    for i, strategy in enumerate(strategies):
        progress.progress(i / len(strategies), text=f"Chunking + embedding with **{strategy}** ...")
        all_stats.append(build_index(documents, strategy, chunk_size, chunk_overlap))
    progress.progress(1.0, text="Done!")

    # Strategies that were NOT rebuilt now hold old data -> remove them to keep things consistent
    for old in set(vector_store.list_indexed_strategies()) - set(strategies):
        vector_store.get_client().delete_collection(vector_store.collection_name(old))

    evaluation.save_index_stats(all_stats, [d["source"] for d in documents])
    evaluation.save_documents(documents)
    st.success(f"Built {len(strategies)} RAG pipelines. Go to **Chat** or **Run Evaluation**.")

# ---------------------------------------------------------------------------
# What is in Qdrant right now?
# ---------------------------------------------------------------------------
st.header("4. What is stored in Qdrant")
indexed = vector_store.list_indexed_strategies()
stats = evaluation.load_index_stats()
if not indexed or not stats:
    st.info("Nothing indexed yet.")
    st.stop()

st.write(f"Files: {', '.join(stats['sources'])}  ·  built at {stats['time']}")
stats_df = pd.DataFrame(stats["stats"])
stats_df = stats_df[stats_df["strategy"].isin(indexed)]
st.dataframe(stats_df, hide_index=True)

strategy = st.selectbox("Explore the chunks of a strategy", indexed)
chunks = vector_store.get_all_chunks(strategy)
chunks.sort(key=lambda c: (c["source"], c["chunk_index"]))
lengths = pd.DataFrame({"characters": [len(c["text"]) for c in chunks]})

fig = px.histogram(lengths, x="characters", nbins=30, title=f"Chunk length distribution – {strategy}",
                   color_discrete_sequence=[STRATEGY_COLORS.get(strategy, "#257de0")])
fig.update_layout(bargap=0.05, yaxis_title="number of chunks", height=320)
st.plotly_chart(fig)

for chunk in chunks[:20]:
    with st.expander(f"Chunk {chunk['chunk_index']} · {chunk['source']} · {len(chunk['text'])} chars"):
        st.text(chunk["text"])
if len(chunks) > 20:
    st.caption(f"Showing 20 of {len(chunks)} chunks.")

with st.expander("⚠️ Reset"):
    if st.button("Delete all Qdrant collections"):
        vector_store.delete_all()
        st.rerun()
