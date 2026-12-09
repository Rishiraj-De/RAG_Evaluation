"""
PAGE 2 - Ask questions.

This runs steps 5-6 of the pipeline:
  5. Context : Qdrant finds the top-k chunks most similar to the question
  6. LLM     : the LLM answers using only those chunks
You can run ONE strategy or ALL of them side by side to see the difference.
"""
import streamlit as st

from app_utils import STRATEGY_COLORS, llm_sidebar
from rag import config, vector_store
from rag.pipeline import RAGPipeline

st.set_page_config(page_title="Chat", page_icon="💬", layout="wide")
llm = llm_sidebar()
st.title("💬 Chat with your documents")

indexed = vector_store.list_indexed_strategies()
if not indexed:
    st.warning("No pipelines yet. Build them on the **Upload Documents** page first.")
    st.stop()

col1, col2 = st.columns([3, 1])
selected = col1.multiselect("Strategies to compare", indexed, default=indexed)
top_k = col2.slider("Top-k chunks", 1, 10, config.DEFAULT_TOP_K)

question = st.text_input("Your question", placeholder="e.g. How many vacation days do employees get?")
if not (question and selected):
    st.stop()

# Show up to 3 strategies per row
for row_start in range(0, len(selected), 3):
    columns = st.columns(3)
    for column, strategy in zip(columns, selected[row_start:row_start + 3]):
        with column:
            st.markdown(f"### <span style='color:{STRATEGY_COLORS.get(strategy)}'>■</span> {strategy}",
                        unsafe_allow_html=True)
            try:
                with st.spinner("Thinking..."):
                    result = RAGPipeline(strategy, llm, top_k).ask(question)
            except Exception as error:
                st.error(str(error))
                continue

            st.write(result["answer"])
            st.caption(f"⏱ retrieval {result['retrieval_seconds']:.2f}s · "
                       f"LLM {result['generation_seconds']:.2f}s")
            for rank, chunk in enumerate(result["contexts"], start=1):
                with st.expander(f"#{rank} · similarity {chunk['score']:.3f} · {chunk['source']}"):
                    st.text(chunk["text"])
