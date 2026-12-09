"""
PAGE 4 - Evaluation dashboard.

Reads a saved evaluation run from the results/ folder and shows:
  - the winner + a leaderboard
  - every metric per strategy (bar charts + heatmap)
  - speed and chunk statistics
  - a per-question drill-down (which questions were hard, and what each strategy answered)
"""
import pandas as pd
import plotly.express as px
import streamlit as st

from app_utils import STRATEGY_COLORS, llm_sidebar
from rag import evaluation
from rag.evaluation import METRIC_LABELS, QUALITY_METRICS

st.set_page_config(page_title="Dashboard", page_icon="📊", layout="wide")
llm_sidebar()
st.title("📊 Evaluation Dashboard")

# Light-to-dark blue scale for heatmaps (bigger value = darker)
BLUE_SCALE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def bar_chart(df, value, title, value_format=".2f", horizontal=False, height=320):
    """One bar per strategy, a fixed colour per strategy, and the value written on each bar."""
    x, y = (value, "strategy") if horizontal else ("strategy", value)
    fig = px.bar(df, x=x, y=y, orientation="h" if horizontal else "v",
                 color="strategy", color_discrete_map=STRATEGY_COLORS,
                 text=df[value].map(lambda v: f"{v:{value_format}}"), title=title)
    fig.update_traces(textposition="outside", cliponaxis=False, marker_line_width=0)
    fig.update_layout(showlegend=False, height=height, xaxis_title=None,
                      yaxis_title=None, margin=dict(t=50, b=10))
    return fig


# ---------------------------------------------------------------------------
# Pick an evaluation run
# ---------------------------------------------------------------------------
runs = evaluation.list_runs()
if not runs:
    st.info("No evaluation results yet. Run one on the **Run Evaluation** page.")
    st.stop()

run_id = st.selectbox("Evaluation run", runs, help="Newest first")
results, settings = evaluation.load_run(run_id)
summary = evaluation.summarize(results)
metrics = [m for m in QUALITY_METRICS if m in summary.columns]

with st.expander("Settings used for this run"):
    st.json(settings)

# ---------------------------------------------------------------------------
# KPI tiles
# ---------------------------------------------------------------------------
best = summary.iloc[0]
c1, c2, c3, c4 = st.columns(4)
c1.metric("🏆 Best strategy", best["strategy"])
c2.metric("Overall score", f"{best['overall_score']:.3f}",
          f"{best['overall_score'] - summary['overall_score'].iloc[-1]:+.3f} vs. worst")
c3.metric("Questions", results["question"].nunique())
c4.metric("Strategies compared", len(summary))

# ---------------------------------------------------------------------------
# Leaderboard
# ---------------------------------------------------------------------------
st.header("Leaderboard")
st.caption("All quality metrics go from 0 (bad) to 1 (perfect). Overall score = average of the quality metrics.")
leaderboard = summary.rename(columns=METRIC_LABELS).rename(columns={"overall_score": "Overall score"})
score_columns = ["Overall score"] + [METRIC_LABELS[m] for m in metrics]
st.dataframe(
    leaderboard[["strategy"] + score_columns + ["Retrieval time (s)", "Generation time (s)"]],
    hide_index=True,
    column_config={
        **{col: st.column_config.ProgressColumn(col, min_value=0, max_value=1, format="%.3f")
           for col in score_columns},
        "Retrieval time (s)": st.column_config.NumberColumn(format="%.3f"),
        "Generation time (s)": st.column_config.NumberColumn(format="%.3f"),
    },
)

# ---------------------------------------------------------------------------
# Overall score + heatmap
# ---------------------------------------------------------------------------
col1, col2 = st.columns([2, 3])
with col1:
    fig = bar_chart(summary.sort_values("overall_score"), "overall_score", "Overall score",
                    horizontal=True, height=380)
    fig.update_layout(xaxis_range=[0, 1.1])
    st.plotly_chart(fig)
with col2:
    heat = summary.set_index("strategy")[metrics].rename(columns=METRIC_LABELS)
    fig = px.imshow(heat, text_auto=".2f", zmin=0, zmax=1, aspect="auto",
                    color_continuous_scale=BLUE_SCALE, title="All metrics at a glance")
    fig.update_layout(height=380, xaxis_title=None, yaxis_title=None, margin=dict(t=50, b=10))
    st.plotly_chart(fig)

# ---------------------------------------------------------------------------
# Metric groups
# ---------------------------------------------------------------------------
st.header("Metrics per strategy")
long = summary.melt(id_vars="strategy", value_vars=metrics, var_name="metric", value_name="score")
long["metric"] = long["metric"].map(METRIC_LABELS)

tab_retrieval, tab_generation = st.tabs(["🔍 Retrieval quality", "✍️ Answer quality"])
groups = {
    tab_retrieval: (["Hit Rate", "MRR", "Context Precision", "Context Recall"],
                    "Did the retriever find the chunks that contain the answer?"),
    tab_generation: (["Answer Similarity", "Answer F1", "Groundedness", "LLM Faithfulness", "LLM Relevance"],
                     "Is the final answer correct and based on the context?"),
}
for tab, (labels, explanation) in groups.items():
    with tab:
        st.caption(explanation)
        data = long[long["metric"].isin(labels)]
        fig = px.bar(data, x="metric", y="score", color="strategy", barmode="group",
                     color_discrete_map=STRATEGY_COLORS, range_y=[0, 1.05],
                     hover_data={"score": ":.3f"})
        fig.update_layout(height=400, xaxis_title=None, yaxis_title="score (0-1)",
                          bargap=0.25, bargroupgap=0.08, legend_title_text="Strategy")
        st.plotly_chart(fig)

with st.expander("📖 What do the metrics mean?"):
    st.markdown("""
| Metric | Question it answers | How it is computed |
|---|---|---|
| **Hit Rate** | Was a useful chunk found at all? | 1 if any retrieved chunk contains ≥50% of the correct answer's keywords |
| **MRR** | Was the useful chunk ranked high? | 1 / rank of the first useful chunk (1st → 1, 2nd → 0.5, ...) |
| **Context Precision** | How much of the context is useful? | useful chunks / retrieved chunks |
| **Context Recall** | Does the context contain the full answer? | share of the correct answer's keywords present in the context |
| **Answer Similarity** | Does the answer *mean* the same as the correct one? | cosine similarity of the two embeddings |
| **Answer F1** | Does the answer use the same words? | F1 score of keyword overlap |
| **Groundedness** | Is the answer based on the context (no hallucination)? | share of the answer's keywords found in the context |
| **LLM Faithfulness** | (judge) Is every claim supported by the context? | LLM score 1-5 → 0-1 |
| **LLM Relevance** | (judge) Does it answer the question? | LLM score 1-5 → 0-1 |
""")

# ---------------------------------------------------------------------------
# Speed + chunk statistics
# ---------------------------------------------------------------------------
st.header("Speed and chunks")
col1, col2 = st.columns(2)
col1.plotly_chart(bar_chart(summary, "retrieval_seconds",
                            "Avg retrieval time (s) – lower is better", ".3f"))
col2.plotly_chart(bar_chart(summary, "generation_seconds",
                            "Avg LLM time (s) – lower is better", ".3f"))

index_stats = evaluation.load_index_stats()
if index_stats:
    stats_df = pd.DataFrame(index_stats["stats"])
    stats_df = stats_df[stats_df["strategy"].isin(summary["strategy"])]
    st.caption("From the current Qdrant index (rebuilding the index changes these numbers).")
    col1, col2, col3 = st.columns(3)
    col1.plotly_chart(bar_chart(stats_df, "num_chunks", "Number of chunks", ".0f"))
    col2.plotly_chart(bar_chart(stats_df, "avg_chunk_chars", "Avg chunk size (chars)", ".0f"))
    col3.plotly_chart(bar_chart(stats_df, "indexing_seconds", "Indexing time (s)", ".2f"))

# ---------------------------------------------------------------------------
# Per-question analysis
# ---------------------------------------------------------------------------
st.header("Per-question analysis")
metric = st.selectbox("Metric", metrics, format_func=METRIC_LABELS.get,
                      index=metrics.index("answer_similarity"))
pivot = results.pivot_table(index="question", columns="strategy", values=metric, aggfunc="mean")
pivot = pivot.loc[pivot.mean(axis=1).sort_values().index]          # hardest questions on top
pivot.index = [q if len(q) <= 70 else q[:67] + "..." for q in pivot.index]   # shorten long questions
fig = px.imshow(pivot, text_auto=".2f", zmin=0, zmax=1, aspect="auto",
                color_continuous_scale=BLUE_SCALE,
                title=f"{METRIC_LABELS[metric]} per question (hardest questions on top)")
fig.update_layout(height=max(350, 32 * len(pivot) + 120), xaxis_title=None, yaxis_title=None,
                  margin=dict(t=50, b=10))
st.plotly_chart(fig)

question = st.selectbox("Look at the answers for one question", results["question"].unique())
one = results[results["question"] == question]
st.markdown(f"**Correct answer (ground truth):** {one['ground_truth'].iloc[0]}")
for _, row in one.iterrows():
    color = STRATEGY_COLORS.get(row["strategy"])
    with st.expander(f"{row['strategy']} – answer similarity {row['answer_similarity']:.2f}, "
                     f"hit {int(row['hit_rate'])}"):
        st.markdown(f"<span style='color:{color}'>■</span> **Answer:** {row['answer']}",
                    unsafe_allow_html=True)
        st.dataframe(pd.DataFrame([{METRIC_LABELS[m]: row[m] for m in metrics}]).round(3),
                     hide_index=True)
        st.text_area("Retrieved context", row["retrieved_context"], height=200,
                     key=f"ctx_{row['strategy']}", disabled=True)

st.download_button("⬇️ Download all results (CSV)", results.to_csv(index=False),
                   f"rag_evaluation_{run_id}.csv")
