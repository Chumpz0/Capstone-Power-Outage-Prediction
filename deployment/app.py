"""Interactive viewer for published aggregate evaluation and approved predictions."""
import json
from pathlib import Path
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "reports/final_evaluation/2026-11-25/results.json"
st.set_page_config(page_title="Storm-to-Outage", page_icon="⛈️", layout="wide")
st.title("Storm-to-Outage | County risk dashboard")
st.caption("DSCI 4350 • Retrospective decision support, not an operational forecast")
st.info("The target is at least 5% of county customers without power in the 24 hourly bins beginning at the first storm-report hour.")
performance, viewer = st.tabs(["Published evaluation", "County priority viewer"])
with performance:
    try:
        result = json.loads(RESULTS.read_text(encoding="utf-8"))
        m = result["metrics"]
        a, b, c = st.columns(3)
        a.metric("Average precision", f"{m['pr_auc']:.3f}", f"{m['pr_auc']-m['reference_pr_auc']:+.3f}")
        b.metric("Brier score (lower is better)", f"{m['brier']:.3f}", f"{m['brier']-m['reference_brier']:+.3f}", delta_color="inverse")
        c.metric("Recall at top 10%", f"{m['recall_top10']:.1%}", f"{(m['recall_top10']-m['reference_recall_top10'])*100:+.1f} pp")
        st.caption(f"Frozen 2025 evaluation: {m['rows']:,} county-episode rows. No model fitting or test-label access occurs in this app.")
        comparison = pd.DataFrame({"Metric": ["Average precision", "Brier score", "Recall at top 10%"], "Model": [m["pr_auc"], m["brier"], m["recall_top10"]], "Reference": [m["reference_pr_auc"], m["reference_brier"], m["reference_recall_top10"]]})
        st.dataframe(comparison, hide_index=True)
        st.bar_chart(comparison, x="Metric", y=["Model", "Reference"], stack=False)
        st.caption("Scores are shown separately on a zero-based scale; lower Brier is better.")
        with st.expander("Evaluation limitations"):
            for item in result["limitations"]:
                st.write("• " + item)
    except (OSError, ValueError, KeyError) as exc:
        st.error(f"Published evaluation unavailable: {exc}")

with viewer:
    st.warning("This viewer does not generate predictions. Upload only authorized, precomputed model probabilities. Example values are fictional and must not be used for decisions.")
    uploaded = st.file_uploader("Approved prediction CSV (scenario, county, probability)", type="csv")
    if uploaded is None:
        data = pd.DataFrame({"scenario": ["Synthetic demonstration"] * 5, "county": ["Example A", "Example B", "Example C", "Example D", "Example E"], "probability": [.72, .45, .31, .18, .07]})
        st.error("SYNTHETIC EXAMPLE — not model output")
    else:
        try:
            data = pd.read_csv(uploaded, dtype={"scenario": str, "county": str})
            required = ["scenario", "county", "probability"]
            if not set(required).issubset(data.columns):
                raise ValueError("CSV must contain scenario, county and probability.")
            data = data[required].copy()
            data["probability"] = pd.to_numeric(data["probability"], errors="raise")
            if data.empty or data.isna().any().any() or not data["probability"].between(0, 1).all():
                raise ValueError("Rows must be complete and probabilities must be between 0 and 1.")
            if data.duplicated(["scenario", "county"]).any():
                raise ValueError("Each scenario/county combination must be unique.")
        except (ValueError, TypeError, pd.errors.ParserError) as exc:
            st.error(str(exc))
            st.stop()
        st.info("User-supplied probabilities; provenance is not independently verified.")
    scenario = st.selectbox("Scenario", sorted(data["scenario"].unique()))
    ranked = data[data["scenario"] == scenario].sort_values(["probability", "county"], ascending=[False, True]).reset_index(drop=True)
    count = st.slider("Counties to prioritize", 1, len(ranked), min(5, len(ranked))) if len(ranked) > 1 else 1
    selected = ranked.head(count).copy()
    selected.insert(0, "rank", range(1, len(selected)+1))
    st.bar_chart(selected.set_index("county")["probability"])
    st.dataframe(selected, hide_index=True, column_config={"probability": st.column_config.NumberColumn("Probability", format="%.3f")})
    st.download_button("Download priority list", selected.to_csv(index=False), "priority_list.csv", "text/csv")
    st.caption("Rankings illustrate prioritization under limited resources; they are not dispatch instructions.")
