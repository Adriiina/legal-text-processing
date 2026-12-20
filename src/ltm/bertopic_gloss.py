import argparse
import ast
from pathlib import Path
from typing import List

import pandas as pd

from .topic_timelines import timeline_stats


def parse_top_words_from_representation(rep: str, top_n: int) -> List[str]:
    """Read BERTopic list representations and older plain-text exports."""
    if not isinstance(rep, str) or not rep.strip():
        return []
    rep = rep.strip()
    if rep.startswith("["):
        try:
            terms = ast.literal_eval(rep)
        except (ValueError, SyntaxError):
            terms = None
        if isinstance(terms, list):
            return [t.strip() for t in terms if isinstance(t, str) and t.strip()][:top_n]
    parts = rep.split(",") if "," in rep else rep.split()
    return [p.strip() for p in parts if p.strip()][:top_n]


def summarize_timelines(df_tl: pd.DataFrame, topic_col_prefix: str = "") -> pd.DataFrame:
    if topic_col_prefix:
        df_tl = df_tl.rename(columns=lambda c: str(c).removeprefix(topic_col_prefix))
    return timeline_stats(df_tl).rename(columns={"topic_id": "topic"})


def main():
    ap = argparse.ArgumentParser(description="BERTopic topic gloss + timeline summary exporter")
    ap.add_argument("--topics-csv", type=str, required=True, help="Path to bertopic_topics.csv")
    ap.add_argument("--timelines-csv", type=str, required=True, help="Path to bertopic_timelines.csv")
    ap.add_argument("--out-csv", type=str, required=True, help="Output CSV path")
    ap.add_argument("--top-n", type=int, default=10, help="Top-N words to keep in gloss")
    args = ap.parse_args()

    topics_csv = Path(args.topics_csv)
    timelines_csv = Path(args.timelines_csv)
    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    # Load
    df_topics = pd.read_csv(topics_csv, dtype={"Representation": str}, keep_default_na=False)
    df_tl = pd.read_csv(timelines_csv)

    # Expected columns in topics CSV from BERTopic.get_topic_info():
    # ['Topic', 'Count', 'Name', 'Representation', ...]
    if "Topic" not in df_topics.columns:
        raise ValueError("topics CSV must contain 'Topic' column")
    if "Representation" not in df_topics.columns:
        # Some versions store c-TF-IDF words spread across columns; try to synthesize
        rep_cols = [c for c in df_topics.columns if c not in {"Topic", "Count", "Name"}]
        df_topics["Representation"] = df_topics[rep_cols].astype(str).agg(", ".join, axis=1)

    # Parse gloss
    df_topics["top_words"] = df_topics["Representation"].apply(
        lambda s: ", ".join(parse_top_words_from_representation(s, args.top_n))
    )

    # Summaries from timelines
    df_stats = summarize_timelines(df_tl)  # topic, mean_prevalence, peak_year, first_year, last_year

    # Merge
    merged = df_topics.merge(df_stats, left_on="Topic", right_on="topic", how="left")
    merged = merged.drop(columns=["topic"]).rename(columns={
        "Topic": "topic_id",
        "Count": "doc_count",
        "Name": "topic_name"
    })

    # Sort by doc_count desc, then topic_id
    if "doc_count" in merged.columns:
        merged = merged.sort_values(["doc_count", "topic_id"], ascending=[False, True])
    else:
        merged = merged.sort_values(["topic_id"])

    # Save
    merged.to_csv(out_csv, index=False)
    print(f"Saved: {out_csv.resolve()}")


if __name__ == "__main__":
    main()
