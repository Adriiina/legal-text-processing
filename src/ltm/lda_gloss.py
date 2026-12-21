import argparse
from pathlib import Path

import pandas as pd

from .topic_timelines import timeline_stats


def load_topics(topics_csv: Path, top_n: int) -> pd.DataFrame:
    # "NA" and numeric strings can be actual tokens.
    df = pd.read_csv(topics_csv, dtype={"word": str}, keep_default_na=False)
    # Expect columns: topic,rank,word
    if not {"topic", "rank", "word"}.issubset(df.columns):
        raise ValueError("Expected columns: topic, rank, word")
    df = df.sort_values(["topic", "rank"])
    return (
        df.groupby("topic")["word"]
        .agg(lambda words: ", ".join(words.head(top_n)))
        .reset_index()
        .rename(columns={"topic": "topic_id", "word": "top_words"})
    )


def summarize_timelines(tl_csv: Path) -> pd.DataFrame:
    return timeline_stats(pd.read_csv(tl_csv))


def main():
    ap = argparse.ArgumentParser(description="LDA topic gloss + timeline summary")
    ap.add_argument("--topics-csv", required=True, help="models/lda/lda_topics_k{K}.csv")
    ap.add_argument("--timelines-csv", required=True, help="models/lda/lda_timelines_k{K}.csv")
    ap.add_argument("--out-csv", required=True, help="Output CSV path")
    ap.add_argument("--top-n", type=int, default=10)
    args = ap.parse_args()

    topics_csv = Path(args.topics_csv)
    tl_csv = Path(args.timelines_csv)
    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    gloss = load_topics(topics_csv, args.top_n)
    stats = summarize_timelines(tl_csv)
    merged = gloss.merge(stats, on="topic_id", how="left").sort_values("topic_id")
    merged.to_csv(out_csv, index=False)
    print(f"Saved {out_csv.resolve()}")


if __name__ == "__main__":
    main()
