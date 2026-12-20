"""Shared yearly topic statistics for LDA and BERTopic."""

import pandas as pd


def yearly_means(scores: pd.DataFrame, years) -> pd.DataFrame:
    # Group integer and string versions of a year together and omit undated rows.
    year = pd.Series(pd.to_numeric(years, errors="coerce"), dtype="Int64", name="rights_year")
    return scores.groupby(year).mean().reset_index()


def timeline_stats(timelines: pd.DataFrame) -> pd.DataFrame:
    if "rights_year" not in timelines:
        raise ValueError("Timelines CSV must contain 'rights_year'")
    by_year = timelines.dropna(subset=["rights_year"]).set_index("rights_year").sort_index()
    rows = []
    for topic, column in by_year.items():
        values = column.dropna()
        rows.append((
            int(topic),
            values.mean(),
            values.idxmax() if not values.empty else None,
            values.index.min(),
            values.index.max(),
        ))
    # Keep a stable schema even if there are no dated documents or only outliers.
    return pd.DataFrame(rows, columns=[
        "topic_id", "mean_prevalence", "peak_year", "first_year", "last_year",
    ])
