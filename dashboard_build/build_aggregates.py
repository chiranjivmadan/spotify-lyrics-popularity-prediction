"""Build copyright-safe dashboard summaries from the confirmed local ZIP."""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import zipfile
from collections import Counter
from pathlib import Path

import pandas as pd
from nltk.sentiment import SentimentIntensityAnalyzer


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_SHA256 = "dc5d37b32cf812d0d6e1e8f95a83b8ab9d2e86dba66824b333cf2c73caff604a"
WORDS = re.compile(r"\b[\w']+\b", re.UNICODE)
EDGES = [0, 100, 200, 300, 400, 500, 700, 1000, 1500, float("inf")]
LABELS = ["0–99", "100–199", "200–299", "300–399", "400–499",
          "500–699", "700–999", "1,000–1,499", "1,500+"]
FEATURES = {
    "Lyric length": ("word_count", EDGES, LABELS),
    "Vocabulary richness": ("richness", [0, .1, .2, .3, .4, .5, .6, .8, 1.01],
                            ["<10%", "10–19%", "20–29%", "30–39%", "40–49%", "50–59%", "60–79%", "80%+"]),
    "Sentiment": ("sentiment", [-1.01, -.6, -.2, .2, .6, 1.01],
                  ["Very negative", "Negative", "Neutral-ish", "Positive", "Very positive"]),
    "Repetition": ("repetition", [0, .025, .05, .1, .2, .4, 1.01],
                   ["<2.5%", "2.5–4.9%", "5–9.9%", "10–19.9%", "20–39.9%", "40%+"]),
}


def text_features(text, vader):
    tokens = WORDS.findall(text.casefold())
    counts = Counter(tokens)
    size = max(len(tokens), 1)
    return len(tokens), len(counts) / size, max(counts.values(), default=0) / size, vader.polarity_scores(text[:1000])["compound"]


def main():
    archive = Path(os.environ.get("SPOTIFY_LYRICS_ARCHIVE", ROOT.parent / "archive.zip"))
    with zipfile.ZipFile(archive) as z:
        raw = z.read("spotify_songs.csv")
    if hashlib.sha256(raw).hexdigest() != EXPECTED_SHA256:
        raise ValueError("The dashboard aggregate requires the verified CSV version")

    frame = pd.read_csv(io.BytesIO(raw), usecols=["lyrics", "language", "track_popularity"])
    cohort = frame.loc[frame.language.eq("en") & frame.lyrics.notna()].copy()
    cohort["group"] = cohort.track_popularity.ge(50).map({False: "Below 50", True: "50 or above"})
    vader = SentimentIntensityAnalyzer()
    features = [text_features(text, vader) for text in cohort.lyrics]
    cohort[["word_count", "richness", "repetition", "sentiment"]] = pd.DataFrame(features, index=cohort.index)
    cohort["word_bin"] = pd.cut(cohort.word_count, bins=EDGES, labels=LABELS, right=False)

    counts = (cohort.groupby(["word_bin", "group"], observed=False).size()
              .rename("tracks").reset_index())
    totals = cohort.group.value_counts().to_dict()
    counts["share_pct"] = counts.apply(lambda row: 100 * row.tracks / totals[row.group], axis=1)
    counts["word_bin"] = counts.word_bin.astype(str)
    counts["bin_order"] = counts.word_bin.map({name: i for i, name in enumerate(LABELS)})
    counts = counts[["word_bin", "bin_order", "group", "tracks", "share_pct"]]

    views = []
    for feature_name, (column, edges, labels) in FEATURES.items():
        cohort["feature_bin"] = pd.cut(cohort[column], bins=edges, labels=labels, right=False)
        if cohort.feature_bin.isna().any():
            raise ValueError(f"Unbinned value in {feature_name}")
        grouped = (cohort.groupby(["feature_bin", "group"], observed=False).size()
                   .rename("tracks").reset_index())
        for _, row in grouped.iterrows():
            views.append({"feature": feature_name, "bin": str(row.feature_bin),
                          "bin_order": labels.index(str(row.feature_bin)), "group": row.group,
                          "tracks": int(row.tracks), "share_pct": 100 * row.tracks / totals[row.group]})
        for bin_name, group in cohort.groupby("feature_bin", observed=False):
            views.append({"feature": feature_name, "bin": str(bin_name),
                          "bin_order": labels.index(str(bin_name)), "group": "All tracks",
                          "tracks": len(group), "share_pct": 100 * len(group) / len(cohort)})

    summary = {
        "cohort_rows": len(cohort),
        "class_counts": {key: int(value) for key, value in totals.items()},
        "word_count_median": float(cohort.word_count.median()),
        "word_count_q1": float(cohort.word_count.quantile(.25)),
        "word_count_q3": float(cohort.word_count.quantile(.75)),
        "median_words_by_class": {key: float(value) for key, value in cohort.groupby("group").word_count.median().items()},
    }

    # Cross-check against the already validated cohort before writing.
    audit = json.loads((ROOT / "outputs" / "tables" / "data_audit.json").read_text())
    assert summary["cohort_rows"] == audit["cohort_rows"]
    assert summary["class_counts"]["Below 50"] == audit["cohort_class_counts"]["False"]
    assert summary["class_counts"]["50 or above"] == audit["cohort_class_counts"]["True"]
    assert summary["word_count_median"] == audit["cohort_word_count"]["50%"]

    out = ROOT / "outputs" / "dashboard"
    out.mkdir(parents=True, exist_ok=True)
    counts.to_csv(out / "word_count_distribution.csv", index=False, float_format="%.6f")
    pd.DataFrame(views).to_csv(out / "feature_distributions.csv", index=False, float_format="%.6f")
    (out / "lyric_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved safe aggregates for {len(cohort):,} tracks")


if __name__ == "__main__":
    main()
