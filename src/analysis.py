"""Leakage-controlled, lyrics-only reconstruction. Never writes raw lyrics."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from nltk.sentiment import SentimentIntensityAnalyzer
from sklearn.decomposition import TruncatedSVD
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
                             balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_SHA256 = "dc5d37b32cf812d0d6e1e8f95a83b8ab9d2e86dba66824b333cf2c73caff604a"
SEED = 42
TOKEN = re.compile(r"\b[\w']+\b", re.UNICODE)


def load_data(allow_other_version=False):
    archive = Path(os.environ.get("SPOTIFY_LYRICS_ARCHIVE", ROOT.parent / "archive.zip"))
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        if names != ["spotify_songs.csv"]:
            raise ValueError(f"Unexpected archive contents: {names}")
        raw = z.read("spotify_songs.csv")
    digest = hashlib.sha256(raw).hexdigest()
    if digest != EXPECTED_SHA256 and not allow_other_version:
        raise ValueError("CSV SHA-256 differs from the historically verified version")
    frame = pd.read_csv(io.BytesIO(raw))
    return frame, {"source_archive": archive.name, "csv_sha256": digest,
                   "csv_bytes": len(raw)}


def lyric_key(text):
    # Lowercase and collapse whitespace so formatting-only lyric copies share folds.
    normalized = " ".join(text.casefold().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def connected_groups(artists, lyric_groups):
    """Put songs sharing an artist OR the same lyrics in one component."""
    parent = list(range(len(artists)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        a, b = root(i), root(j)
        if a != b:
            parent[b] = a

    for values in (artists, lyric_groups):
        seen = {}
        for i, value in enumerate(values):
            if value in seen:
                union(i, seen[value])
            else:
                seen[value] = i
    return np.array([root(i) for i in range(len(artists))])


def audit(frame, source):
    lang_counts = {("missing" if pd.isna(k) else str(k)): int(v)
                   for k, v in frame.language.value_counts(dropna=False).items()}
    en = frame.loc[frame.language.eq("en") & frame.lyrics.notna()].copy()
    lengths = en.lyrics.map(lambda x: len(TOKEN.findall(x)))
    chars = en.lyrics.str.len()
    lyric_groups = en.lyrics.map(lyric_key)
    lyric_label_counts = en.assign(label=en.track_popularity.ge(50)).groupby(lyric_groups).label.nunique()
    conflicting_lyrics = lyric_label_counts[lyric_label_counts > 1].index
    artist_title = (en.track_artist.str.casefold().str.replace(r"[^a-z0-9]+", " ", regex=True).str.strip()
                    + "|" + en.track_name.str.casefold().str.replace(r"[^a-z0-9]+", " ", regex=True).str.strip())
    counts = en.track_artist.value_counts()
    result = {
        **source,
        "original_rows": len(frame), "original_columns": len(frame.columns),
        "missing_lyrics": int(frame.lyrics.isna().sum()),
        "missing_language": int(frame.language.isna().sum()),
        "language_counts": lang_counts,
        "original_class_counts": {str(k): int(v) for k, v in (frame.track_popularity >= 50).value_counts().items()},
        "original_popularity": frame.track_popularity.describe().to_dict(),
        "duplicate_track_ids": int(frame.track_id.duplicated().sum()),
        "duplicate_artist_title_pairs_original": int(frame.duplicated(["track_artist", "track_name"]).sum()),
        "cohort_rule": "language == 'en' and nonmissing lyrics",
        "cohort_rows": len(en), "cohort_class_counts": {str(k): int(v) for k, v in (en.track_popularity >= 50).value_counts().items()},
        "cohort_popularity": en.track_popularity.describe().to_dict(),
        "cohort_duplicate_artist_title_pairs": int(en.duplicated(["track_artist", "track_name"]).sum()),
        "cohort_normalized_artist_title_duplicate_rows": int(artist_title.duplicated().sum()),
        "cohort_exact_lyric_duplicate_rows": int(en.lyrics.duplicated().sum()),
        "cohort_normalized_lyric_duplicate_rows": int(lyric_groups.duplicated().sum()),
        "cohort_lyric_groups_with_conflicting_labels": len(conflicting_lyrics),
        "cohort_rows_in_conflicting_lyric_groups": int(lyric_groups.isin(conflicting_lyrics).sum()),
        "cohort_distinct_artists": int(en.track_artist.nunique()),
        "cohort_artists_with_multiple_tracks": int((counts > 1).sum()),
        "cohort_max_tracks_per_artist": int(counts.max()),
        "cohort_word_count": lengths.describe(percentiles=[.1, .25, .5, .75, .9, .95, .99]).to_dict(),
        "cohort_char_count": chars.describe(percentiles=[.1, .25, .5, .75, .9, .95, .99]).to_dict(),
    }
    return en.reset_index(drop=True), result


def lexical_features(texts):
    vader = SentimentIntensityAnalyzer()
    rows = []
    for text in texts:
        tokens = TOKEN.findall(text.casefold())
        words = len(tokens)
        counts = Counter(tokens)
        sentiment_text = text[:1000]
        rows.append((words, len(text), len(counts), len(counts) / max(words, 1),
                     sum(map(len, tokens)) / max(words, 1),
                     max(counts.values(), default=0) / max(words, 1),
                     vader.polarity_scores(sentiment_text)["compound"]))
    return np.asarray(rows, dtype=np.float32)


def make_model(name):
    if name == "prevalence":
        return DummyClassifier(strategy="prior")
    if name == "all_positive":
        return DummyClassifier(strategy="constant", constant=1)
    if name == "lexical_sentiment":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=SEED))
    tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=.95,
                              max_features=20000, sublinear_tf=True, strip_accents="unicode")
    if name == "tfidf":
        return make_pipeline(tfidf, LogisticRegression(max_iter=1000, random_state=SEED))
    if name == "tfidf_svd":
        return make_pipeline(tfidf, TruncatedSVD(n_components=100, random_state=SEED),
                             StandardScaler(), LogisticRegression(max_iter=1000, random_state=SEED))
    raise KeyError(name)


def scores(y, pred, proba):
    return {"f1": f1_score(y, pred, zero_division=0),
            "roc_auc": roc_auc_score(y, proba),
            "pr_auc": average_precision_score(y, proba),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0),
            "accuracy": accuracy_score(y, pred),
            "balanced_accuracy": balanced_accuracy_score(y, pred),
            "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]).tolist()}


def evaluate(model, x_train, y_train, x_test, y_test):
    model.fit(x_train, y_train)
    return scores(y_test, model.predict(x_test), model.predict_proba(x_test)[:, 1])


def select_holdout(y, groups):
    folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(
        np.zeros(len(y)), y, groups))
    # Select by cohort size and prevalence, using labels only to design the split.
    i = min(range(5), key=lambda j: abs(len(folds[j][1]) / len(y) - .2)
            + abs(y[folds[j][1]].mean() - y.mean()))
    return folds[i], i


def run(allow_other_version=False):
    print("Loading and auditing confirmed CSV", file=sys.stderr, flush=True)
    frame, source = load_data(allow_other_version)
    cohort, audit_data = audit(frame, source)
    (ROOT / "outputs" / "tables").mkdir(parents=True, exist_ok=True)
    (ROOT / "outputs" / "tables" / "data_audit.json").write_text(
        json.dumps(audit_data, indent=2, ensure_ascii=False) + "\n")

    text = cohort.lyrics.tolist()
    y = (cohort.track_popularity >= 50).astype(int).to_numpy()
    lyric_groups = cohort.lyrics.map(lyric_key).to_numpy()
    artists = cohort.track_artist.fillna("missing_artist").to_numpy()
    artist_title = (cohort.track_artist.str.casefold().str.replace(r"[^a-z0-9]+", " ", regex=True).str.strip()
                    + "|" + cohort.track_name.str.casefold().str.replace(r"[^a-z0-9]+", " ", regex=True).str.strip()).to_numpy()
    song_groups = connected_groups(artist_title, lyric_groups)
    train, test = select_holdout(y, song_groups)[0]
    assert not set(song_groups[train]) & set(song_groups[test])
    # All feature calculations here are deterministic per document. Fitted scaling
    # and corpus representations remain inside each training fold's pipeline.
    numeric = lexical_features(text)
    print("Computing cross-validation models", file=sys.stderr, flush=True)
    names = ["prevalence", "all_positive", "lexical_sentiment", "tfidf", "tfidf_svd"]
    results = []
    for name in names:
        print(f"  {name}", file=sys.stderr, flush=True)
        x = numeric if name == "lexical_sentiment" else text
        cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
        folds = []
        for a, b in cv.split(np.zeros(len(train)), y[train], song_groups[train]):
            ai, bi = train[a], train[b]
            assert not set(song_groups[ai]) & set(song_groups[bi])
            fold = evaluate(make_model(name), x[ai] if name == "lexical_sentiment" else [x[i] for i in ai],
                            y[ai], x[bi] if name == "lexical_sentiment" else [x[i] for i in bi], y[bi])
            folds.append(fold)
        row = {"model": name}
        for metric in ["f1", "roc_auc", "pr_auc", "precision", "recall", "accuracy", "balanced_accuracy"]:
            row[f"cv_{metric}_mean"] = float(np.mean([v[metric] for v in folds]))
            row[f"cv_{metric}_std"] = float(np.std([v[metric] for v in folds], ddof=1))
        row["cv_fold_confusion_matrices"] = [v["confusion_matrix"] for v in folds]
        results.append(row)

    # Choose once from CV only, before inspecting final test scores.
    best = max((r for r in results if r["model"] not in {"prevalence", "all_positive"}),
               key=lambda r: r["cv_f1_mean"])["model"]
    for row in results:
        print(f"Final test: {row['model']}", file=sys.stderr, flush=True)
        name = row["model"]
        x = numeric if name == "lexical_sentiment" else text
        test_result = evaluate(make_model(name), x[train] if name == "lexical_sentiment" else [x[i] for i in train],
                               y[train], x[test] if name == "lexical_sentiment" else [x[i] for i in test], y[test])
        row.update({f"test_{k}": v for k, v in test_result.items()})

    components = connected_groups(artists, lyric_groups)
    print(f"Artist robustness: {best}", file=sys.stderr, flush=True)
    robust_train, robust_test = select_holdout(y, components)[0]
    assert not set(artists[robust_train]) & set(artists[robust_test])
    assert not set(lyric_groups[robust_train]) & set(lyric_groups[robust_test])
    # Robustness fit uses the CV-selected representation; it is a separate split.
    x = numeric if best == "lexical_sentiment" else text
    robust = evaluate(make_model(best), x[robust_train] if best == "lexical_sentiment" else [x[i] for i in robust_train],
                      y[robust_train], x[robust_test] if best == "lexical_sentiment" else [x[i] for i in robust_test],
                      y[robust_test])
    split_info = {"seed": SEED, "primary_train_rows": len(train), "primary_test_rows": len(test),
                  "primary_train_positives": int(y[train].sum()), "primary_test_positives": int(y[test].sum()),
                  "primary_test_lyric_overlap": 0, "primary_test_artist_title_overlap": 0,
                  "cv_folds": 3, "selected_model_by_cv_f1": best,
                  "artist_group_train_rows": len(robust_train), "artist_group_test_rows": len(robust_test),
                  "artist_group_test_positives": int(y[robust_test].sum()),
                  "artist_group_artist_overlap": 0, "artist_group_lyric_overlap": 0,
                  "artist_group_metrics": robust}
    out = ROOT / "outputs" / "tables"
    pd.DataFrame(results).to_csv(out / "model_results.csv", index=False)
    (out / "evaluation.json").write_text(json.dumps(split_info, indent=2) + "\n")
    print(json.dumps({"audit": audit_data, "results": results, "evaluation": split_info}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-other-version", action="store_true")
    args = parser.parse_args()
    run(args.allow_other_version)
