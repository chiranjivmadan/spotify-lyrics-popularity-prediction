"""Create a safe educational threshold table from training-fold predictions only."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.analysis import (SEED, connected_groups, load_data, lyric_key,
                          make_model, scores, select_holdout)  # noqa: E402


def main():
    frame, _ = load_data()
    cohort = frame.loc[frame.language.eq("en") & frame.lyrics.notna()].reset_index(drop=True)
    y = cohort.track_popularity.ge(50).astype(int).to_numpy()
    lyrics = cohort.lyrics.tolist()
    lyric_groups = cohort.lyrics.map(lyric_key).to_numpy()
    artist_title = (cohort.track_artist.str.casefold().str.replace(r"[^a-z0-9]+", " ", regex=True).str.strip()
                    + "|" + cohort.track_name.str.casefold().str.replace(r"[^a-z0-9]+", " ", regex=True).str.strip()).to_numpy()
    groups = connected_groups(artist_title, lyric_groups)
    train, _ = select_holdout(y, groups)[0]
    cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
    out_of_fold = np.full(len(train), np.nan)
    fold_scores = []
    for fold, (fit, valid) in enumerate(cv.split(np.zeros(len(train)), y[train], groups[train]), 1):
        fit_rows, valid_rows = train[fit], train[valid]
        model = make_model("tfidf")
        model.fit([lyrics[i] for i in fit_rows], y[fit_rows])
        probability = model.predict_proba([lyrics[i] for i in valid_rows])[:, 1]
        out_of_fold[valid] = probability
        fold_scores.append(scores(y[valid_rows], model.predict([lyrics[i] for i in valid_rows]), probability))
        print(f"Completed training fold {fold}/3", flush=True)
    if np.isnan(out_of_fold).any():
        raise ValueError("Missing out-of-fold predictions")

    saved = pd.read_csv(ROOT / "outputs/tables/model_results.csv").set_index("model").loc["tfidf"]
    for metric in ("f1", "roc_auc", "pr_auc", "accuracy"):
        if not np.isclose(np.mean([row[metric] for row in fold_scores]), saved[f"cv_{metric}_mean"], atol=1e-10):
            raise ValueError(f"Recreated folds disagree with validated {metric}")
    evaluation = json.loads((ROOT / "outputs/tables/evaluation.json").read_text())
    if len(train) != evaluation["primary_train_rows"] or int(y[train].sum()) != evaluation["primary_train_positives"]:
        raise ValueError("Recreated training split disagrees with validated output")

    rows = []
    for threshold in np.round(np.arange(.05, .951, .05), 2):
        predicted = (out_of_fold >= threshold).astype(int)
        rows.append({"threshold": threshold,
                     "precision": precision_score(y[train], predicted, zero_division=0),
                     "recall": recall_score(y[train], predicted, zero_division=0),
                     "f1": f1_score(y[train], predicted, zero_division=0),
                     "accuracy": accuracy_score(y[train], predicted),
                     "predicted_positive_rate": predicted.mean(),
                     "rows": len(train)})
    output = ROOT / "outputs/dashboard/threshold_cv.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, index=False, float_format="%.10f")
    print("Saved aggregate threshold table from training-fold predictions only", flush=True)


if __name__ == "__main__":
    main()
