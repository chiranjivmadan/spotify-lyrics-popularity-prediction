# Research: lyrics-only prediction of recorded popularity

## Research question and prediction target

This research tests whether **only features computed from song lyrics** can distinguish the recorded `track_popularity >= 50` class in a third-party historical Spotify-related dataset. It does **not** predict future popularity, pre-release hits, streaming revenue or customer lifetime value. Results are predictive/descriptive, not causal.

The original dataset contains **18,454 rows**. The English-language analytical cohort contains **15,405 tracks**, of which 7,022 have recorded popularity ≥ 50 and 8,383 are below 50. The included `src/analysis.py` implements the cohort and model construction.

## Evaluation and leakage protection

The primary holdout contains **3,081** tracks, with repeated artist-title and identical-lyrics group identities protected across partitions. Model selection uses three-fold cross-validation on training data with random seed 42. A separate **2,982-track artist-disjoint** robustness test asks how lyric representations transfer to different artists; its results are not directly paired with the primary holdout.

The model input excludes artist identity, song title, metadata, audio features, and popularity-derived information. Identifier fields are used only to construct grouping checks. This boundary is particularly important because earlier historical notebooks included leakage and must not be used to claim reproducible or valid scores.

## Reported held-out metrics

The values below come from the validated aggregate file present in `dashboard/data/aggregates.js`, rounded to three decimal places.

| Method | Held-out F1, cutoff 0.50 | ROC–AUC | PR–AUC |
|---|---:|---:|---:|
| Always predict below 50 | 0.000 | 0.500 | 0.458 |
| Always predict at least 50 | **0.628** | 0.500 | 0.458 |
| Lexical + sentiment | 0.452 | **0.637** | 0.633 |
| TF–IDF logistic regression | **0.472** | 0.612 | 0.563 |
| TF–IDF + SVD | 0.458 | 0.598 | 0.551 |

**Artist-disjoint test for TF–IDF:** F1 0.454; ROC–AUC 0.602; PR–AUC 0.536 (separate holdout, not a directly matched comparison).

Important interpretation: modest ranking/discrimination above chance is not equivalent to reliable threshold-based yes/no decisions. In the fixed-cutoff evaluation, no trained model exceeds the always-positive baseline's F1. The always-positive baseline has no discrimination: ROC–AUC 0.500.

## Identical-lyrics ambiguity

**768** groups with identical lyrics have discordant binary popularity labels, involving **1,893** tracks. This exposes an intrinsic ceiling on how well a lyrics-only model can differentiate songs that have the same lyric input. It does not imply a precise mathematical maximum accuracy for every model or evaluation setup.

## Cutoff slider

The interactive cutoff mixer visualizes precomputed, pooled **out-of-fold training** precision, recall and F1 for TF–IDF at thresholds 0.05–0.95. It **does not** train a classifier in the browser or estimate independent final-test metrics at those thresholds. Do not compare its scores as if they were held-out test results.

## Limitations

Convenience sampling and dataset age, retrospective measured popularity, language filtering, potential artist/context information missing from lyrics, repeated text, class imbalance, source data provenance and feature processing all limit generalizability. The project is an evaluation-aware replication/reconstruction, not a claim to have originated lyrics-popularity research.

## Evidence location

All website figures are drawn from `dashboard/data/aggregates.js`. The actual reconstruction scripts and aggregate outputs are included in this repository. There are no validated reconstruction notebooks in the audited source folder. See `docs/REPRODUCIBILITY.md`.
