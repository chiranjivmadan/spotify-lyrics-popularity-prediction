# Reproducibility

This repository includes the validated reconstruction's actual scripts and saved aggregate outputs. It does not include raw data or notebooks. The full modeling run was **not rerun during publication preparation**; saved results and dashboard numbers were cross-checked.

## Environment and input

The original reconstruction reports Python 3.9.6. `requirements.txt` pins NumPy, pandas, SciPy, scikit-learn, NLTK and Streamlit at its historical versions. Streamlit is retained from the source environment, although the public LYRIC//LAB site does not use it. The NLTK `vader_lexicon` resource must be downloaded separately. The authoritative dataset is Muhammad Nakhaee's *Audio features and lyrics of Spotify songs* on Kaggle. The expected ZIP contains only `spotify_songs.csv`; the script checks that CSV's SHA-256 against `dc5d37b32cf812d0d6e1e8f95a83b8ab9d2e86dba66824b333cf2c73caff604a`.

Download and keep the ZIP outside Git. Set `SPOTIFY_LYRICS_ARCHIVE` to its local path. The default path in the preserved source script points to a parent-folder ZIP from the original local layout; the environment variable is the portable approach.

## Commands

Run from the repository root:

```bash
python -m pip install -r requirements.txt
python -m nltk.downloader vader_lexicon
export SPOTIFY_LYRICS_ARCHIVE=/path/to/archive.zip
python -m src.analysis
python -m src.figures
python dashboard_build/build_aggregates.py
python dashboard_build/build_threshold_aggregates.py
```

`src.analysis` writes `outputs/tables/data_audit.json`, `model_results.csv` and `evaluation.json`. `src.figures` writes two SVG figures. The dashboard builders write aggregate distributions, a summary and an out-of-fold training threshold table under `outputs/dashboard/`. The public `dashboard/data/aggregates.js` is the separately verified, byte-identical dashboard aggregate supplied in the publication package; these Python scripts do not automatically regenerate that JavaScript file.

## Evaluation boundary

The English cohort is selected by `language == "en"` and nonmissing lyrics. The recorded target is `track_popularity >= 50`. Normalized lyric text and artist-title identifiers form groups for the primary holdout and 3-fold training CV. A separate artist-and-lyric-grouped holdout tests new artists. TF-IDF and SVD are fitted in training folds through scikit-learn pipelines. Only lyrics-derived variables enter models. The 0.5 classification threshold is fixed for reported test F1. The dashboard cutoff mixer uses training-fold predictions and is educational; it does not replace the test scores.

The source scripts select the best trained representation by mean training CV F1; TF-IDF was selected for the artist robustness check. They compute final-test scores for all models, so the resulting table also permits descriptive comparisons. No test-set threshold optimization is performed.
