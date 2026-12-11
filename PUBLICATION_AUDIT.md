# Publication audit

Prepared from the supplied LYRIC//LAB package and the audited reconstruction folder on 2026-12-11. The source folder and historical project were not edited.

## Included

The static dashboard and its byte-identical validated aggregate, the actual `src` analysis/figure scripts, dashboard aggregate builders, pinned source requirements, small aggregate results and SVG charts, related-work review, provenance and reproducibility documentation, browser smoke test, and two preview screenshots.

## Excluded

The raw `archive.zip`/`spotify_songs.csv`, all lyrics and individual track records, model embeddings and pickles, caches and `.DS_Store`, unrelated papers and thesis material, old leakage-prone notebooks/results, Streamlit prototypes and earlier static dashboard versions. No validated reconstruction notebooks were present in the source folder. The historical notebooks are not part of this release.

## Numerical checks

The packaged `dashboard/data/aggregates.js` SHA-256 is `ead00c6a371c81086fd52dca8608bd829137d95ed5e893a7e0cbc1b667e2076f`, byte-identical to the reconstruction's `dashboard_static_v3` aggregate. Its cohort and model values were compared with `outputs/tables/data_audit.json`, `model_results.csv` and `evaluation.json`: 15,405 English tracks; 7,022 positive; 8,383 negative; 768 conflicting identical-lyric groups covering 1,893 tracks; TF-IDF test F1 0.472 and ROC-AUC 0.612; all-positive F1 0.628; lexical/sentiment ROC-AUC 0.637; artist-disjoint TF-IDF ROC-AUC 0.602. The source dataset CSV digest is checked by the research script.

## Boundaries

The task is retrospective classification of a recorded popularity score, not future-hit prediction or causal inference. Inputs are lyrics-derived; titles and artist identifiers are only used for grouping. The primary holdout is song/lyric-grouped, with 3-fold grouped training CV and a separate artist-disjoint check. The cutoff mixer is training-fold aggregate exploration, not final-test tuning. The full modeling run was not repeated during this publication audit; saved outputs were independently checked for internal consistency. Upstream lyrics and Spotify-derived data rights remain unresolved, so raw data stay out of Git. No code/design license has been selected.

## Checks run in this session

`python tests/audit_publication.py` passed numeric equality, relative asset references, Python syntax, file-size limits, and raw-data/secret/path scans. JavaScript syntax passed with macOS JavaScriptCore. The supplied browser smoke test was **not rerun**: Playwright is absent and its package index was unreachable in this environment. The two preview screenshots were inspected, but a fresh responsive browser check remains required before public launch.

## Publication state

GitHub publication and Pages deployment require authentication to the intended account. A public URL is not asserted until a real deployment and load check succeed.
