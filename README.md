# LYRIC//LAB — Can lyrics predict recorded Spotify popularity?

An interactive exhibit and the executable source for a leakage-aware reconstruction of an older lyrics/popularity project. [Open the dashboard](dashboard/index.html) locally; it uses only safe aggregates and needs no server or account. Once GitHub Pages is enabled, the same `dashboard/` folder is published as the site root.

![LYRIC//LAB preview](preview/desktop.webp)

## What the evidence says

The project asks whether lyrics-derived information can classify a track's **already-recorded** popularity score as at least 50. It does not predict future hits or estimate causal effects. The confirmed [Muhammad Nakhaee dataset](https://www.kaggle.com/datasets/imuhammad/audio-features-and-lyrics-of-spotify-songs) has 18,454 tracks; the English-language cohort has 15,405 tracks (7,022 at least 50; 8,383 below 50).

The best fitted held-out ranking score was ROC-AUC **0.637** (lexical + sentiment). TF-IDF achieved F1 **0.472**, below the always-positive baseline's **0.628** at the fixed 0.5 decision threshold. A separate new-artists test gave TF-IDF ROC-AUC **0.602**. Lyrics carry modest signal, but they are insufficient for reliable popularity classification. In 768 identical-lyric groups, 1,893 tracks have conflicting labels.

See [research methods and results](docs/RESEARCH.md), [dataset provenance](docs/DATA.md), and the [publication audit](PUBLICATION_AUDIT.md).

## Repository contents

- `dashboard/`: standalone LYRIC//LAB website, deployed by the included GitHub Pages workflow.
- `src/`: the actual validated Python analysis and figure-generation scripts from the reconstruction.
- `dashboard_build/`: original scripts that generate safe feature and cutoff aggregates.
- `outputs/`: small aggregate tables and SVG figures from the validated run.
- `research/related_work.md`: conservative prior-work review.
- `tests/`: browser smoke test supplied with the dashboard package.
- `preview/`: static dashboard screenshots.

**No reconstruction notebooks exist in the audited source folder.** The original historical notebooks are omitted because they contain leakage-prone experiments and are not the source of the validated scores. This repository provides executable scripts rather than claiming notebook coverage. The included outputs were checked against the dashboard aggregates, but the full modeling run was not repeated during publication preparation.

## Reproduce the research

Use Python 3.9 and install the pinned packages in `requirements.txt`. Download `archive.zip` from the linked Kaggle page **for local use only**. Set `SPOTIFY_LYRICS_ARCHIVE` to its location, then run from the repository root:

```bash
python -m pip install -r requirements.txt
python -m nltk.downloader vader_lexicon
export SPOTIFY_LYRICS_ARCHIVE=/path/to/archive.zip
python -m src.analysis
python -m src.figures
python dashboard_build/build_aggregates.py
python dashboard_build/build_threshold_aggregates.py
```

The scripts verify the expected CSV SHA-256 before analysis. They write aggregate outputs, not lyrics, per-song predictions, embeddings or model binaries. The full model run can take time. See [reproducibility details](docs/REPRODUCIBILITY.md).

## Data and rights

The raw CSV, ZIP and lyrics are excluded. The Kaggle listing and dataset availability do not by themselves establish redistribution rights for the underlying lyrics or Spotify-derived content. No repository license has been chosen for the project code/design. This independent project is not affiliated with or endorsed by Spotify and uses no Spotify logo or album art.
