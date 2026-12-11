# Dataset, provenance and public-release boundary

The historical source was identified as [Muhammad Nakhaee, *Audio features and lyrics of Spotify songs*](https://www.kaggle.com/datasets/imuhammad/audio-features-and-lyrics-of-spotify-songs). It contains a `spotify_songs.csv` dataset with recorded Spotify-related popularity, song metadata, lyrics, language and audio features.

The data source does not establish that the dataset publisher grants redistribution rights for original song lyrics or the CSV. **Do not commit the original CSV, verbatim lyrics or scraped song texts.** Link to the publisher so readers can obtain the source under the terms applicable to them.

The public dashboard contains **only model metric summaries and feature-distribution aggregates**, no original individual lyric records. Neither a Spotify logo nor licensed Spotify branding has been used.

For research reproduction, download the dataset yourself and place it in an ignored local data path, then run only the author's audited reconstruction scripts. Confirm that the input file matches the recorded dataset hash/provenance before comparing outputs. Do not use the historical leakage-prone notebooks as scientific evidence.
