# LYRIC//LAB publication checks

- Dashboard is visually differentiated from the chart-longevity thesis: dark purple/apricot laboratory, feature microscope, model arena, cutoff mixer and identical-lyrics paradox.
- Browser smoke checks: 11 groups across 1440×900, 1366×768 and 390×844; all passed. No page JavaScript errors or horizontal overflow during tests.
- Static source checks: `node --check` passed for `dashboard/assets/app.js`.
- Data integrity: `dashboard/data/aggregates.js` has SHA-256 `ead00c6a371c81086fd52dca8608bd829137d95ed5e893a7e0cbc1b667e2076f`, byte-identical to user-supplied prior V3 dashboard data.
- All dashboard figures are summaries, aggregate distributions or schematic examples: no raw lyrics, song-level rows or user-private content included.
- No external browser/CDN dependencies or services required to open the dashboard.
- **Not yet complete as a research-source repository:** actual audited reconstruction notebooks/scripts remain to be integrated from the author's local folder; do not represent this package as fully reproducible.
- No website deployed and no new GitHub repository created by packaging this archive.
