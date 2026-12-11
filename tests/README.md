# Browser checks

The dashboard was tested in Chromium at 1440 × 900, 1366 × 768 and 390 × 844. Interaction groups tested: intuition choice; feature family; feature bin selection; model metric; model choice; reveal panel; slider high/low; gauges; identical-lyrics illustration control; methodology disclosure; and no horizontal overflow/JS exceptions.

To repeat the browser test locally after installing `playwright` and Chromium:

```bash
pip install playwright
python -m playwright install chromium
python tests/browser_smoke.py
```

This test inlines the CSS and JS into an otherwise exact copy of `dashboard/index.html` for environments where navigation to `file://` or localhost is blocked. It **tests the included code**, but does not independently verify public CDN delivery or website hosting.
