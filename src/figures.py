"""Small standalone SVG charts from aggregate outputs only."""

import json
from pathlib import Path
from xml.sax.saxutils import escape

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "outputs" / "tables"
FIGURES = ROOT / "outputs" / "figures"


def svg(title, bars, ylabel, ymax, filename):
    width, height = 840, 410
    left, top, chart_width, chart_height = 90, 55, 710, 260
    slot = chart_width / len(bars)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-label="{escape(title)}">',
             '<rect width="100%" height="100%" fill="white"/>',
             f'<text x="{width/2}" y="30" text-anchor="middle" font-family="sans-serif" font-size="21" fill="#243647">{escape(title)}</text>',
             f'<line x1="{left}" x2="{left}" y1="{top}" y2="{top+chart_height}" stroke="#6b7785"/>',
             f'<line x1="{left}" x2="{left+chart_width}" y1="{top+chart_height}" y2="{top+chart_height}" stroke="#6b7785"/>']
    for tick in range(5):
        value = ymax * tick / 4
        y = top + chart_height * (1 - tick / 4)
        tick_label = f"{value:,.0f}" if ymax > 1 else f"{value:.2f}"
        parts.append(f'<text x="{left-10}" y="{y+4:.1f}" text-anchor="end" font-family="sans-serif" font-size="12" fill="#52606d">{tick_label}</text>')
        if tick:
            parts.append(f'<line x1="{left}" x2="{left+chart_width}" y1="{y:.1f}" y2="{y:.1f}" stroke="#e7edf2"/>')
    colors = ["#4f7897", "#d29142"]
    for i, (label, values) in enumerate(bars):
        center = left + slot * (i + .5)
        bar_width = min(38, slot / (len(values) + 1))
        for j, value in enumerate(values):
            x = center + (j - (len(values)-1)/2) * (bar_width+3) - bar_width/2
            bar_height = chart_height * value / ymax
            y = top + chart_height - bar_height
            parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_width:.1f}" height="{bar_height:.1f}" fill="{colors[j]}"/>')
            bar_label = f"{value:,.0f}" if ymax > 1 else f"{value:.3f}"
            parts.append(f'<text x="{x+bar_width/2:.1f}" y="{max(top+12,y-6):.1f}" text-anchor="middle" font-family="sans-serif" font-size="11" fill="#243647">{bar_label}</text>')
        parts.append(f'<text x="{center:.1f}" y="{top+chart_height+26}" text-anchor="middle" font-family="sans-serif" font-size="12" fill="#243647">{escape(label)}</text>')
    parts.append(f'<text x="18" y="{top+chart_height/2}" transform="rotate(-90 18 {top+chart_height/2})" text-anchor="middle" font-family="sans-serif" font-size="13" fill="#243647">{escape(ylabel)}</text>')
    if any(len(values) == 2 for _, values in bars):
        parts.append('<rect x="282" y="374" width="12" height="12" fill="#4f7897"/><text x="300" y="385" font-family="sans-serif" font-size="12">Training CV mean</text>')
        parts.append('<rect x="475" y="374" width="12" height="12" fill="#d29142"/><text x="493" y="385" font-family="sans-serif" font-size="12">Final test</text>')
    parts.append('</svg>')
    (FIGURES / filename).write_text("\n".join(parts) + "\n")


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    audit = json.loads((TABLES / "data_audit.json").read_text())
    results = pd.read_csv(TABLES / "model_results.csv")
    counts = audit["cohort_class_counts"]
    svg("English analysis cohort class balance",
        [("Below 50", [counts["False"]]), ("50 or above", [counts["True"]])],
        "Tracks", 9000, "class_balance.svg")
    labels = {"prevalence": "Majority", "all_positive": "All positive",
              "lexical_sentiment": "Lexical + sentiment", "tfidf": "TF-IDF",
              "tfidf_svd": "TF-IDF + SVD"}
    svg("Lyrics-only F1 comparison",
        [(labels[r.model], [r.cv_f1_mean, r.test_f1]) for r in results.itertuples()],
        "F1", 1, "model_f1.svg")


if __name__ == "__main__":
    main()
