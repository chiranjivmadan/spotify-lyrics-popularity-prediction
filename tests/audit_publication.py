"""Check the public release against the saved, aggregate-only reconstruction."""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import math
import re
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_AGGREGATE_SHA256 = "ead00c6a371c81086fd52dca8608bd829137d95ed5e893a7e0cbc1b667e2076f"


class LocalReferences(HTMLParser):
    def __init__(self):
        super().__init__()
        self.references = []

    def handle_starttag(self, tag, attrs):
        for name, value in attrs:
            if name in {"href", "src"} and value and not value.startswith(("#", "http:", "https:", "mailto:", "data:")):
                self.references.append(value)


def main():
    aggregate_bytes = (ROOT / "dashboard/data/aggregates.js").read_bytes()
    assert hashlib.sha256(aggregate_bytes).hexdigest() == EXPECTED_AGGREGATE_SHA256
    aggregate = json.loads(aggregate_bytes.decode().split(" = ", 1)[1].rstrip(";\n"))
    audit = json.loads((ROOT / "outputs/tables/data_audit.json").read_text())
    evaluation = json.loads((ROOT / "outputs/tables/evaluation.json").read_text())
    with (ROOT / "outputs/tables/model_results.csv").open() as source:
        models = {row["model"]: row for row in csv.DictReader(source)}

    expected_counts = {
        "original_rows": audit["original_rows"],
        "cohort_rows": audit["cohort_rows"],
        "below_50": audit["cohort_class_counts"]["False"],
        "at_least_50": audit["cohort_class_counts"]["True"],
        "conflicting_lyric_groups": audit["cohort_lyric_groups_with_conflicting_labels"],
        "tracks_in_conflicting_groups": audit["cohort_rows_in_conflicting_lyric_groups"],
    }
    for key, value in expected_counts.items():
        assert aggregate["audit"][key] == value, key
    for key in ("seed", "cv_folds", "primary_train_rows", "primary_test_rows", "artist_group_test_rows"):
        assert aggregate["evaluation"][key] == evaluation[key], key
    assert aggregate["evaluation"]["selected_model"] == evaluation["selected_model_by_cv_f1"]
    for key, value in aggregate["evaluation"]["artist_group_metrics"].items():
        assert math.isclose(value, evaluation["artist_group_metrics"][key], abs_tol=1e-12), key
    for name, model in aggregate["models"].items():
        for scope in ("test", "cv"):
            for metric, value in model[scope].items():
                field = f"{scope}_{metric}" + ("_mean" if scope == "cv" else "")
                assert math.isclose(value, float(models[name][field]), abs_tol=1e-12), (name, field)

    with (ROOT / "outputs/dashboard/feature_distributions.csv").open() as source:
        features = list(csv.DictReader(source))
    with (ROOT / "outputs/dashboard/threshold_cv.csv").open() as source:
        thresholds = list(csv.DictReader(source))
    assert len(aggregate["features"]) == len(features) == 84
    assert len(aggregate["thresholds"]) == len(thresholds) == 19
    for displayed, saved in zip(aggregate["features"], features):
        for key, value in displayed.items():
            column = {"order": "bin_order", "pct": "share_pct"}.get(key, key)
            if isinstance(value, (int, float)):
                assert math.isclose(value, float(saved[column]), abs_tol=1e-5), key
            else:
                assert str(value) == saved[column], key
    for displayed, saved in zip(aggregate["thresholds"], thresholds):
        for key, value in displayed.items():
            assert math.isclose(value, float(saved[key]), abs_tol=1e-9), key

    refs = LocalReferences()
    refs.feed((ROOT / "dashboard/index.html").read_text())
    for ref in refs.references:
        assert (ROOT / "dashboard" / ref).is_file(), ref

    for path in ROOT.rglob("*"):
        if not path.is_file() or ".git" in path.parts:
            continue
        relative = str(path.relative_to(ROOT)).lower()
        assert path.stat().st_size < 500_000, relative
        assert not any(token in relative for token in ("spotify_songs.csv", "archive.zip", ".ds_store", ".env", "__pycache__", ".pkl", ".npy", ".ipynb")), relative
        if path.suffix == ".py":
            ast.parse(path.read_text(), filename=str(path))
        if path.suffix in {".md", ".py", ".js", ".css", ".html", ".json", ".csv", ".yml", ".txt"}:
            content = path.read_text()
            assert not re.search(r"/(?:Users|home|private/tmp)/[^\s\"']+", content), relative
            assert not re.search(r"(?i)(?:ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})", content), relative
    print("Publication audit PASS: aggregate values, references, syntax, files and safety")


if __name__ == "__main__":
    main()
