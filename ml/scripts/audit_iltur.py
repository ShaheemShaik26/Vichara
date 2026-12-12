"""Audit the IL-TUR Hub dataset and save a factual schema/report.

This script intentionally does not assume raw field names or label encodings.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from datasets import load_dataset


REPO = "Exploration-Lab/IL-TUR"


def flatten_text(value):
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return " ".join(flatten_text(item) for item in value.values() if item is not None)
    if isinstance(value, (list, tuple)):
        return " ".join(flatten_text(item) for item in value if item is not None)
    return ""


def has_missing(value):
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, dict):
        return all(has_missing(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return len(value) == 0 or all(has_missing(item) for item in value)
    return False


def summarize_split(split):
    columns = list(split.column_names)
    missing = {name: sum(has_missing(row[name]) for row in split) for name in columns}
    label_counts = None
    if "label" in columns:
        label_feature = split.features["label"]
        label_names = getattr(label_feature, "names", None)
        values = []
        for row in split:
            label = row["label"]
            if label is None:
                values.append("<NULL>")
            elif label_names is not None:
                values.append(label_names[int(label)])
            else:
                values.append(str(label))
        label_counts = dict(Counter(values))
    ids = [row["id"] for row in split if "id" in row and row["id"] is not None]
    text_lengths = [len(flatten_text(row.get("text")).split()) for row in split]
    return {
        "rows": len(split),
        "columns": columns,
        "missing_null_or_blank": missing,
        "duplicate_ids": len(ids) - len(set(ids)),
        "label_counts": label_counts,
        "text_words": {
            "average": round(sum(text_lengths) / len(text_lengths), 2) if text_lengths else 0,
            "maximum": max(text_lengths, default=0),
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default=REPO)
    parser.add_argument("--configs", nargs="+", default=["cjpe"])
    parser.add_argument("--output", type=Path, default=Path("ml/data/external/IL-TUR/audit.json"))
    args = parser.parse_args()

    report = {"repo": args.repo, "configs": {}}
    for config in args.configs:
        try:
            dataset = load_dataset(
                args.repo,
                config,
                revision="script",
                trust_remote_code=True,
            )
        except Exception as exc:
            report["configs"][config] = {
                "status": "unavailable",
                "error": f"{type(exc).__name__}: {exc}",
            }
            continue

        report["configs"][config] = {
            "status": "loaded",
            "splits": {name: summarize_split(split) for name, split in dataset.items()},
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
