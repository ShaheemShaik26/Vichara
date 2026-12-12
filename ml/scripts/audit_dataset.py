"""Audit an ILDC dataset without assuming a schema or fabricating records."""
import argparse
import json
from pathlib import Path
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    args = parser.parse_args()
    if not args.dataset.exists():
        raise SystemExit(f"Dataset not found: {args.dataset}")
    frame = pd.read_csv(args.dataset) if args.dataset.suffix.lower() == ".csv" else pd.read_json(args.dataset, lines=True)
    report = {
        "path": str(args.dataset),
        "rows": len(frame),
        "columns": list(frame.columns),
        "missing": frame.isna().sum().to_dict(),
        "duplicate_rows": int(frame.duplicated().sum()),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
