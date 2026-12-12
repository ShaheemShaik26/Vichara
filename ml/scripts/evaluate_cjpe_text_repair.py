"""Compare raw and conservative exact-token repairs on ILDC_multi validation.

Run from the repository root:
python ml/scripts/evaluate_cjpe_text_repair.py

Only multi_train and multi_dev are loaded. The official test split is not read.
"""
import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


REPAIR_MAP = {
    "companyrt": "court",
    "companystitution": "constitution",
    "companyviction": "conviction",
    "companytract": "contract",
    "companyld": "could",
    "companynected": "connected",
    "companyduct": "conduct",
}
REPAIR_PATTERNS = {
    token: re.compile(rf"\b{re.escape(token)}\b", re.IGNORECASE)
    for token in REPAIR_MAP
}


def normalized_hash(text):
    normalized = re.sub(r"\s+", " ", str(text)).strip().casefold()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def load_split(split_name):
    dataset = load_dataset(
        "Exploration-Lab/IL-TUR",
        "cjpe",
        split=split_name,
        revision="script",
        trust_remote_code=True,
    )
    labels = list(dataset.features["label"].names)
    if labels != ["REJECTED", "ACCEPTED"]:
        raise ValueError(f"Unexpected CJPE label mapping: {labels}")
    rows = []
    for row in dataset:
        text = row.get("text")
        label = row.get("label")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Missing/blank text in {split_name} row {row.get('id')!r}.")
        if not isinstance(label, (int, np.integer)) or not 0 <= int(label) < len(labels):
            raise ValueError(f"Invalid label in {split_name} row {row.get('id')!r}.")
        rows.append(
            {
                "id": str(row.get("id", "")),
                "text": text,
                "label": labels[int(label)],
            }
        )
    return rows, labels


def repair_split(rows):
    repaired_texts = []
    occurrence_counts = Counter()
    changed_documents = 0
    for row in rows:
        text = row["text"]
        repaired = text
        for token, pattern in REPAIR_PATTERNS.items():
            matches = pattern.findall(repaired)
            occurrence_counts[token] += len(matches)
            if matches:
                replacement = REPAIR_MAP[token]
                repaired = pattern.sub(replacement, repaired)
        changed_documents += int(repaired != text)
        repaired_texts.append(repaired)
    return repaired_texts, {
        "changed_document_count": changed_documents,
        "token_occurrences_repaired": dict(occurrence_counts),
        "total_token_occurrences_repaired": int(sum(occurrence_counts.values())),
    }


def evaluate_candidate(train_texts, train_labels, dev_texts, dev_labels, class_order, seed):
    vectorizer = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        max_features=50_000,
        min_df=2,
        sublinear_tf=True,
        dtype=np.float32,
    )
    x_train = vectorizer.fit_transform(train_texts)
    x_dev = vectorizer.transform(dev_texts)
    model = LogisticRegression(
        max_iter=2000,
        C=1.0,
        class_weight="balanced",
        random_state=seed,
    )
    model.fit(x_train, train_labels)
    predictions = model.predict(x_dev)
    return {
        "accuracy": float(accuracy_score(dev_labels, predictions)),
        "macro_f1": float(
            f1_score(
                dev_labels,
                predictions,
                labels=class_order,
                average="macro",
                zero_division=0,
            )
        ),
        "weighted_f1": float(
            f1_score(
                dev_labels,
                predictions,
                labels=class_order,
                average="weighted",
                zero_division=0,
            )
        ),
        "confusion_matrix": confusion_matrix(
            dev_labels, predictions, labels=class_order
        ).tolist(),
        "classification_report": classification_report(
            dev_labels,
            predictions,
            labels=class_order,
            output_dict=True,
            zero_division=0,
        ),
        "vocabulary_size": int(x_train.shape[1]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("storage/experiment_results/cjpe_text_repair_ablation.json"),
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(
            f"{args.output} already exists. Choose another --output or pass --overwrite."
        )

    train_rows, class_order = load_split("multi_train")
    dev_rows, dev_class_order = load_split("multi_dev")
    if class_order != dev_class_order:
        raise ValueError("Train and validation label mappings differ.")
    train_ids = {row["id"] for row in train_rows if row["id"]}
    dev_ids = {row["id"] for row in dev_rows if row["id"]}
    if train_ids & dev_ids:
        raise ValueError("ID overlap between multi_train and multi_dev.")
    train_hashes = {normalized_hash(row["text"]) for row in train_rows}
    dev_hashes = {normalized_hash(row["text"]) for row in dev_rows}
    if train_hashes & dev_hashes:
        raise ValueError("Exact normalized-text overlap between train and validation.")

    raw_train_texts = [row["text"] for row in train_rows]
    raw_dev_texts = [row["text"] for row in dev_rows]
    repaired_train_texts, train_repair_counts = repair_split(train_rows)
    repaired_dev_texts, dev_repair_counts = repair_split(dev_rows)
    train_labels = [row["label"] for row in train_rows]
    dev_labels = [row["label"] for row in dev_rows]

    results = {
        "experiment": "cjpe-exact-token-repair-ablation",
        "dataset": "Exploration-Lab/IL-TUR",
        "config": "cjpe",
        "dataset_revision": "script",
        "splits": {
            "train": "multi_train",
            "validation": "multi_dev",
            "train_rows": len(train_rows),
            "validation_rows": len(dev_rows),
            "id_overlap": 0,
            "exact_normalized_text_overlap": 0,
        },
        "test_usage": {
            "official_test_split_loaded_or_read": False,
            "predictions_or_metrics_computed": False,
            "used_for_selection": False,
        },
        "source_trace": {
            "vichara_preprocessing": (
                "Repository search found no transformation that creates these "
                "company-prefixed tokens."
            ),
            "dataset_builder": (
                "The inspected IL-TUR builder yields row['text'] unchanged; the "
                "corruption is already present in the supplied text. Its upstream "
                "creation step is not identified."
            ),
        },
        "repair_hypotheses": REPAIR_MAP,
        "repair_scope": (
            "Case-insensitive exact whole-token replacements only; no global "
            "substring substitutions, stemming, or other text normalization."
        ),
        "repair_counts": {
            "multi_train": train_repair_counts,
            "multi_dev": dev_repair_counts,
        },
        "model": {
            "vectorizer": {
                "type": "word TF-IDF",
                "ngram_range": [1, 2],
                "max_features": 50000,
                "min_df": 2,
                "sublinear_tf": True,
                "fit_scope": "multi_train independently within each arm",
            },
            "classifier": {
                "type": "LogisticRegression",
                "C": 1.0,
                "class_weight": "balanced",
                "max_iter": 2000,
                "seed": args.seed,
            },
            "class_order": class_order,
        },
        "results": {},
        "limitations": [
            "The seven replacement mappings are lexical hypotheses, not confirmed source intent.",
            "A validation ablation does not establish an independent generalization gain.",
            "The model, threshold, checkpoint, and application default are unchanged.",
        ],
    }
    results["results"]["raw"] = evaluate_candidate(
        raw_train_texts,
        train_labels,
        raw_dev_texts,
        dev_labels,
        class_order,
        args.seed,
    )
    results["results"]["exact_token_repair"] = evaluate_candidate(
        repaired_train_texts,
        train_labels,
        repaired_dev_texts,
        dev_labels,
        class_order,
        args.seed,
    )
    results["delta_repaired_minus_raw"] = {
        metric: results["results"]["exact_token_repair"][metric]
        - results["results"]["raw"][metric]
        for metric in ("accuracy", "macro_f1", "weighted_f1")
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "raw": {
                    metric: results["results"]["raw"][metric]
                    for metric in ("accuracy", "macro_f1", "weighted_f1")
                },
                "exact_token_repair": {
                    metric: results["results"]["exact_token_repair"][metric]
                    for metric in ("accuracy", "macro_f1", "weighted_f1")
                },
                "delta_repaired_minus_raw": results["delta_repaired_minus_raw"],
                "official_test_scored": False,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
