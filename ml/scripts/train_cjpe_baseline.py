"""Train a reproducible TF-IDF/Logistic Regression CJPE baseline.

Run only after IL-TUR access is available:
python ml/scripts/train_cjpe_baseline.py --model-out storage/checkpoints/cjpe_tfidf.joblib
"""
import argparse
import json
from pathlib import Path
from collections import Counter

import joblib
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score


TEXT_CANDIDATES = ("text", "judgment", "judgement", "document", "facts", "case_text", "input")
LABEL_CANDIDATES = ("label", "outcome", "judgment_label", "judgement_label", "class_label")


def find_column(names, candidates):
    for candidate in candidates:
        if candidate in names:
            return candidate
    raise KeyError(
        f"Could not identify a column from {candidates}. Available columns: {names}"
    )


def rows_to_xy(split, text_column, label_column, class_names=None):
    rows = [row for row in split if row[text_column] is not None and row[label_column] is not None]
    texts = [str(row[text_column]).strip() for row in rows]
    if class_names:
        labels = [class_names[int(row[label_column])] for row in rows]
    else:
        labels = [str(row[label_column]).strip() for row in rows]
    usable = [(text, label) for text, label in zip(texts, labels) if text and label]
    if not usable:
        raise ValueError("No usable text/label rows remain after preserving missing records.")
    return [item[0] for item in usable], [item[1] for item in usable]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="Exploration-Lab/IL-TUR")
    parser.add_argument("--config", default="cjpe")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model-out", type=Path, default=Path("storage/checkpoints/prediction/cjpe_tfidf.joblib"))
    parser.add_argument("--metrics-out", type=Path, default=Path("storage/experiment_results/cjpe_tfidf.json"))
    args = parser.parse_args()

    dataset = load_dataset(
        args.repo,
        args.config,
        revision="script",
        trust_remote_code=True,
    )
    available_splits = set(dataset.keys())
    train_name = "single_train" if "single_train" in available_splits else "train"
    dev_name = "single_dev" if "single_dev" in available_splits else "validation"
    test_name = "test"
    if train_name not in dataset or dev_name not in dataset or test_name not in dataset:
        raise KeyError(f"Could not find the expected splits. Available: {sorted(available_splits)}")

    names = set(dataset[train_name].column_names)
    text_column = find_column(names, TEXT_CANDIDATES)
    label_column = find_column(names, LABEL_CANDIDATES)
    label_feature = dataset[train_name].features[label_column]
    class_names = getattr(label_feature, "names", None)

    x_train, y_train = rows_to_xy(dataset[train_name], text_column, label_column, class_names)
    x_dev, y_dev = rows_to_xy(dataset[dev_name], text_column, label_column, class_names)
    x_test, y_test = rows_to_xy(dataset[test_name], text_column, label_column, class_names)

    vectorizer = TfidfVectorizer(max_features=50000, ngram_range=(1, 2), sublinear_tf=True)
    x_train_tfidf = vectorizer.fit_transform(x_train)
    x_dev_tfidf = vectorizer.transform(x_dev)
    x_test_tfidf = vectorizer.transform(x_test)

    model = LogisticRegression(max_iter=2000, random_state=args.seed, class_weight="balanced")
    model.fit(x_train_tfidf, y_train)
    dev_predictions = model.predict(x_dev_tfidf)
    test_predictions = model.predict(x_test_tfidf)

    metrics = {
        "experiment": "cjpe-tfidf-logistic-regression",
        "dataset": args.repo,
        "config": args.config,
        "text_column": text_column,
        "label_column": label_column,
        "seed": args.seed,
        "train_rows": len(x_train),
        "dev_rows": len(x_dev),
        "test_rows": len(x_test),
        "dev_accuracy": float(accuracy_score(y_dev, dev_predictions)),
        "dev_macro_f1": float(f1_score(y_dev, dev_predictions, average="macro")),
        "test_accuracy": float(accuracy_score(y_test, test_predictions)),
        "test_macro_f1": float(f1_score(y_test, test_predictions, average="macro")),
        "test_weighted_f1": float(f1_score(y_test, test_predictions, average="weighted")),
        "test_confusion_matrix": confusion_matrix(y_test, test_predictions, labels=model.classes_).tolist(),
        "test_class_order": list(model.classes_),
        "train_label_counts": dict(Counter(y_train)),
        "dev_label_counts": dict(Counter(y_dev)),
        "test_label_counts": dict(Counter(y_test)),
        "test_report": classification_report(y_test, test_predictions, output_dict=True),
        "prediction_setting": "retrospective_full_judgment",
        "limitations": [
            "The supplied CJPE text is a full judgment and can include outcome language; this is a retrospective benchmark, not prospective pre-judgment prediction.",
            "Use expert split for explanation evaluation only; it is not used for classifier fitting or threshold selection.",
        ],
    }

    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"vectorizer": vectorizer, "model": model, "text_column": text_column, "label_column": label_column}, args.model_out)
    args.metrics_out.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
