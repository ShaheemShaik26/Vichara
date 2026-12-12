"""Validation-first strong sparse-text benchmark for CJPE.

Run from the repository root:
python ml/scripts/train_cjpe_strong_experiment.py

This script compares word and character TF-IDF representations before it
iterates the official test split. The test split is evaluated exactly once,
after validation selection and final refitting.
"""
import argparse
import hashlib
import json
import re
import warnings
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from datasets import load_dataset
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC


REPAIR_MAP = {
    "companyrt": "court",
    "companystitution": "constitution",
    "companyviction": "conviction",
    "companytract": "contract",
    "companyld": "could",
    "companynected": "connected",
    "companyduct": "conduct",
}


def normalize_text(text):
    return re.sub(r"\s+", " ", str(text)).strip().casefold()


def repair_text(text):
    pattern = re.compile(
        r"\b(" + "|".join(sorted(REPAIR_MAP, key=len, reverse=True)) + r")\b",
        flags=re.IGNORECASE,
    )
    return pattern.sub(lambda match: REPAIR_MAP[match.group(0).casefold()], str(text))


def extract_rows(split, label_names):
    rows = []
    dropped = 0
    for row in split:
        text = row.get("text")
        label = row.get("label")
        if text is None or label is None or not str(text).strip():
            dropped += 1
            continue
        rows.append({
            "id": str(row.get("id", "")),
            "text": str(text).strip(),
            "label": label_names[int(label)],
        })
    return rows, dropped


def texts(rows, repaired=False):
    return [repair_text(row["text"]) if repaired else row["text"] for row in rows]


def text_hash(text):
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


def overlap(left, right):
    left_ids = {row["id"] for row in left if row["id"]}
    right_ids = {row["id"] for row in right if row["id"]}
    left_hashes = {text_hash(row["text"]) for row in left}
    right_hashes = {text_hash(row["text"]) for row in right}
    return {
        "id_overlap": len(left_ids & right_ids),
        "exact_normalized_text_overlap": len(left_hashes & right_hashes),
    }


def labels(rows):
    return np.asarray([row["label"] for row in rows], dtype=object)


def summarize(y_true, y_pred, class_order):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=class_order, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=class_order, average="weighted", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=class_order).tolist(),
        "classification_report": classification_report(
            y_true, y_pred, labels=class_order, output_dict=True, zero_division=0
        ),
    }


def word_vectorizer(ngram_range=(1, 2), max_features=100_000):
    return TfidfVectorizer(
        analyzer="word",
        ngram_range=ngram_range,
        max_features=max_features,
        min_df=2,
        sublinear_tf=True,
        dtype=np.float32,
    )


def char_vectorizer(ngram_range=(3, 5), max_features=100_000):
    return TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=ngram_range,
        max_features=max_features,
        min_df=2,
        sublinear_tf=True,
        dtype=np.float32,
    )


def combined_vectorizer():
    return FeatureUnion([
        ("word", word_vectorizer((1, 2), 40_000)),
        ("char", char_vectorizer((3, 5), 40_000)),
    ])


def make_model(name, seed):
    if name.startswith("word_logistic"):
        return LogisticRegression(
            C=1.0 if name.endswith("c1") else 0.5,
            class_weight="balanced",
            max_iter=3000,
            solver="liblinear",
            random_state=seed,
        )
    if name == "word_linear_svc_c1":
        return LinearSVC(C=1.0, class_weight="balanced", max_iter=5000, random_state=seed)
    if name == "char_logistic_c1":
        return LogisticRegression(
            C=1.0,
            class_weight="balanced",
            max_iter=3000,
            solver="liblinear",
            random_state=seed,
        )
    if name == "combined_sgd_alpha1e-5":
        return SGDClassifier(
            loss="log_loss",
            alpha=1e-5,
            class_weight="balanced",
            max_iter=2000,
            tol=1e-3,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=5,
            random_state=seed,
            average=True,
        )
    raise ValueError(f"Unknown candidate: {name}")


def bootstrap_intervals(y_true, y_pred, class_order, seed, samples):
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(y_true), size=(samples, len(y_true)))
    sampled_true = y_true[indices]
    sampled_pred = y_pred[indices]
    accuracy = np.mean(sampled_true == sampled_pred, axis=1)
    f1_values = []
    for class_name in class_order:
        true_positive = np.sum((sampled_true == class_name) & (sampled_pred == class_name), axis=1)
        actual = np.sum(sampled_true == class_name, axis=1)
        predicted = np.sum(sampled_pred == class_name, axis=1)
        denominator = actual + predicted
        f1_values.append(np.divide(
            2 * true_positive,
            denominator,
            out=np.zeros(samples, dtype=np.float64),
            where=denominator != 0,
        ))
    macro_f1 = np.mean(np.stack(f1_values, axis=1), axis=1)
    return {
        "method": "non-stratified bootstrap over official test examples",
        "samples": samples,
        "seed": seed,
        "confidence_level": 0.95,
        "accuracy": np.percentile(accuracy, [2.5, 97.5]).tolist(),
        "macro_f1": np.percentile(macro_f1, [2.5, 97.5]).tolist(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="Exploration-Lab/IL-TUR")
    parser.add_argument("--config", default="cjpe")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--model-out", type=Path, default=Path("storage/checkpoints/prediction/cjpe_strong_best.joblib"))
    parser.add_argument("--metrics-out", type=Path, default=Path("storage/experiment_results/cjpe_strong_experiment.json"))
    args = parser.parse_args()
    if args.model_out.exists() or args.metrics_out.exists():
        raise FileExistsError("Strong experiment outputs already exist; choose new output paths.")

    dataset = load_dataset(args.repo, args.config, revision="script", trust_remote_code=True)
    required = {"multi_train", "multi_dev", "test"}
    if not required.issubset(dataset.keys()):
        raise KeyError(f"Missing required splits: {sorted(required - set(dataset.keys()))}")

    label_names = list(dataset["multi_train"].features["label"].names)
    train_rows, train_dropped = extract_rows(dataset["multi_train"], label_names)
    dev_rows, dev_dropped = extract_rows(dataset["multi_dev"], label_names)
    train_dev_overlap = overlap(train_rows, dev_rows)
    if train_dev_overlap["id_overlap"] or train_dev_overlap["exact_normalized_text_overlap"]:
        raise ValueError(f"Train/validation leakage detected: {train_dev_overlap}")

    y_train = labels(train_rows)
    y_dev = labels(dev_rows)
    candidate_specs = [
        ("word_unigram_bigram_logistic_c1", "raw", "word", "word_logistic_c1"),
        ("word_unigram_bigram_logistic_c05", "raw", "word", "word_logistic_c05"),
        ("word_unigram_bigram_linear_svc_c1", "raw", "word", "word_linear_svc_c1"),
        ("repaired_word_logistic_c1", "repaired", "word", "word_logistic_c1"),
    ]

    candidates = []
    for candidate, preprocessing, representation, model_name in candidate_specs:
        print(f"Training {candidate}", flush=True)
        if representation == "word":
            vectorizer = word_vectorizer((1, 2), 100_000)
        elif representation == "char":
            vectorizer = char_vectorizer((3, 5), 30_000)
        else:
            vectorizer = combined_vectorizer()
        train_text = texts(train_rows, preprocessing == "repaired")
        dev_text = texts(dev_rows, preprocessing == "repaired")
        x_train = vectorizer.fit_transform(train_text)
        x_dev = vectorizer.transform(dev_text)
        model = make_model(model_name, args.seed)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(x_train, y_train)
        predictions = model.predict(x_dev)
        metrics = summarize(y_dev, predictions, label_names)
        convergence = [
            str(warning.message) for warning in caught
            if issubclass(warning.category, ConvergenceWarning)
        ]
        result = {
            "candidate": candidate,
            "preprocessing": preprocessing,
            "representation": representation,
            "model": model_name,
            "converged_without_warning": not convergence,
            "convergence_warnings": convergence,
            **metrics,
        }
        candidates.append(result)
        print(
            f"{candidate}: validation accuracy={metrics['accuracy']:.4f}, "
            f"macro_F1={metrics['macro_f1']:.4f}",
            flush=True,
        )

    selected = max(candidates, key=lambda row: (row["macro_f1"], row["accuracy"]))
    print(f"Selected on validation only: {selected['candidate']}", flush=True)
    selected_spec = next(item for item in candidate_specs if item[0] == selected["candidate"])
    _, preprocessing, representation, model_name = selected_spec

    combined_rows = train_rows + dev_rows
    combined_text = texts(combined_rows, preprocessing == "repaired")
    if representation == "word":
        final_vectorizer = word_vectorizer((1, 2), 100_000)
    elif representation == "char":
        final_vectorizer = char_vectorizer((3, 5), 100_000)
    else:
        final_vectorizer = combined_vectorizer()
    x_combined = final_vectorizer.fit_transform(combined_text)
    final_model = make_model(model_name, args.seed)
    final_model.fit(x_combined, labels(combined_rows))

    test_rows, test_dropped = extract_rows(dataset["test"], label_names)
    test_text = texts(test_rows, preprocessing == "repaired")
    test_overlap = overlap(combined_rows, test_rows)
    if test_overlap["id_overlap"] or test_overlap["exact_normalized_text_overlap"]:
        raise ValueError(f"Train/dev/test leakage detected: {test_overlap}")
    x_test = final_vectorizer.transform(test_text)
    y_test = labels(test_rows)
    test_predictions = final_model.predict(x_test)
    test_metrics = summarize(y_test, test_predictions, label_names)
    test_metrics["bootstrap_95_percent_confidence_intervals"] = bootstrap_intervals(
        y_test, test_predictions, label_names, args.seed, args.bootstrap_samples
    )

    metrics = {
        "experiment": "cjpe-validation-selected-strong-sparse",
        "dataset": args.repo,
        "config": args.config,
        "dataset_revision": "script",
        "training_regime": "ILDC_multi",
        "seed": args.seed,
        "label_order": label_names,
        "split_rows": {
            "multi_train": len(dataset["multi_train"]),
            "multi_dev": len(dataset["multi_dev"]),
            "test": len(dataset["test"]),
        },
        "usable_rows": {
            "multi_train": len(train_rows),
            "multi_dev": len(dev_rows),
            "test": len(test_rows),
        },
        "dropped_missing_or_blank_text_or_label": {
            "multi_train": train_dropped,
            "multi_dev": dev_dropped,
            "test": test_dropped,
        },
        "leakage_audit": {
            "multi_train_vs_multi_dev": train_dev_overlap,
            "train_plus_dev_vs_test": test_overlap,
        },
        "selection_protocol": {
            "primary_metric": "validation macro_f1",
            "tie_breaker": "validation accuracy",
            "preprocessing_fit_scope": "multi_train only",
            "final_fit_scope": "multi_train + multi_dev after selection",
            "candidates": candidates,
            "selected_candidate": selected["candidate"],
            "selected_validation_metrics": selected,
        },
        "test_metrics": {
            **test_metrics,
            "class_order": label_names,
        },
        "limitations": [
            "Full judgment text may contain outcome language and remains retrospective.",
            "Exact source-token repair is a heuristic ablation, not proven upstream data correction.",
            "A local CPU-only sparse benchmark may not match a paper GPU transformer architecture.",
            "Candidate selection used only multi_dev; test was read once after selection.",
        ],
    }

    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "vectorizer": final_vectorizer,
        "model": final_model,
        "representation": representation,
        "preprocessing": preprocessing,
        "repair_map": REPAIR_MAP,
        "selected_candidate": selected["candidate"],
        "label_order": label_names,
        "model_version": "cjpe-validation-selected-strong-sparse-v1",
        "text_column": "text",
        "label_column": "label",
    }, args.model_out)
    args.metrics_out.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
