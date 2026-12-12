"""Compare compact TF-IDF classifiers on ILDC_multi, then test the winner once.

Run from the repository root:
python ml/scripts/train_cjpe_multi_experiment.py
"""
import argparse
import gc
import hashlib
import json
import re
import time
import warnings
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


TEXT_COLUMN = "text"
LABEL_COLUMN = "label"
ID_COLUMN = "id"
WORD_SETTINGS = {
    "analyzer": "word",
    "max_features": 35_000,
    "min_df": 2,
    "sublinear_tf": True,
    "dtype": np.float32,
}


def extract_rows(split, label_names):
    rows = []
    dropped = 0
    for row in split:
        text = row[TEXT_COLUMN]
        label = row[LABEL_COLUMN]
        if text is None or label is None or not str(text).strip():
            dropped += 1
            continue
        rows.append(
            {
                "id": str(row[ID_COLUMN]),
                "text": str(text).strip(),
                "label": label_names[int(label)],
            }
        )
    if not rows:
        raise ValueError("No usable text/label rows were found.")
    return rows, dropped


def text_fingerprint(text):
    normalized = re.sub(r"\s+", " ", text).strip().casefold()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def split_overlap(left_rows, right_rows):
    left_ids = {row["id"] for row in left_rows}
    right_ids = {row["id"] for row in right_rows}
    left_texts = {text_fingerprint(row["text"]) for row in left_rows}
    right_texts = {text_fingerprint(row["text"]) for row in right_rows}
    return {
        "id_overlap": len(left_ids & right_ids),
        "exact_text_overlap_casefolded_whitespace_normalized": len(left_texts & right_texts),
    }


def labels(rows):
    return np.asarray([row["label"] for row in rows], dtype=object)


def summarize_validation(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
        "classification_report": classification_report(
            y_true, y_pred, output_dict=True, zero_division=0
        ),
    }


def bootstrap_intervals(y_true, y_pred, class_order, seed, samples=2000):
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(y_true), size=(samples, len(y_true)))
    sampled_true = y_true[indices]
    sampled_pred = y_pred[indices]
    accuracy = np.mean(sampled_true == sampled_pred, axis=1)
    class_f1 = []
    for class_name in class_order:
        true_positive = np.sum(
            (sampled_true == class_name) & (sampled_pred == class_name), axis=1
        )
        actual = np.sum(sampled_true == class_name, axis=1)
        predicted = np.sum(sampled_pred == class_name, axis=1)
        denominator = actual + predicted
        class_f1.append(
            np.divide(
                2 * true_positive,
                denominator,
                out=np.zeros(samples, dtype=float),
                where=denominator != 0,
            )
        )
    macro_f1 = np.mean(np.stack(class_f1, axis=1), axis=1)
    return {
        "method": "non-stratified bootstrap over official test examples",
        "samples": samples,
        "seed": seed,
        "confidence_level": 0.95,
        "accuracy": np.percentile(accuracy, [2.5, 97.5]).tolist(),
        "macro_f1": np.percentile(macro_f1, [2.5, 97.5]).tolist(),
    }


def vectorizer_for(feature_mode):
    if feature_mode in {"word_unigram", "word_bigram"}:
        settings = {
            **WORD_SETTINGS,
            "ngram_range": (1, 1) if feature_mode == "word_unigram" else (1, 2),
        }
        return TfidfVectorizer(**settings)
    raise ValueError(f"Unknown feature mode: {feature_mode}")


def transform(vectorizers, rows):
    texts = [row["text"] for row in rows]
    return vectorizers.transform(texts)


def fit_vectorizers(feature_mode, rows):
    texts = [row["text"] for row in rows]
    vectorizers = vectorizer_for(feature_mode)
    vectorizers.fit(texts)
    return vectorizers


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="Exploration-Lab/IL-TUR")
    parser.add_argument("--config", default="cjpe")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--model-out",
        type=Path,
        default=Path("storage/checkpoints/prediction/cjpe_ildc_multi_best.joblib"),
    )
    parser.add_argument(
        "--metrics-out",
        type=Path,
        default=Path("storage/experiment_results/cjpe_ildc_multi_best.json"),
    )
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    args = parser.parse_args()

    dataset = load_dataset(
        args.repo,
        args.config,
        revision="script",
        trust_remote_code=True,
    )
    required_splits = {"multi_train", "multi_dev", "test"}
    if not required_splits.issubset(dataset.keys()):
        raise KeyError(
            f"Missing required splits {sorted(required_splits - set(dataset.keys()))}; "
            f"available: {sorted(dataset.keys())}"
        )
    print("Loaded CJPE dataset and confirmed required splits.", flush=True)
    if TEXT_COLUMN not in dataset["multi_train"].column_names:
        raise KeyError(f"Expected text column {TEXT_COLUMN!r}.")
    if LABEL_COLUMN not in dataset["multi_train"].column_names:
        raise KeyError(f"Expected label column {LABEL_COLUMN!r}.")
    if ID_COLUMN not in dataset["multi_train"].column_names:
        raise KeyError(f"Expected ID column {ID_COLUMN!r} for leakage checks.")
    label_names = dataset["multi_train"].features[LABEL_COLUMN].names
    if not label_names:
        raise ValueError("The CJPE label feature does not define class names.")

    train_rows, train_dropped = extract_rows(dataset["multi_train"], label_names)
    dev_rows, dev_dropped = extract_rows(dataset["multi_dev"], label_names)
    print(
        f"Prepared {len(train_rows)} train and {len(dev_rows)} validation rows.",
        flush=True,
    )
    if not set(labels(train_rows)) == set(labels(dev_rows)):
        raise ValueError("Training and validation do not contain the same classes.")
    train_dev_overlap = split_overlap(train_rows, dev_rows)
    if train_dev_overlap["id_overlap"]:
        raise ValueError(
            f"Detected {train_dev_overlap['id_overlap']} ID overlaps across multi_train "
            "and multi_dev; refusing a contaminated validation result."
        )

    y_train = labels(train_rows)
    y_dev = labels(dev_rows)
    validation_runs = []
    candidates = [
        ("word_unigram_sgd_logloss_alpha1e-5", "word_unigram", 1e-5),
        ("word_unigram_sgd_logloss_alpha1e-4", "word_unigram", 1e-4),
    ]
    started = time.monotonic()
    feature_mode = "word_unigram"
    print("Fitting the capped 35k-feature unigram vectorizer.", flush=True)
    vectorizer = fit_vectorizers(feature_mode, train_rows)
    transformed_train = transform(vectorizer, train_rows)
    transformed_dev = transform(vectorizer, dev_rows)
    print("Vectorization complete; comparing two SGD log-loss regularization values.", flush=True)
    try:
        for name, _, alpha in candidates:
            model = SGDClassifier(
                loss="log_loss",
                penalty="l2",
                alpha=alpha,
                max_iter=1000,
                tol=1e-3,
                early_stopping=True,
                validation_fraction=0.1,
                n_iter_no_change=5,
                class_weight="balanced",
                random_state=args.seed,
                average=True,
            )
            with warnings.catch_warnings(record=True) as fit_warnings:
                warnings.simplefilter("always", ConvergenceWarning)
                model.fit(transformed_train, y_train)
            validation = summarize_validation(y_dev, model.predict(transformed_dev))
            convergence_warnings = [
                str(warning.message)
                for warning in fit_warnings
                if issubclass(warning.category, ConvergenceWarning)
            ]
            validation_runs.append(
                {
                    "candidate": name,
                    "features": feature_mode,
                    "classifier": "class-balanced SGDClassifier(loss='log_loss')",
                    "alpha": alpha,
                    "max_iter": 1000,
                    "tol": 1e-3,
                    "converged_without_warning": not convergence_warnings,
                    "convergence_warnings": convergence_warnings,
                    **validation,
                }
            )
            print(
                f"Completed {name}: validation macro F1={validation['macro_f1']:.4f}, "
                f"accuracy={validation['accuracy']:.4f}.",
                flush=True,
            )
            del model
    finally:
        del transformed_train, transformed_dev, vectorizer
        gc.collect()

    # Macro F1 is the predeclared selection metric; accuracy breaks exact ties.
    selected = max(
        validation_runs,
        key=lambda result: (result["macro_f1"], result["accuracy"]),
    )
    selected_name = selected["candidate"]
    selected_feature_mode = selected["features"]

    combined_rows = train_rows + dev_rows
    print(f"Refitting selected {selected_name} on train + validation.", flush=True)
    final_vectorizers = fit_vectorizers(selected_feature_mode, combined_rows)
    final_matrix = transform(final_vectorizers, combined_rows)
    final_model = SGDClassifier(
        loss="log_loss",
        penalty="l2",
        alpha=selected["alpha"],
        max_iter=1000,
        tol=1e-3,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=5,
        class_weight="balanced",
        random_state=args.seed,
        average=True,
    )
    with warnings.catch_warnings(record=True) as final_fit_warnings:
        warnings.simplefilter("always", ConvergenceWarning)
        final_model.fit(final_matrix, labels(combined_rows))
    final_convergence_warnings = [
        str(warning.message)
        for warning in final_fit_warnings
        if issubclass(warning.category, ConvergenceWarning)
    ]

    # Test data is first read only after validation selection and final fitting.
    print(
        f"Selected {selected_name} using validation only; now evaluating official test.",
        flush=True,
    )
    test_rows, test_dropped = extract_rows(dataset["test"], label_names)
    train_test_overlap = split_overlap(combined_rows, test_rows)
    if train_test_overlap["id_overlap"]:
        raise ValueError(
            f"Detected {train_test_overlap['id_overlap']} ID overlaps across train/dev "
            "and test; refusing to publish official-test metrics."
        )
    if train_test_overlap["exact_text_overlap_casefolded_whitespace_normalized"]:
        raise ValueError(
            "Exact normalized judgment text appears in both training/validation and test; "
            "refusing to report potentially contaminated official-test metrics."
        )
    x_test = transform(final_vectorizers, test_rows)
    y_test = labels(test_rows)
    test_predictions = final_model.predict(x_test)
    class_order = sorted(set(y_test))
    test_report = classification_report(
        y_test,
        test_predictions,
        labels=class_order,
        output_dict=True,
        zero_division=0,
    )
    confusion = confusion_matrix(y_test, test_predictions, labels=class_order)
    metrics = {
        "experiment": "cjpe-ildc-multi-tfidf-validation-selected",
        "dataset": args.repo,
        "config": args.config,
        "dataset_revision": "script",
        "training_regime": "ILDC_multi",
        "seed": args.seed,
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
        "label_names_by_index": label_names,
        "label_counts": {
            "multi_train": dict(Counter(y_train)),
            "multi_dev": dict(Counter(y_dev)),
            "test": dict(Counter(y_test)),
        },
        "leakage_audit": {
            "multi_train_vs_multi_dev": train_dev_overlap,
            "train_plus_dev_vs_test": train_test_overlap,
        },
        "validation_selection": {
            "primary_metric": "macro_f1",
            "tie_breaker": "accuracy",
            "selected_candidate": selected_name,
            "selected_validation_metrics": selected,
            "all_candidates": validation_runs,
        },
        "selected_model": {
            "features": selected_feature_mode,
            "classifier": "class-balanced SGDClassifier(loss='log_loss')",
            "alpha": selected["alpha"],
            "max_iter": 1000,
            "tol": 1e-3,
            "converged_without_warning": not final_convergence_warnings,
            "convergence_warnings": final_convergence_warnings,
            "vectorizer": {
                **WORD_SETTINGS,
                "ngram_range": (1, 1)
                if selected_feature_mode == "word_unigram"
                else (1, 2),
                "dtype": "float32",
            },
            "fit_scope": "multi_train + multi_dev after validation-based selection",
            "training_seconds_including_candidate_comparison": round(
                time.monotonic() - started, 2
            ),
        },
        "test_metrics": {
            "accuracy": float(accuracy_score(y_test, test_predictions)),
            "macro_f1": float(f1_score(y_test, test_predictions, average="macro")),
            "weighted_f1": float(
                f1_score(y_test, test_predictions, average="weighted")
            ),
            "class_order": class_order,
            "confusion_matrix": confusion.tolist(),
            "classification_report": test_report,
            "bootstrap_95_percent_confidence_intervals": bootstrap_intervals(
                y_test,
                test_predictions,
                class_order,
                args.seed,
                args.bootstrap_samples,
            ),
        },
        "prediction_setting": "retrospective_full_judgment",
        "comparison_caveats": [
            "The existing single_train baseline used 5,082 training and 2,511 validation examples; this experiment uses the larger ILDC_multi regime and is not a controlled architecture-only comparison.",
            "The official test set is shared with earlier baseline and paper evaluations; test metrics are descriptive and were not used for candidate selection.",
            "The paper's reported 77.78% best ILDC_multi accuracy used hierarchical XLNet+BiGRU and its own protocol; this TF-IDF result is not directly comparable.",
            "Full judgments may include outcome language, so this is retrospective full-document classification rather than pre-judgment prediction.",
        ],
    }

    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    metrics_json = json.dumps(metrics, indent=2, ensure_ascii=False)
    joblib.dump(
        {
            "vectorizer": final_vectorizers,
            "model": final_model,
            "text_column": TEXT_COLUMN,
            "label_column": LABEL_COLUMN,
            "model_version": "cjpe-ildc-multi-unigram-sgd-v1",
            "experiment": metrics["experiment"],
            "selected_candidate": selected_name,
        },
        args.model_out,
    )
    args.metrics_out.write_text(metrics_json, encoding="utf-8")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
