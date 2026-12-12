"""Compare sparse CJPE text classifiers on ILDC_multi validation, then test winner.

Run from the repository root:
python ml/scripts/compare_cjpe_models.py

All vectorizers are fit on multi_train for candidate selection. The official
test split is first iterated after a validation-selected model is refit on
multi_train + multi_dev.
"""
import argparse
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
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.svm import LinearSVC


def extract_rows(split, label_names):
    rows = []
    dropped = 0
    for row in split:
        text = row.get("text")
        label = row.get("label")
        if text is None or label is None or not str(text).strip():
            dropped += 1
            continue
        rows.append(
            {
                "id": str(row.get("id", "")),
                "text": str(text).strip(),
                "label": label_names[int(label)],
            }
        )
    if not rows:
        raise ValueError("No usable text/label rows were found.")
    return rows, dropped


def normalized_hash(text):
    normalized = re.sub(r"\s+", " ", text).strip().casefold()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def overlap_report(left, right):
    left_ids = {row["id"] for row in left if row["id"]}
    right_ids = {row["id"] for row in right if row["id"]}
    left_texts = {normalized_hash(row["text"]) for row in left}
    right_texts = {normalized_hash(row["text"]) for row in right}
    return {
        "id_overlap": len(left_ids & right_ids),
        "exact_normalized_text_overlap": len(left_texts & right_texts),
    }


def y_values(rows):
    return np.asarray([row["label"] for row in rows], dtype=object)


def summarize(y_true, y_pred, class_order):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(
            f1_score(
                y_true, y_pred, labels=class_order, average="macro", zero_division=0
            )
        ),
        "weighted_f1": float(
            f1_score(
                y_true,
                y_pred,
                labels=class_order,
                average="weighted",
                zero_division=0,
            )
        ),
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=class_order
        ).tolist(),
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=class_order,
            output_dict=True,
            zero_division=0,
        ),
    }


def bootstrap_intervals(y_true, y_pred, class_order, seed, samples):
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(y_true), size=(samples, len(y_true)))
    sampled_true = y_true[indices]
    sampled_pred = y_pred[indices]
    accuracy = np.mean(sampled_true == sampled_pred, axis=1)
    f1_per_class = []
    for class_name in class_order:
        true_positive = np.sum(
            (sampled_true == class_name) & (sampled_pred == class_name), axis=1
        )
        actual = np.sum(sampled_true == class_name, axis=1)
        predicted = np.sum(sampled_pred == class_name, axis=1)
        denominator = actual + predicted
        f1_per_class.append(
            np.divide(
                2 * true_positive,
                denominator,
                out=np.zeros(samples, dtype=np.float64),
                where=denominator != 0,
            )
        )
    macro_f1 = np.mean(np.stack(f1_per_class, axis=1), axis=1)
    return {
        "method": "non-stratified bootstrap over official test examples",
        "samples": samples,
        "seed": seed,
        "confidence_level": 0.95,
        "accuracy": np.percentile(accuracy, [2.5, 97.5]).tolist(),
        "macro_f1": np.percentile(macro_f1, [2.5, 97.5]).tolist(),
    }


def make_vectorizer(analyzer, ngram_range, max_features, min_df):
    return TfidfVectorizer(
        analyzer=analyzer,
        ngram_range=ngram_range,
        max_features=max_features,
        min_df=min_df,
        sublinear_tf=True,
        dtype=np.float32,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="Exploration-Lab/IL-TUR")
    parser.add_argument("--config", default="cjpe")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument(
        "--model-out",
        type=Path,
        default=Path("storage/checkpoints/prediction/cjpe_model_comparison_best.joblib"),
    )
    parser.add_argument(
        "--metrics-out",
        type=Path,
        default=Path("storage/experiment_results/cjpe_model_comparison.json"),
    )
    args = parser.parse_args()
    if args.bootstrap_samples < 100:
        raise ValueError("--bootstrap-samples must be at least 100.")
    if args.model_out.exists() or args.metrics_out.exists():
        raise FileExistsError(
            "Comparison output already exists; choose new --model-out and "
            "--metrics-out paths to preserve existing results."
        )

    dataset = load_dataset(
        args.repo,
        args.config,
        revision="script",
        trust_remote_code=True,
    )
    required = {"multi_train", "multi_dev", "test"}
    if not required.issubset(dataset.keys()):
        raise KeyError(f"Dataset is missing required splits: {sorted(required - set(dataset.keys()))}")
    label_names = dataset["multi_train"].features["label"].names
    if len(label_names) != 2:
        raise ValueError(f"Expected binary CJPE labels, received {label_names}.")

    train_rows, train_dropped = extract_rows(dataset["multi_train"], label_names)
    dev_rows, dev_dropped = extract_rows(dataset["multi_dev"], label_names)
    train_dev_overlap = overlap_report(train_rows, dev_rows)
    if train_dev_overlap["id_overlap"] or train_dev_overlap["exact_normalized_text_overlap"]:
        raise ValueError(f"Train/validation leakage detected: {train_dev_overlap}")
    y_train, y_dev = y_values(train_rows), y_values(dev_rows)
    if set(y_train) != set(y_dev):
        raise ValueError("Training and validation do not contain the same classes.")
    train_texts = [row["text"] for row in train_rows]
    dev_texts = [row["text"] for row in dev_rows]
    class_order = list(label_names)
    majority_label = Counter(y_train).most_common(1)[0][0]
    majority_predictions = np.full(y_dev.shape, majority_label, dtype=object)
    majority_metrics = summarize(y_dev, majority_predictions, class_order)

    # Each representation is fit on training text only; dev text is transform-only.
    vectorizer_specs = {
        "word_unigram": ("word", (1, 1), 50_000, 2),
        "word_unigram_bigram": ("word", (1, 2), 50_000, 2),
        "char_3_4": ("char_wb", (3, 4), 12_000, 5),
    }
    vectorizers = {}
    train_matrices = {}
    dev_matrices = {}
    vectorization_seconds = {}
    for name, spec in vectorizer_specs.items():
        started = time.monotonic()
        vectorizer = make_vectorizer(*spec)
        train_matrix = vectorizer.fit_transform(train_texts)
        dev_matrix = vectorizer.transform(dev_texts)
        vectorizers[name] = vectorizer
        train_matrices[name] = train_matrix
        dev_matrices[name] = dev_matrix
        vectorization_seconds[name] = round(time.monotonic() - started, 2)
        print(
            f"Vectorized {name}: {train_matrix.shape[1]} features, "
            f"{vectorization_seconds[name]:.1f}s.",
            flush=True,
        )
    # Predeclared compact model set: regularization, word n-grams, and character
    # features are varied while the validation split and primary metric stay fixed.
    candidate_specs = [
        ("word_unigram_sgd_alpha_1e-5", "word_unigram", "sgd", 1e-5, "balanced"),
        ("word_unigram_sgd_alpha_1e-4", "word_unigram", "sgd", 1e-4, "balanced"),
        ("word_bigram_sgd_alpha_1e-5", "word_unigram_bigram", "sgd", 1e-5, "balanced"),
        ("word_bigram_sgd_alpha_1e-4", "word_unigram_bigram", "sgd", 1e-4, "balanced"),
        ("word_bigram_svc_c_0.5", "word_unigram_bigram", "svc", 0.5, "balanced"),
        ("word_bigram_svc_c_1.0", "word_unigram_bigram", "svc", 1.0, "balanced"),
        ("char_sgd_alpha_1e-5", "char_3_4", "sgd", 1e-5, "balanced"),
        ("char_sgd_alpha_1e-4", "char_3_4", "sgd", 1e-4, "balanced"),
    ]
    results = []
    for name, representation, algorithm, strength, class_weight in candidate_specs:
        if algorithm == "sgd":
            model = SGDClassifier(
                loss="log_loss",
                penalty="l2",
                alpha=strength,
                max_iter=1000,
                tol=1e-3,
                early_stopping=True,
                validation_fraction=0.1,
                n_iter_no_change=5,
                class_weight=class_weight,
                random_state=args.seed,
                average=True,
            )
            estimator = "SGDClassifier(log_loss)"
        else:
            model = LinearSVC(
                C=strength,
                class_weight=class_weight,
                random_state=args.seed,
                max_iter=5000,
            )
            estimator = "LinearSVC"
        started = time.monotonic()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(train_matrices[representation], y_train)
        predictions = model.predict(dev_matrices[representation])
        metrics = summarize(y_dev, predictions, class_order)
        convergence = [
            str(warning.message)
            for warning in caught
            if issubclass(warning.category, ConvergenceWarning)
        ]
        result = {
            "candidate": name,
            "representation": representation,
            "estimator": estimator,
            "regularization": strength,
            "class_weight": class_weight,
            "converged_without_warning": not convergence,
            "convergence_warnings": convergence,
            "fit_and_validation_seconds": round(time.monotonic() - started, 2),
            **metrics,
        }
        results.append(result)
        print(
            f"{name}: dev macro-F1={metrics['macro_f1']:.4f}, "
            f"accuracy={metrics['accuracy']:.4f}, "
            f"weighted-F1={metrics['weighted_f1']:.4f}.",
            flush=True,
        )
        del model

    # Selection is by validation macro-F1, then validation accuracy.
    selected = max(results, key=lambda row: (row["macro_f1"], row["accuracy"]))
    selected_representation = selected["representation"]
    print(f"Selected on validation only: {selected['candidate']}", flush=True)

    # Refit selected representation and estimator on train + validation.
    combined_rows = train_rows + dev_rows
    combined_texts = [row["text"] for row in combined_rows]
    final_vectorizers = {
        selected_representation: make_vectorizer(
            *vectorizer_specs[selected_representation]
        )
    }
    final_matrix = final_vectorizers[selected_representation].fit_transform(
        combined_texts
    )
    if selected["estimator"] == "SGDClassifier(log_loss)":
        final_model = SGDClassifier(
            loss="log_loss",
            penalty="l2",
            alpha=selected["regularization"],
            max_iter=1000,
            tol=1e-3,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=5,
            class_weight=selected["class_weight"],
            random_state=args.seed,
            average=True,
        )
    else:
        final_model = LinearSVC(
            C=selected["regularization"],
            class_weight=selected["class_weight"],
            random_state=args.seed,
            max_iter=5000,
        )
    final_warnings = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        final_model.fit(final_matrix, y_values(combined_rows))
    final_warnings = [
        str(warning.message)
        for warning in caught
        if issubclass(warning.category, ConvergenceWarning)
    ]

    # Test is first iterated after candidate selection and refitting.
    test_rows, test_dropped = extract_rows(dataset["test"], label_names)
    train_test_overlap = overlap_report(combined_rows, test_rows)
    if train_test_overlap["id_overlap"] or train_test_overlap["exact_normalized_text_overlap"]:
        raise ValueError(f"Train/dev/test leakage detected: {train_test_overlap}")
    test_texts = [row["text"] for row in test_rows]
    test_matrix = final_vectorizers[selected_representation].transform(test_texts)
    y_test = y_values(test_rows)
    test_predictions = final_model.predict(test_matrix)
    test_metrics = summarize(y_test, test_predictions, class_order)
    test_metrics["bootstrap_95_percent_confidence_intervals"] = bootstrap_intervals(
        y_test,
        test_predictions,
        class_order,
        args.seed,
        args.bootstrap_samples,
    )

    metrics = {
        "experiment": "cjpe-multi-representation-validation-comparison",
        "dataset": args.repo,
        "config": args.config,
        "dataset_revision": "script",
        "training_regime": "ILDC_multi",
        "seed": args.seed,
        "label_order": class_order,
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
            "train_plus_dev_vs_test": train_test_overlap,
        },
        "selection_protocol": {
            "primary_metric": "validation macro_f1",
            "tie_breaker": "validation accuracy",
            "majority_class_baseline": {
                "predicted_label": str(majority_label),
                **majority_metrics,
            },
            "preprocessing_fit_scope_for_selection": "multi_train only",
            "final_fit_scope": "multi_train + multi_dev after selection",
            "validation_candidates": results,
            "selected_candidate": selected["candidate"],
            "selected_validation_metrics": selected,
            "vectorization_seconds": vectorization_seconds,
        },
        "selected_model": {
            "candidate": selected["candidate"],
            "representation": selected_representation,
            "estimator": selected["estimator"],
            "regularization": selected["regularization"],
            "class_weight": selected["class_weight"],
            "final_fit_converged_without_warning": not final_warnings,
            "final_fit_convergence_warnings": final_warnings,
        },
        "test_metrics": {
            **test_metrics,
            "class_order": class_order,
        },
        "comparison_caveats": [
            "The shared official test set has prior baseline, experiment, and paper evaluations; it was not used for candidate selection.",
            "ILDC_multi uses a larger training regime than the app's single_train baseline; results are not an architecture-only comparison.",
            "The paper's reported XLNet+BiGRU result uses a different model and protocol; this sparse-model comparison does not establish superiority over it.",
            "Full-judgment input may include outcome language; results describe retrospective classification, not prospective prediction.",
        ],
    }

    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "vectorizers": final_vectorizers,
            "vectorizer": final_vectorizers[selected_representation],
            "model": final_model,
            "representation": selected_representation,
            "selected_candidate": selected["candidate"],
            "label_order": class_order,
            "experiment": metrics["experiment"],
            "model_version": "cjpe-multi-word-ngram-sgd-v1",
            "text_column": "text",
            "label_column": "label",
        },
        args.model_out,
    )
    args.metrics_out.write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
