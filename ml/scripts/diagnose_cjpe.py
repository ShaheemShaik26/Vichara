"""Audit CJPE data and compare linear candidates without scoring the official test.

Run from the repository root:
python ml/scripts/diagnose_cjpe.py

The script selects/evaluates only on ILDC_multi multi_train/multi_dev and
grouped cross-validation within multi_train. It reads official test rows only
for split-integrity auditing; it never predicts test labels or computes test
metrics.
"""
import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import GroupKFold


SUSPICIOUS_SOURCE_PATTERNS = {
    "companyrt (likely court)": re.compile(r"\bcompanyrt\b", re.IGNORECASE),
    "companystitution (likely constitution)": re.compile(
        r"\bcompanystitution\b", re.IGNORECASE
    ),
    "companyviction (likely conviction)": re.compile(
        r"\bcompanyviction\b", re.IGNORECASE
    ),
    "companytract (likely contract)": re.compile(r"\bcompanytract\b", re.IGNORECASE),
    "companyld (likely could)": re.compile(r"\bcompanyld\b", re.IGNORECASE),
    "companynected (likely connected)": re.compile(
        r"\bcompanynected\b", re.IGNORECASE
    ),
    "companyduct (likely conduct)": re.compile(r"\bcompanyduct\b", re.IGNORECASE),
}


def normalize_text(text):
    return re.sub(r"\s+", " ", str(text)).strip().casefold()


def normalized_hash(text):
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


def extract_rows(split, label_names):
    rows = []
    stats = {
        "row_count": len(split),
        "null_text": 0,
        "blank_text": 0,
        "null_label": 0,
        "invalid_label": 0,
        "replacement_characters": 0,
        "non_whitespace_control_characters": 0,
        "nul_byte_rows": 0,
        "duplicate_id_rows": 0,
        "label_counts": Counter(),
        "suspicious_source_pattern_occurrences": Counter(),
        "suspicious_source_pattern_documents": Counter(),
        "suspicious_source_pattern_labels": Counter(),
    }
    seen_ids = set()
    exact_texts = defaultdict(list)
    for row_index, row in enumerate(split):
        raw_text = row.get("text")
        raw_label = row.get("label")
        if raw_text is None:
            stats["null_text"] += 1
            continue
        text = str(raw_text)
        if not text.strip():
            stats["blank_text"] += 1
            continue
        if raw_label is None:
            stats["null_label"] += 1
            continue
        if not isinstance(raw_label, (int, np.integer)) or not 0 <= int(raw_label) < len(label_names):
            stats["invalid_label"] += 1
            continue

        label = label_names[int(raw_label)]
        case_id = str(row.get("id", ""))
        if case_id and case_id in seen_ids:
            stats["duplicate_id_rows"] += 1
        if case_id:
            seen_ids.add(case_id)
        stats["label_counts"][label] += 1
        stats["replacement_characters"] += text.count("\ufffd")
        controls = sum(
            1
            for character in text
            if unicodedata.category(character) == "Cc"
            and character not in "\n\r\t"
        )
        stats["non_whitespace_control_characters"] += controls
        stats["nul_byte_rows"] += int("\x00" in text)
        for pattern_name, pattern in SUSPICIOUS_SOURCE_PATTERNS.items():
            occurrence_count = len(pattern.findall(text))
            if occurrence_count:
                stats["suspicious_source_pattern_occurrences"][pattern_name] += (
                    occurrence_count
                )
                stats["suspicious_source_pattern_documents"][pattern_name] += 1
                stats["suspicious_source_pattern_labels"][
                    f"{pattern_name}/{label}"
                ] += 1
        text_hash = normalized_hash(text)
        exact_texts[text_hash].append((row_index, case_id, label))
        rows.append(
            {
                "id": case_id,
                "text": text.strip(),
                "label": label,
                "text_hash": text_hash,
                "word_count": len(text.split()),
                "char_count": len(text),
            }
        )
    duplicate_groups = [group for group in exact_texts.values() if len(group) > 1]
    stats["exact_duplicate_text_groups"] = len(duplicate_groups)
    stats["rows_in_exact_duplicate_groups"] = sum(len(group) for group in duplicate_groups)
    stats["extra_rows_in_exact_duplicate_groups"] = sum(
        len(group) - 1 for group in duplicate_groups
    )
    stats["max_exact_duplicate_multiplicity"] = max(
        (len(group) for group in duplicate_groups), default=1
    )
    stats["exact_duplicate_groups_with_label_conflict"] = sum(
        len({entry[2] for entry in group}) > 1 for group in duplicate_groups
    )
    stats["label_counts"] = dict(stats["label_counts"])
    stats["suspicious_source_pattern_occurrences"] = dict(
        stats["suspicious_source_pattern_occurrences"]
    )
    stats["suspicious_source_pattern_documents"] = dict(
        stats["suspicious_source_pattern_documents"]
    )
    stats["suspicious_source_pattern_labels"] = dict(
        stats["suspicious_source_pattern_labels"]
    )
    return rows, stats


def overlap_report(left_rows, right_rows):
    left_ids = {row["id"] for row in left_rows if row["id"]}
    right_ids = {row["id"] for row in right_rows if row["id"]}
    left_labels = {row["id"]: row["label"] for row in left_rows if row["id"]}
    right_labels = {row["id"]: row["label"] for row in right_rows if row["id"]}
    shared_ids = left_ids & right_ids
    left_hashes = {row["text_hash"] for row in left_rows}
    right_hashes = {row["text_hash"] for row in right_rows}
    return {
        "id_intersection": len(shared_ids),
        "shared_id_label_conflicts": sum(
            left_labels[case_id] != right_labels[case_id] for case_id in shared_ids
        ),
        "exact_normalized_text_intersection": len(left_hashes & right_hashes),
    }


def expert_label_agreement(split, label_names):
    expert_fields = [
        f"expert_{index}"
        for index in range(1, 6)
        if f"expert_{index}" in split.column_names
    ]
    if not expert_fields:
        return None

    expert_counts = {field: Counter() for field in expert_fields}
    expert_matches = Counter()
    expert_comparisons = Counter()
    majority_matches = 0
    majority_comparisons = 0
    vote_consensus = Counter()

    for row in split:
        gold = row.get("label")
        if not isinstance(gold, (int, np.integer)) or not 0 <= int(gold) < len(label_names):
            continue
        votes = []
        for field in expert_fields:
            annotation = row.get(field)
            raw_vote = annotation.get("label") if isinstance(annotation, dict) else None
            if not isinstance(raw_vote, (int, np.integer)) or not 0 <= int(raw_vote) < len(label_names):
                continue
            vote = label_names[int(raw_vote)]
            expert_counts[field][vote] += 1
            expert_matches[field] += int(vote == label_names[int(gold)])
            expert_comparisons[field] += 1
            votes.append(vote)
        if votes:
            vote_counts = Counter(votes)
            top_vote, top_count = vote_counts.most_common(1)[0]
            vote_consensus[top_count] += 1
            if top_count > len(votes) / 2:
                majority_comparisons += 1
                majority_matches += int(top_vote == label_names[int(gold)])

    return {
        "annotated_row_count": len(split),
        "expert_label_counts": {
            field: dict(counts) for field, counts in expert_counts.items()
        },
        "agreement_with_dataset_label": {
            field: {
                "matches": expert_matches[field],
                "n": expert_comparisons[field],
                "rate": (
                    expert_matches[field] / expert_comparisons[field]
                    if expert_comparisons[field]
                    else None
                ),
            }
            for field in expert_fields
        },
        "strict_majority_vote_agreement_with_dataset_label": {
            "matches": majority_matches,
            "n": majority_comparisons,
            "rate": (
                majority_matches / majority_comparisons
                if majority_comparisons
                else None
            ),
        },
        "expert_consensus_count_distribution": {
            str(vote_count): case_count
            for vote_count, case_count in sorted(vote_consensus.items())
        },
        "interpretation": (
            "Agreement on this 56-row expert subset is a consistency check, not "
            "proof that dataset labels are correct or an estimate for other splits."
        ),
    }


def score(y_true, y_pred, class_order):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(
            f1_score(y_true, y_pred, labels=class_order, average="macro", zero_division=0)
        ),
        "weighted_f1": float(
            f1_score(y_true, y_pred, labels=class_order, average="weighted", zero_division=0)
        ),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=class_order).tolist(),
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=class_order,
            output_dict=True,
            zero_division=0,
        ),
    }


def vectorizer():
    return TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        max_features=50_000,
        min_df=2,
        sublinear_tf=True,
        dtype=np.float32,
    )


def model_specs(seed):
    return [
        (
            "logistic_balanced_c1",
            LogisticRegression(
                max_iter=2000,
                C=1.0,
                class_weight="balanced",
                random_state=seed,
            ),
        ),
        (
            "logistic_unweighted_c1",
            LogisticRegression(max_iter=2000, C=1.0, random_state=seed),
        ),
        (
            "sgd_balanced_alpha1e-4",
            SGDClassifier(
                loss="log_loss",
                penalty="l2",
                alpha=1e-4,
                max_iter=1000,
                tol=1e-3,
                early_stopping=True,
                validation_fraction=0.1,
                n_iter_no_change=5,
                class_weight="balanced",
                random_state=seed,
                average=True,
            ),
        ),
        (
            "sgd_unweighted_alpha1e-4",
            SGDClassifier(
                loss="log_loss",
                penalty="l2",
                alpha=1e-4,
                max_iter=1000,
                tol=1e-3,
                early_stopping=True,
                validation_fraction=0.1,
                n_iter_no_change=5,
                random_state=seed,
                average=True,
            ),
        ),
    ]


def length_slices(rows, predictions, class_order):
    bounds = [
        ("le_512_words", 0, 512),
        ("513_to_2000_words", 513, 2000),
        ("2001_to_5000_words", 2001, 5000),
        ("gt_5000_words", 5001, None),
    ]
    output = {}
    labels = np.asarray([row["label"] for row in rows], dtype=object)
    lengths = np.asarray([row["word_count"] for row in rows])
    predictions = np.asarray(predictions, dtype=object)
    for name, lower, upper in bounds:
        mask = lengths >= lower
        if upper is not None:
            mask &= lengths <= upper
        count = int(mask.sum())
        output[name] = (
            {"rows": 0}
            if not count
            else {"rows": count, **score(labels[mask], predictions[mask], class_order)}
        )
    return output


def validation_errors(rows, y_pred, probabilities, classes):
    positive_index = list(classes).index("ACCEPTED")
    output = []
    for row, predicted, probability in zip(rows, y_pred, probabilities[:, positive_index]):
        if row["label"] == predicted:
            continue
        excerpt = re.sub(r"\s+", " ", row["text"]).strip()[:300]
        output.append(
            {
                "case_id": row["id"],
                "gold_label": row["label"],
                "predicted_label": str(predicted),
                "p_accepted": float(probability),
                "word_count": row["word_count"],
                "char_count": row["char_count"],
                "text_excerpt": excerpt,
            }
        )
    return output


def grouped_cv(rows, class_order, seed, folds):
    texts = [row["text"] for row in rows]
    labels = np.asarray([row["label"] for row in rows], dtype=object)
    groups = np.asarray([row["text_hash"] for row in rows], dtype=object)
    splitter = GroupKFold(n_splits=folds)
    fold_results = []
    for fold, (train_indices, valid_indices) in enumerate(
        splitter.split(texts, labels, groups), start=1
    ):
        train_texts = [texts[index] for index in train_indices]
        valid_texts = [texts[index] for index in valid_indices]
        fold_vectorizer = vectorizer()
        train_features = fold_vectorizer.fit_transform(train_texts)
        valid_features = fold_vectorizer.transform(valid_texts)
        model = SGDClassifier(
            loss="log_loss",
            penalty="l2",
            alpha=1e-4,
            max_iter=1000,
            tol=1e-3,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=5,
            class_weight="balanced",
            random_state=seed,
            average=True,
        )
        model.fit(train_features, labels[train_indices])
        predictions = model.predict(valid_features)
        metrics = score(labels[valid_indices], predictions, class_order)
        fold_results.append({"fold": fold, "train_rows": len(train_indices), "validation_rows": len(valid_indices), **metrics})
        print(
            f"grouped CV fold {fold}/{folds}: "
            f"accuracy={metrics['accuracy']:.4f}, macro-F1={metrics['macro_f1']:.4f}",
            flush=True,
        )
        del train_features, valid_features, fold_vectorizer, model
    return {
        "grouping": "exact normalized text SHA-256",
        "folds": fold_results,
        "mean_accuracy": float(np.mean([fold["accuracy"] for fold in fold_results])),
        "std_accuracy": float(np.std([fold["accuracy"] for fold in fold_results])),
        "mean_macro_f1": float(np.mean([fold["macro_f1"] for fold in fold_results])),
        "std_macro_f1": float(np.std([fold["macro_f1"] for fold in fold_results])),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="Exploration-Lab/IL-TUR")
    parser.add_argument("--config", default="cjpe")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cv-folds", type=int, default=3)
    parser.add_argument(
        "--quality-only",
        action="store_true",
        help="Write split integrity and suspicious text-pattern counts without fitting models.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("storage/experiment_results/cjpe_diagnostics.json"),
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.cv_folds < 2:
        raise ValueError("--cv-folds must be at least 2.")
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(
            f"{args.output} already exists. Choose another --output or pass --overwrite."
        )

    dataset = load_dataset(
        args.repo,
        args.config,
        revision="script",
        trust_remote_code=True,
    )
    required = {"single_train", "single_dev", "multi_train", "multi_dev", "test"}
    if not required.issubset(dataset.keys()):
        raise KeyError(f"Dataset is missing splits: {sorted(required - set(dataset.keys()))}")
    label_names = list(dataset["multi_train"].features["label"].names)
    if label_names != ["REJECTED", "ACCEPTED"]:
        raise ValueError(f"Unexpected CJPE label mapping: {label_names}")

    audited = {}
    split_stats = {}
    for split_name in sorted(required | ({"expert"} if "expert" in dataset else set())):
        audited[split_name], split_stats[split_name] = extract_rows(
            dataset[split_name], label_names
        )
    expert_agreement = (
        expert_label_agreement(dataset["expert"], label_names)
        if "expert" in dataset
        else None
    )
    pairs = [
        ("single_train", "single_dev"),
        ("single_train", "test"),
        ("single_dev", "test"),
        ("multi_train", "multi_dev"),
        ("multi_train", "test"),
        ("multi_dev", "test"),
    ]
    overlaps = {
        f"{left}__{right}": overlap_report(audited[left], audited[right])
        for left, right in pairs
    }
    if overlaps["multi_train__multi_dev"]["id_intersection"]:
        raise ValueError("ID leakage between multi_train and multi_dev.")
    if overlaps["multi_train__multi_dev"]["exact_normalized_text_intersection"]:
        raise ValueError("Exact-text leakage between multi_train and multi_dev.")

    if args.quality_only:
        results = {
            "experiment": "cjpe-source-text-integrity-audit",
            "dataset": args.repo,
            "config": args.config,
            "dataset_revision": "script",
            "label_mapping": {
                str(index): name for index, name in enumerate(label_names)
            },
            "split_quality": split_stats,
            "expert_label_agreement": expert_agreement,
            "cross_split_overlap": overlaps,
            "suspicious_source_pattern_scope": (
                "Heuristic token patterns found in the supplied text; replacement "
                "intent is not proven by pattern matching alone."
            ),
            "test_usage": {
                "split_used_for_data_integrity_only": True,
                "predictions_or_metrics_computed": False,
            },
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(
            json.dumps(
                {
                    "output": str(args.output),
                    "multi_train_source_patterns": split_stats["multi_train"][
                        "suspicious_source_pattern_occurrences"
                    ],
                    "multi_dev_source_patterns": split_stats["multi_dev"][
                        "suspicious_source_pattern_occurrences"
                    ],
                    "test_scored": False,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return

    train_rows, dev_rows = audited["multi_train"], audited["multi_dev"]
    y_train = np.asarray([row["label"] for row in train_rows], dtype=object)
    y_dev = np.asarray([row["label"] for row in dev_rows], dtype=object)
    train_texts = [row["text"] for row in train_rows]
    dev_texts = [row["text"] for row in dev_rows]
    fitted_vectorizer = vectorizer()
    x_train = fitted_vectorizer.fit_transform(train_texts)
    x_dev = fitted_vectorizer.transform(dev_texts)
    print(
        f"Fitted one word uni/bigram vocabulary on multi_train only: "
        f"{x_train.shape[1]} features.",
        flush=True,
    )

    validation_runs = []
    per_case = {}
    for name, model in model_specs(args.seed):
        model.fit(x_train, y_train)
        predictions = model.predict(x_dev)
        metrics = score(y_dev, predictions, label_names)
        probabilities = model.predict_proba(x_dev)
        validation_runs.append(
            {"candidate": name, "estimator": type(model).__name__, **metrics}
        )
        per_case[name] = {
            "predictions": predictions,
            "probabilities": probabilities,
            "classes": model.classes_,
            "metrics": metrics,
        }
        print(
            f"{name}: dev accuracy={metrics['accuracy']:.4f}, "
            f"macro-F1={metrics['macro_f1']:.4f}",
            flush=True,
        )

    selected_name = max(
        validation_runs, key=lambda row: (row["macro_f1"], row["accuracy"])
    )["candidate"]
    selected = per_case[selected_name]
    accepted_index = list(selected["classes"]).index("ACCEPTED")
    accepted_probabilities = selected["probabilities"][:, accepted_index]
    threshold_runs = []
    for threshold in np.arange(0.30, 0.701, 0.025):
        predictions = np.where(
            accepted_probabilities >= threshold, "ACCEPTED", "REJECTED"
        )
        threshold_runs.append(
            {
                "threshold_for_ACCEPTED": round(float(threshold), 3),
                **score(y_dev, predictions, label_names),
            }
        )
    selected_threshold = max(
        threshold_runs,
        key=lambda row: (row["macro_f1"], row["accuracy"]),
    )
    default_predictions = selected["predictions"]
    errors = validation_errors(
        dev_rows,
        default_predictions,
        selected["probabilities"],
        selected["classes"],
    )
    errors_by_gold = Counter(row["gold_label"] for row in errors)
    results = {
        "experiment": "cjpe-data-and-validation-diagnostics",
        "dataset": args.repo,
        "config": args.config,
        "dataset_revision": "script",
        "label_mapping": {str(index): name for index, name in enumerate(label_names)},
        "test_usage": {
            "split_used_for_data_integrity_only": True,
            "predictions_or_metrics_computed": False,
            "test_not_used_for_model_or_threshold_selection": True,
        },
        "split_quality": split_stats,
        "expert_label_agreement": expert_agreement,
        "cross_split_overlap": overlaps,
        "multi_dev_model_comparison": {
            "preprocessing_fit_scope": "multi_train only",
            "primary_metric": "macro_f1",
            "tie_breaker": "accuracy",
            "candidates": validation_runs,
            "selected_candidate_for_error_and_threshold_diagnostics": selected_name,
            "class_weight_and_regularization_comparison": True,
            "thresholds": {
                "selection_split": "multi_dev",
                "grid": [round(float(value), 3) for value in np.arange(0.30, 0.701, 0.025)],
                "selected_by_macro_f1_then_accuracy": selected_threshold,
                "default_threshold_metrics": selected["metrics"],
            },
            "error_analysis": {
                "default_threshold_misclassified_count": len(errors),
                "misclassified_by_gold_label": dict(errors_by_gold),
                "length_slices": length_slices(
                    dev_rows, default_predictions, label_names
                ),
                "validation_misclassified_examples": errors,
            },
        },
        "multi_train_grouped_cross_validation": grouped_cv(
            train_rows, label_names, args.seed, args.cv_folds
        ),
        "limitations": [
            "This is a diagnostic analysis of the available split, not a fresh independent test estimate.",
            "Exact duplicate text grouping does not detect paraphrases, related cases, or shared legal templates.",
            "Automated text-integrity checks cannot determine whether a legal outcome label is substantively correct; expert adjudication is required.",
            "Threshold selection is descriptive and fitted only on multi_dev; do not treat it as an untouched evaluation.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "selected_candidate": selected_name,
                "default_validation_metrics": selected["metrics"],
                "threshold_validation_best": selected_threshold,
                "misclassified_examples": len(errors),
                "grouped_cv": results["multi_train_grouped_cross_validation"],
                "official_test_scored": False,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
