"""Train the paper's two-stage XLNet + BiGRU CJPE architecture.

Run on a free CUDA runtime (Colab/Kaggle) from the repository root:
python ml/scripts/train_cjpe_xlnet.py --pilot --output-dir /content/drive/MyDrive/cjpe-pilot
python ml/scripts/train_cjpe_xlnet.py --output-dir /content/drive/MyDrive/cjpe-full

The pilot never reads the official test split. Full evaluation reads test only
after both validation-selected training stages are complete.
"""
import argparse
import gc
import hashlib
import json
import os
import random
import re
import tempfile
import time
from pathlib import Path

os.environ.setdefault("USE_TF", "0")

import numpy as np
import torch
from datasets import load_dataset
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from cjpe_xlnet_model import (
    CHUNK_LENGTH,
    MAX_DOCUMENT_TOKENS,
    WINDOW_OVERLAP,
    XLNetBiGRUClassifier,
    encode_document_windows,
    encode_last_window,
    load_final_model,
    save_final_model,
)


DEFAULT_MODEL = "xlnet-base-cased"
SEED = 21


def atomic_json(data, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    os.replace(temporary_path, path)


def atomic_torch_save(data, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(data, temporary_path)
    os.replace(temporary_path, path)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def random_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_random_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def normalize_text(text):
    return re.sub(r"\s+", " ", str(text)).strip().casefold()


def select_balanced_rows(split, per_class, seed):
    labels = np.asarray(split["label"], dtype=np.int64)
    rng = np.random.default_rng(seed)
    selected = []
    for label in sorted(np.unique(labels)):
        indices = np.flatnonzero(labels == label)
        if len(indices) < per_class:
            raise ValueError(
                f"Pilot requested {per_class} examples of class {label}, "
                f"but only {len(indices)} are available."
            )
        selected.extend(rng.choice(indices, per_class, replace=False).tolist())
    return split.select(sorted(selected))


class CjpeSplit(Dataset):
    def __init__(self, split, tokenizer, chunk_length=CHUNK_LENGTH):
        self.source_split = split
        self.source_indices = []
        self.labels = []
        self.ids = []
        self.text_hashes = []
        self.dropped_rows = 0
        token_arrays = []
        mask_arrays = []
        for source_index, row in enumerate(split):
            text = row.get("text")
            label = row.get("label")
            if text is None or label is None or not str(text).strip():
                self.dropped_rows += 1
                continue
            text = str(text).strip()
            input_ids, attention_mask = encode_last_window(
                text, tokenizer, chunk_length
            )
            self.source_indices.append(source_index)
            self.labels.append(int(label))
            self.ids.append(str(row.get("id", "")))
            normalized = normalize_text(text)
            self.text_hashes.append(
                hashlib.sha256(normalized.encode("utf-8")).hexdigest()
            )
            token_arrays.append(input_ids)
            mask_arrays.append(attention_mask)
            if len(token_arrays) % 5000 == 0:
                print(f"Prepared {len(token_arrays)} examples.", flush=True)
        if not self.source_indices:
            raise ValueError("No usable text/label rows were found.")
        self.labels = np.asarray(self.labels, dtype=np.int64)
        self.input_ids = np.stack(token_arrays)
        self.attention_masks = np.stack(mask_arrays)

    def __len__(self):
        return len(self.labels)

    def text_at(self, index):
        return str(self.source_split[self.source_indices[index]]["text"]).strip()

    def __getitem__(self, index):
        return {
            "input_ids": torch.from_numpy(self.input_ids[index].astype(np.int64)),
            "attention_mask": torch.from_numpy(
                self.attention_masks[index].astype(np.int64)
            ),
            "labels": torch.tensor(self.labels[index], dtype=torch.long),
        }


class EmbeddingDataset(Dataset):
    def __init__(self, feature_path, length_path, labels):
        self.features = np.load(feature_path, mmap_mode="r")
        self.lengths = np.load(length_path, mmap_mode="r")
        self.labels = np.asarray(labels, dtype=np.int64)
        if len(self.features) != len(self.labels) or len(self.lengths) != len(self.labels):
            raise ValueError("Embedding cache length does not match labels.")

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        values = np.array(self.features[index], dtype=np.float32, copy=True)
        length = int(self.lengths[index])
        mask = np.arange(values.shape[0]) < length
        return {
            "chunk_embeddings": torch.from_numpy(values),
            "chunk_mask": torch.from_numpy(mask),
            "labels": torch.tensor(self.labels[index], dtype=torch.long),
        }


def score(y_true, y_pred, label_names):
    label_ids = list(range(len(label_names)))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(
            f1_score(y_true, y_pred, labels=label_ids, average="macro", zero_division=0)
        ),
        "weighted_f1": float(
            f1_score(
                y_true, y_pred, labels=label_ids, average="weighted", zero_division=0
            )
        ),
        "class_order": list(label_names),
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=label_ids
        ).tolist(),
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=label_ids,
            target_names=label_names,
            output_dict=True,
            zero_division=0,
        ),
    }


def bootstrap_intervals(y_true, y_pred, label_names, seed, samples=2000):
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(y_true), size=(samples, len(y_true)))
    sampled_true = y_true[indices]
    sampled_pred = y_pred[indices]
    accuracies = np.mean(sampled_true == sampled_pred, axis=1)
    class_f1 = []
    for label_id in range(len(label_names)):
        true_positive = np.sum(
            (sampled_true == label_id) & (sampled_pred == label_id), axis=1
        )
        actual = np.sum(sampled_true == label_id, axis=1)
        predicted = np.sum(sampled_pred == label_id, axis=1)
        denominator = actual + predicted
        class_f1.append(
            np.divide(
                2 * true_positive,
                denominator,
                out=np.zeros(samples, dtype=np.float64),
                where=denominator != 0,
            )
        )
    macro_f1 = np.mean(np.stack(class_f1, axis=1), axis=1)
    return {
        "method": "non-stratified bootstrap over official test examples",
        "samples": samples,
        "seed": seed,
        "confidence_level": 0.95,
        "accuracy": np.percentile(accuracies, [2.5, 97.5]).tolist(),
        "macro_f1": np.percentile(macro_f1, [2.5, 97.5]).tolist(),
    }


def evaluate_encoder(model, dataloader, device):
    model.eval()
    labels, predictions = [], []
    with torch.inference_mode():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            labels.extend(batch["labels"].numpy().tolist())
            predictions.extend(logits.argmax(dim=-1).cpu().numpy().tolist())
    return np.asarray(labels), np.asarray(predictions)


def train_encoder(train_data, dev_data, tokenizer, label_names, args, run_dir, device):
    best_dir = run_dir / "encoder"
    state_path = run_dir / "encoder_training_state.pt"
    train_generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_data,
        batch_size=args.encoder_batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        generator=train_generator,
    )
    dev_loader = DataLoader(
        dev_data,
        batch_size=args.encoder_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    total_updates = (
        (len(train_loader) + args.gradient_accumulation_steps - 1)
        // args.gradient_accumulation_steps
    ) * args.encoder_epochs
    actual_warmup_steps = min(args.warmup_steps, max(0, total_updates - 1))
    signature = {
        "base_model": args.base_model,
        "train_fingerprint": split_fingerprint(train_data),
        "dev_fingerprint": split_fingerprint(dev_data),
        "label_names": list(label_names),
        "seed": args.seed,
        "encoder_epochs": args.encoder_epochs,
        "encoder_batch_size": args.encoder_batch_size,
        "encoder_learning_rate": args.encoder_learning_rate,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "warmup_steps": actual_warmup_steps,
        "early_stopping_patience": args.early_stopping_patience,
    }
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model,
        num_labels=len(label_names),
        id2label={index: name for index, name in enumerate(label_names)},
        label2id={name: index for index, name in enumerate(label_names)},
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.encoder_learning_rate, weight_decay=0.0
    )
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=actual_warmup_steps,
        num_training_steps=total_updates,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=args.mixed_precision)
    history = []
    best_macro_f1 = -1.0
    best_epoch = 0
    patience = 0
    first_epoch = 1

    if args.resume:
        if not state_path.is_file():
            raise FileNotFoundError(
                f"No encoder training checkpoint to resume: {state_path}"
            )
        state = torch.load(state_path, map_location=device, weights_only=False)
        if state.get("signature") != signature:
            raise ValueError(
                "Encoder resume checkpoint does not match this run's settings."
            )
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        history = state["history"]
        best_macro_f1 = state["best_macro_f1"]
        best_epoch = state["best_epoch"]
        patience = state["patience"]
        first_epoch = state["epoch"] + 1
        train_generator.set_state(state["train_generator_state"])
        restore_random_state(state["random_state"])

    if first_epoch > args.encoder_epochs or patience >= args.early_stopping_patience:
        if not best_dir.is_dir():
            raise FileNotFoundError(f"Selected XLNet checkpoint is missing: {best_dir}")
        return best_epoch, best_macro_f1, history

    print(
        f"Stage 1/2: fine-tuning {args.base_model} on "
        f"{len(train_data)} last-window examples ({device}).",
        flush=True,
    )
    for epoch in range(first_epoch, args.encoder_epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        for step, batch in enumerate(train_loader, start=1):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=args.mixed_precision,
            ):
                loss = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                ).loss
            scaler.scale(loss / args.gradient_accumulation_steps).backward()
            total_loss += float(loss.detach().cpu())
            if (
                step % args.gradient_accumulation_steps == 0
                or step == len(train_loader)
            ):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
            if step % args.log_every == 0:
                print(
                    f"encoder epoch={epoch}/{args.encoder_epochs} "
                    f"batch={step}/{len(train_loader)} "
                    f"loss={float(loss.detach().cpu()):.4f}",
                    flush=True,
                )
        y_dev, pred_dev = evaluate_encoder(model, dev_loader, device)
        dev_metrics = score(y_dev, pred_dev, label_names)
        history.append(
            {
                "epoch": epoch,
                "mean_train_loss": total_loss / max(1, len(train_loader)),
                "validation": dev_metrics,
            }
        )
        print(
            f"encoder epoch={epoch} dev_accuracy={dev_metrics['accuracy']:.4f} "
            f"dev_macro_f1={dev_metrics['macro_f1']:.4f}",
            flush=True,
        )
        if dev_metrics["macro_f1"] > best_macro_f1:
            best_macro_f1 = dev_metrics["macro_f1"]
            best_epoch = epoch
            patience = 0
            best_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(best_dir)
            tokenizer.save_pretrained(best_dir)
        else:
            patience += 1
        atomic_torch_save(
            {
                "epoch": epoch,
                "signature": signature,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "history": history,
                "best_macro_f1": best_macro_f1,
                "best_epoch": best_epoch,
                "patience": patience,
                "random_state": random_state(),
                "train_generator_state": train_generator.get_state(),
            },
            state_path,
        )
        if patience >= args.early_stopping_patience:
            print("XLNet early stopping on validation macro F1.", flush=True)
            break
    if not best_dir.is_dir():
        raise RuntimeError("No validation-selected XLNet checkpoint was saved.")
    return best_epoch, best_macro_f1, history


def sha256_files(directory):
    digest = hashlib.sha256()
    files = sorted(
        file
        for file in Path(directory).iterdir()
        if file.is_file()
        and (file.suffix in {".safetensors", ".bin", ".json"})
    )
    if not files:
        raise FileNotFoundError(f"No model files found in {directory}.")
    for file in files:
        digest.update(file.name.encode("utf-8"))
        with file.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def split_fingerprint(split_data):
    digest = hashlib.sha256()
    for text_hash, label in zip(split_data.text_hashes, split_data.labels):
        digest.update(text_hash.encode("ascii"))
        digest.update(int(label).to_bytes(4, byteorder="big", signed=True))
    return digest.hexdigest()


def save_lengths(lengths, path):
    temporary_path = Path(path).with_suffix(".npy.tmp")
    with temporary_path.open("wb") as stream:
        np.save(stream, lengths)
    os.replace(temporary_path, path)


def extract_embeddings(
    split_data,
    split_name,
    encoder,
    tokenizer,
    model_hash,
    cache_dir,
    args,
    device,
):
    cache_dir.mkdir(parents=True, exist_ok=True)
    feature_path = cache_dir / f"{split_name}_features.fp16.npy"
    length_path = cache_dir / f"{split_name}_lengths.npy"
    metadata_path = cache_dir / f"{split_name}_metadata.json"
    hidden_size = int(encoder.config.hidden_size)
    content_length = CHUNK_LENGTH - tokenizer.num_special_tokens_to_add(pair=False)
    stride = content_length - WINDOW_OVERLAP
    max_windows = (MAX_DOCUMENT_TOKENS + stride - 1) // stride
    expected = {
        "split": split_name,
        "count": len(split_data),
        "text_fingerprint": split_fingerprint(split_data),
        "encoder_sha256": model_hash,
        "chunk_length": CHUNK_LENGTH,
        "content_overlap": WINDOW_OVERLAP,
        "max_document_tokens": MAX_DOCUMENT_TOKENS,
        "hidden_size": hidden_size,
        "dtype": "float16",
    }
    if feature_path.is_file() and length_path.is_file() and metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if any(metadata.get(key) != value for key, value in expected.items()):
            raise ValueError(
                f"Embedding cache metadata mismatch for {split_name}; "
                f"use a new --embedding-cache-dir."
            )
        if metadata.get("completed_documents") == len(split_data):
            print(f"Reusing complete {split_name} embedding cache.", flush=True)
            return feature_path, length_path
        completed = int(metadata.get("completed_documents", 0))
        lengths = (
            np.load(length_path).astype(np.int16)
            if length_path.is_file()
            else np.zeros(len(split_data), dtype=np.int16)
        )
    elif feature_path.exists() or length_path.exists() or metadata_path.exists():
        raise ValueError(
            f"Incomplete or untracked cache files exist for {split_name}. "
            "Use a fresh --embedding-cache-dir to avoid accidental overwrite."
        )
    else:
        completed = 0
        lengths = np.zeros(len(split_data), dtype=np.int16)
        feature_map = np.lib.format.open_memmap(
            feature_path,
            mode="w+",
            dtype=np.float16,
            shape=(len(split_data), max_windows, hidden_size),
        )
        feature_map.flush()
        del feature_map
        atomic_json({**expected, "completed_documents": 0}, metadata_path)

    feature_map = np.lib.format.open_memmap(feature_path, mode="r+")
    encoder.eval()
    start_time = time.monotonic()
    print(
        f"Embedding {split_name}: resuming at {completed}/{len(split_data)} "
        f"documents; up to {max_windows} windows each.",
        flush=True,
    )
    for document_index in range(completed, len(split_data)):
        input_ids, attention_masks, _ = encode_document_windows(
            split_data.text_at(document_index),
            tokenizer,
            chunk_length=CHUNK_LENGTH,
            overlap=WINDOW_OVERLAP,
            max_document_tokens=MAX_DOCUMENT_TOKENS,
        )
        vectors = []
        for offset in range(0, len(input_ids), args.embedding_batch_size):
            batch_ids = torch.from_numpy(
                input_ids[offset : offset + args.embedding_batch_size].astype(np.int64)
            ).to(device)
            batch_mask = torch.from_numpy(
                attention_masks[
                    offset : offset + args.embedding_batch_size
                ].astype(np.int64)
            ).to(device)
            with torch.inference_mode(), torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=args.mixed_precision,
            ):
                output = encoder(
                    input_ids=batch_ids,
                    attention_mask=batch_mask,
                    output_hidden_states=True,
                )
            vectors.append(output.hidden_states[-1][:, -1, :].float().cpu().numpy())
        document_vectors = np.concatenate(vectors, axis=0)
        if len(document_vectors) > max_windows:
            raise ValueError(
                f"{split_name} document {document_index} exceeds cache window limit."
            )
        feature_map[document_index, : len(document_vectors)] = document_vectors.astype(
            np.float16
        )
        lengths[document_index] = len(document_vectors)
        if (document_index + 1) % args.cache_checkpoint_documents == 0:
            feature_map.flush()
            save_lengths(lengths, length_path)
            atomic_json(
                {**expected, "completed_documents": document_index + 1},
                metadata_path,
            )
            elapsed = time.monotonic() - start_time
            print(
                f"embedded {split_name}={document_index + 1}/{len(split_data)} "
                f"elapsed={elapsed:.1f}s",
                flush=True,
            )
    feature_map.flush()
    save_lengths(lengths, length_path)
    atomic_json(
        {**expected, "completed_documents": len(split_data)}, metadata_path
    )
    del feature_map
    print(
        f"Finished embeddings for {split_name} in "
        f"{time.monotonic() - start_time:.1f}s.",
        flush=True,
    )
    return feature_path, length_path


def evaluate_bigru(model, dataloader, device):
    model.eval()
    labels, predictions, probabilities = [], [], []
    with torch.inference_mode():
        for batch in dataloader:
            embeddings = batch["chunk_embeddings"].to(device, non_blocking=True)
            mask = batch["chunk_mask"].to(device, non_blocking=True)
            logits = model(embeddings, mask)["logits"]
            probabilities.extend(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
            predictions.extend(logits.argmax(dim=1).cpu().numpy())
            labels.extend(batch["labels"].numpy())
    return (
        np.asarray(labels, dtype=np.int64),
        np.asarray(predictions, dtype=np.int64),
        np.asarray(probabilities, dtype=np.float32),
    )


def train_bigru(
    train_data,
    dev_data,
    label_names,
    args,
    run_dir,
    device,
    cache_fingerprint,
):
    best_path = run_dir / "bigru_best.pt"
    state_path = run_dir / "bigru_training_state.pt"
    train_generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_data,
        batch_size=args.bigru_batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        generator=train_generator,
    )
    dev_loader = DataLoader(
        dev_data,
        batch_size=args.bigru_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )
    model = XLNetBiGRUClassifier(input_size=train_data.features.shape[-1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.bigru_learning_rate)
    history, best_macro_f1, best_epoch, patience = [], -1.0, 0, 0
    first_epoch = 1
    if args.resume and state_path.is_file():
        state = torch.load(state_path, map_location=device, weights_only=False)
        expected_signature = {
            "cache_fingerprint": cache_fingerprint,
            "seed": args.seed,
            "bigru_epochs": args.bigru_epochs,
            "bigru_batch_size": args.bigru_batch_size,
            "bigru_learning_rate": args.bigru_learning_rate,
            "early_stopping_patience": args.early_stopping_patience,
        }
        if state.get("signature") != expected_signature:
            raise ValueError("BiGRU resume checkpoint does not match this run.")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        history = state["history"]
        best_macro_f1 = state["best_macro_f1"]
        best_epoch = state["best_epoch"]
        patience = state["patience"]
        first_epoch = state["epoch"] + 1
        train_generator.set_state(state["train_generator_state"])
        restore_random_state(state["random_state"])
    if first_epoch > args.bigru_epochs or patience >= args.early_stopping_patience:
        if not best_path.is_file():
            raise FileNotFoundError(f"Selected BiGRU checkpoint is missing: {best_path}")
        return best_epoch, best_macro_f1, history

    print(
        f"Stage 2/2: training two-layer BiGRU over cached all-window "
        f"embeddings ({len(train_data)} judgments).",
        flush=True,
    )
    for epoch in range(first_epoch, args.bigru_epochs + 1):
        model.train()
        total_loss = 0.0
        for step, batch in enumerate(train_loader, start=1):
            embeddings = batch["chunk_embeddings"].to(device, non_blocking=True)
            mask = batch["chunk_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = model(embeddings, mask, labels)["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.detach().cpu())
        y_dev, pred_dev, _ = evaluate_bigru(model, dev_loader, device)
        dev_metrics = score(y_dev, pred_dev, label_names)
        history.append(
            {
                "epoch": epoch,
                "mean_train_loss": total_loss / max(1, len(train_loader)),
                "validation": dev_metrics,
            }
        )
        print(
            f"bigru epoch={epoch} dev_accuracy={dev_metrics['accuracy']:.4f} "
            f"dev_macro_f1={dev_metrics['macro_f1']:.4f}",
            flush=True,
        )
        if dev_metrics["macro_f1"] > best_macro_f1:
            best_macro_f1 = dev_metrics["macro_f1"]
            best_epoch = epoch
            patience = 0
            atomic_torch_save(model.state_dict(), best_path)
        else:
            patience += 1
        atomic_torch_save(
            {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "history": history,
                "best_macro_f1": best_macro_f1,
                "best_epoch": best_epoch,
                "patience": patience,
                "signature": {
                    "cache_fingerprint": cache_fingerprint,
                    "seed": args.seed,
                    "bigru_epochs": args.bigru_epochs,
                    "bigru_batch_size": args.bigru_batch_size,
                    "bigru_learning_rate": args.bigru_learning_rate,
                    "early_stopping_patience": args.early_stopping_patience,
                },
                "random_state": random_state(),
                "train_generator_state": train_generator.get_state(),
            },
            state_path,
        )
        if patience >= args.early_stopping_patience:
            print("BiGRU early stopping on validation macro F1.", flush=True)
            break
    if not best_path.is_file():
        raise RuntimeError("No validation-selected BiGRU checkpoint was saved.")
    return best_epoch, best_macro_f1, history


class SmokeTokenizer:
    pad_token_id = 0
    truncation_side = "right"

    def num_special_tokens_to_add(self, pair=False):
        return 2

    def build_inputs_with_special_tokens(self, token_ids):
        return token_ids + [126, 127]

    def __call__(self, text, **kwargs):
        token_ids = [index % 100 + 1 for index, _ in enumerate(text.split())]
        if kwargs.get("truncation"):
            maximum = kwargs["max_length"]
            if self.truncation_side == "left":
                token_ids = token_ids[-maximum:]
            else:
                token_ids = token_ids[:maximum]
        return {"input_ids": token_ids}


def run_smoke_test():
    tokenizer = SmokeTokenizer()
    long_text = " ".join(str(index) for index in range(900))
    window_ids, window_masks, spans = encode_document_windows(
        long_text, tokenizer, chunk_length=512, overlap=100, max_document_tokens=1000
    )
    if window_ids.shape != (3, 512) or window_masks.shape != (3, 512):
        raise AssertionError(f"Unexpected window tensor shape: {window_ids.shape}")
    if spans.tolist() != [[0, 510], [410, 900], [820, 900]]:
        raise AssertionError(f"Unexpected window spans: {spans.tolist()}")
    if spans[1, 0] != spans[0, 1] - 100:
        raise AssertionError("Windows do not overlap by 100 content tokens.")
    truncated_ids, truncated_mask = encode_last_window(long_text, tokenizer)
    if truncated_ids.shape != (512,) or truncated_mask.shape != (512,):
        raise AssertionError("Last-window encoder did not produce 512 tokens.")
    if truncated_mask.sum() != 512:
        raise AssertionError("Expected a complete final 512-token input.")

    torch.manual_seed(21)
    model = XLNetBiGRUClassifier(input_size=8, hidden_size=4, dense_size=3)
    embeddings = torch.randn(2, 5, 8)
    mask = torch.tensor(
        [[True, True, True, False, False], [True, True, True, True, True]]
    )
    output = model(embeddings, mask, labels=torch.tensor([0, 1]))
    if output["logits"].shape != (2, 2):
        raise AssertionError("Unexpected BiGRU logits shape.")
    if not torch.isfinite(output["loss"]):
        raise AssertionError("BiGRU smoke loss is not finite.")
    output["loss"].backward()
    if model.bigru.num_layers != 2 or model.bigru.bidirectional is not True:
        raise AssertionError("Smoke model is not a two-layer bidirectional GRU.")
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "bigru.pt"
        atomic_torch_save(model.state_dict(), path)
        restored = XLNetBiGRUClassifier(input_size=8, hidden_size=4, dense_size=3)
        restored.load_state_dict(torch.load(path, weights_only=True))
    print(
        "Paper-method smoke passed: 512-token windows, 100-token overlap, "
        "trailing windowing, two-layer BiGRU forward/backward, and checkpoint reload."
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="Exploration-Lab/IL-TUR")
    parser.add_argument("--config", default="cjpe")
    parser.add_argument("--base-model", default=DEFAULT_MODEL)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--encoder-epochs", type=int, default=3)
    parser.add_argument("--encoder-batch-size", type=int, default=6)
    parser.add_argument("--encoder-learning-rate", type=float, default=2e-6)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--warmup-steps", type=int, default=1000)
    parser.add_argument("--bigru-epochs", type=int, default=30)
    parser.add_argument("--bigru-batch-size", type=int, default=32)
    parser.add_argument("--bigru-learning-rate", type=float, default=1e-3)
    parser.add_argument("--early-stopping-patience", type=int, default=3)
    parser.add_argument("--embedding-batch-size", type=int, default=8)
    parser.add_argument("--cache-checkpoint-documents", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--mixed-precision", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--pilot-per-class-train", type=int, default=64)
    parser.add_argument("--pilot-per-class-dev", type=int, default=32)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("storage/checkpoints/prediction/cjpe_xlnet_hierarchical"),
    )
    parser.add_argument("--embedding-cache-dir", type=Path)
    parser.add_argument(
        "--metrics-out", type=Path, default=Path("storage/experiment_results/cjpe_xlnet_hierarchical.json")
    )
    args = parser.parse_args()

    if args.smoke_test:
        run_smoke_test()
        return
    if (
        args.encoder_epochs < 1
        or args.encoder_batch_size < 1
        or args.gradient_accumulation_steps < 1
        or args.encoder_learning_rate <= 0
        or args.bigru_epochs < 1
        or args.bigru_batch_size < 1
        or args.bigru_learning_rate <= 0
        or args.embedding_batch_size < 1
        or args.cache_checkpoint_documents < 1
        or args.early_stopping_patience < 1
        or args.log_every < 1
        or args.num_workers < 0
        or args.pilot_per_class_train < 1
        or args.pilot_per_class_dev < 1
        or args.warmup_steps < 0
    ):
        raise ValueError("Training sizes, epochs and batch sizes must be valid.")
    if not torch.cuda.is_available():
        raise RuntimeError(
            "Full XLNet training and chunk embedding extraction need a CUDA GPU. "
            "This machine is CPU-only. Run --pilot on a free Colab/Kaggle GPU; "
            "no paid compute is started by this script."
        )
    if args.mixed_precision is False:
        print(
            "Mixed precision is disabled. Pass --mixed-precision on free GPU "
            "runtimes to reduce accelerator memory use.",
            flush=True,
        )
    if args.pilot:
        run_dir = args.output_dir / "pilot"
        metrics_out = run_dir / "pilot_metrics.json"
        per_class_train = args.pilot_per_class_train
        per_class_dev = args.pilot_per_class_dev
    else:
        run_dir = args.output_dir
        metrics_out = args.metrics_out
        per_class_train = per_class_dev = None
    run_dir.mkdir(parents=True, exist_ok=True)
    if not args.resume and any(
        path.exists()
        for path in (
            run_dir / "encoder_training_state.pt",
            run_dir / "bigru_training_state.pt",
            run_dir / "encoder",
            run_dir / "bigru_best.pt",
            run_dir / "cjpe_model_config.json",
        )
    ):
        raise FileExistsError(
            f"Training artifacts already exist in {run_dir}; use --resume or "
            "choose a new --output-dir to avoid overwriting checkpoints."
        )
    cache_dir = args.embedding_cache_dir or (run_dir / "embedding_cache")
    device = torch.device("cuda")
    set_seed(args.seed)
    if args.mixed_precision:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.cuda.reset_peak_memory_stats(device)

    dataset = load_dataset(
        args.repo,
        args.config,
        revision="script",
        trust_remote_code=True,
    )
    required = {"multi_train", "multi_dev", "test"}
    if not required.issubset(dataset.keys()):
        raise KeyError(
            f"Missing required CJPE splits {sorted(required - set(dataset.keys()))}; "
            f"available: {sorted(dataset.keys())}"
        )
    label_names = list(dataset["multi_train"].features["label"].names)
    if len(label_names) != 2:
        raise ValueError(f"Expected two CJPE classes, received {label_names}.")
    train_split = dataset["multi_train"]
    dev_split = dataset["multi_dev"]
    if args.pilot:
        train_split = select_balanced_rows(
            train_split, per_class_train, args.seed
        )
        dev_split = select_balanced_rows(dev_split, per_class_dev, args.seed + 1)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if tokenizer.pad_token_id is None:
        raise ValueError(f"Tokenizer {args.base_model!r} has no pad token.")
    train_data = CjpeSplit(train_split, tokenizer)
    dev_data = CjpeSplit(dev_split, tokenizer)
    if set(train_data.labels) != set(dev_data.labels):
        raise ValueError("Training and validation do not contain the same classes.")
    train_ids = {value for value in train_data.ids if value}
    dev_ids = {value for value in dev_data.ids if value}
    train_hashes = set(train_data.text_hashes)
    dev_hashes = set(dev_data.text_hashes)
    if train_ids & dev_ids:
        raise ValueError("Case IDs overlap between training and validation.")
    if train_hashes & dev_hashes:
        raise ValueError("Exact normalized texts overlap between training and validation.")

    start = time.monotonic()
    stage1_start = time.monotonic()
    encoder_best_epoch, encoder_best_f1, encoder_history = train_encoder(
        train_data, dev_data, tokenizer, label_names, args, run_dir, device
    )
    encoder_seconds = time.monotonic() - stage1_start
    gc.collect()
    torch.cuda.empty_cache()
    encoder = AutoModelForSequenceClassification.from_pretrained(
        run_dir / "encoder", output_hidden_states=True
    ).to(device)
    encoder_hash = sha256_files(run_dir / "encoder")
    embedding_start = time.monotonic()
    train_feature_path, train_length_path = extract_embeddings(
        train_data,
        "multi_train",
        encoder,
        tokenizer,
        encoder_hash,
        cache_dir,
        args,
        device,
    )
    dev_feature_path, dev_length_path = extract_embeddings(
        dev_data,
        "multi_dev",
        encoder,
        tokenizer,
        encoder_hash,
        cache_dir,
        args,
        device,
    )
    embedding_seconds = time.monotonic() - embedding_start
    train_embedding_data = EmbeddingDataset(
        train_feature_path, train_length_path, train_data.labels
    )
    dev_embedding_data = EmbeddingDataset(
        dev_feature_path, dev_length_path, dev_data.labels
    )
    cache_fingerprint = hashlib.sha256(
        (
            encoder_hash
            + split_fingerprint(train_data)
            + split_fingerprint(dev_data)
        ).encode("ascii")
    ).hexdigest()
    stage2_start = time.monotonic()
    bigru_best_epoch, bigru_best_f1, bigru_history = train_bigru(
        train_embedding_data,
        dev_embedding_data,
        label_names,
        args,
        run_dir,
        device,
        cache_fingerprint,
    )
    bigru_seconds = time.monotonic() - stage2_start
    bigru = XLNetBiGRUClassifier(
        input_size=train_embedding_data.features.shape[-1]
    ).to(device)
    bigru.load_state_dict(
        torch.load(run_dir / "bigru_best.pt", map_location=device, weights_only=True)
    )
    model_config = save_final_model(
        encoder,
        tokenizer,
        bigru,
        run_dir,
        label_names,
    )
    del encoder, train_embedding_data, dev_embedding_data

    if args.pilot:
        metrics = {
            "experiment": "cjpe-xlnet-bigru-paper-method-pilot",
            "pilot_only": True,
            "official_test_read": False,
            "dataset": args.repo,
            "config": args.config,
            "dataset_revision": "script",
            "seed": args.seed,
            "architecture": model_config["architecture"],
            "pilot_rows": {
                "multi_train": len(train_data),
                "multi_dev": len(dev_data),
            },
            "encoder_selected_epoch": encoder_best_epoch,
            "encoder_best_validation_macro_f1": encoder_best_f1,
            "encoder_history": encoder_history,
            "bigru_selected_epoch": bigru_best_epoch,
            "bigru_best_validation_macro_f1": bigru_best_f1,
            "bigru_history": bigru_history,
            "encoder_training_seconds": round(encoder_seconds, 2),
            "embedding_seconds": round(embedding_seconds, 2),
            "bigru_training_seconds": round(bigru_seconds, 2),
            "total_seconds": round(time.monotonic() - start, 2),
            "peak_cuda_memory_bytes": int(torch.cuda.max_memory_allocated(device)),
            "windowing": {
                "chunk_length": CHUNK_LENGTH,
                "content_overlap": WINDOW_OVERLAP,
                "max_document_tokens": MAX_DOCUMENT_TOKENS,
                "tokenizer_special_tokens_included_in_chunk_length": True,
            },
            "note": (
                "Balanced small subset for runtime/memory estimation only; "
                "metrics are not benchmark-comparable."
            ),
        }
        atomic_json(metrics, metrics_out)
        print(json.dumps(metrics, indent=2, ensure_ascii=False))
        return

    # This is deliberately the first place the official test rows are iterated.
    print("Both stages are selected on validation; reading official test once.", flush=True)
    test_data = CjpeSplit(dataset["test"], tokenizer)
    all_fit_ids = train_ids | dev_ids
    test_ids = {value for value in test_data.ids if value}
    test_hashes = set(test_data.text_hashes)
    if all_fit_ids & test_ids:
        raise ValueError("Case IDs overlap between train/dev and test.")
    if (train_hashes | dev_hashes) & test_hashes:
        raise ValueError("Exact normalized texts overlap between train/dev and test.")
    test_feature_path, test_length_path = extract_embeddings(
        test_data,
        "test",
        AutoModelForSequenceClassification.from_pretrained(
            run_dir / "encoder", output_hidden_states=True
        ).to(device),
        tokenizer,
        encoder_hash,
        cache_dir,
        args,
        device,
    )
    test_embedding_data = EmbeddingDataset(
        test_feature_path, test_length_path, test_data.labels
    )
    test_loader = DataLoader(
        test_embedding_data,
        batch_size=args.bigru_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )
    selected_bigru = XLNetBiGRUClassifier(
        input_size=test_embedding_data.features.shape[-1]
    ).to(device)
    selected_bigru.load_state_dict(
        torch.load(run_dir / "bigru_best.pt", map_location=device, weights_only=True)
    )
    y_test, pred_test, probabilities = evaluate_bigru(
        selected_bigru, test_loader, device
    )
    metrics = {
        "experiment": "cjpe-xlnet-bigru-paper-method-validation-selected",
        "pilot_only": False,
        "dataset": args.repo,
        "config": args.config,
        "dataset_revision": "script",
        "training_regime": "ILDC_multi",
        "seed": args.seed,
        "base_model": args.base_model,
        "architecture": model_config["architecture"],
        "windowing": {
            "chunk_length": CHUNK_LENGTH,
            "content_overlap": WINDOW_OVERLAP,
            "window_stride_over_content_tokens": (
                CHUNK_LENGTH
                - tokenizer.num_special_tokens_to_add(pair=False)
                - WINDOW_OVERLAP
            ),
            "max_document_tokens": MAX_DOCUMENT_TOKENS,
            "truncation_side": "left",
            "representation": "final XLNet layer at the final CLS token of each window",
        },
        "optimizer": {
            "encoder": {
                "name": "AdamW",
                "learning_rate": args.encoder_learning_rate,
                "epochs_requested": args.encoder_epochs,
                "batch_size": args.encoder_batch_size,
                "gradient_accumulation_steps": args.gradient_accumulation_steps,
                "warmup_steps": args.warmup_steps,
                "mixed_precision": args.mixed_precision,
            },
            "bigru": {
                "name": "Adam",
                "learning_rate": args.bigru_learning_rate,
                "epochs_requested": args.bigru_epochs,
                "batch_size": args.bigru_batch_size,
                "layers": 2,
                "hidden_size_per_direction": 100,
                "attention": False,
            },
        },
        "device": str(device),
        "split_rows": {
            "multi_train": len(train_data),
            "multi_dev": len(dev_data),
            "test": len(test_data),
        },
        "dropped_missing_or_blank_text_or_label": {
            "multi_train": train_data.dropped_rows,
            "multi_dev": dev_data.dropped_rows,
            "test": test_data.dropped_rows,
        },
        "overlap_audit": {
            "train_dev_id": 0,
            "train_dev_exact_text": 0,
            "train_dev_test_id": 0,
            "train_dev_test_exact_text": 0,
        },
        "validation_selection": {
            "primary_metric": "macro_f1",
            "encoder_selected_epoch": encoder_best_epoch,
            "encoder_best_macro_f1": encoder_best_f1,
            "encoder_history": encoder_history,
            "bigru_selected_epoch": bigru_best_epoch,
            "bigru_best_macro_f1": bigru_best_f1,
            "bigru_history": bigru_history,
        },
        "test_metrics": {
            **score(y_test, pred_test, label_names),
            "bootstrap_95_percent_confidence_intervals": bootstrap_intervals(
                y_test, pred_test, label_names, args.seed
            ),
            "probabilities": probabilities.tolist(),
            "true_labels": y_test.tolist(),
            "predicted_labels": pred_test.tolist(),
        },
        "runtime": {
            "encoder_training_seconds": round(encoder_seconds, 2),
            "embedding_seconds": round(embedding_seconds, 2),
            "bigru_training_seconds": round(bigru_seconds, 2),
            "total_seconds": round(time.monotonic() - start, 2),
            "peak_cuda_memory_bytes": int(torch.cuda.max_memory_allocated(device)),
        },
        "limitations": [
            "The shared official test set has appeared in prior paper/project evaluations; it was not used for model selection.",
            "This is a faithful reconstruction of the paper's XLNet-window-embeddings plus two-layer BiGRU (without attention) pipeline, not the original authors' exact environment, seeds across all stages, or checkpoint files.",
            "Predictions use the judgment text and are retrospective, not pre-judgment forecasts.",
            "Benchmark performance is empirical and is not guaranteed by architecture choice.",
        ],
    }
    atomic_json(metrics, metrics_out)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
