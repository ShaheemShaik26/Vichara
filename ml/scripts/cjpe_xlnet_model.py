"""Paper-faithful windowing and XLNet+BiGRU components for CJPE."""
import json
import os
from pathlib import Path

os.environ.setdefault("USE_TF", "0")

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
from transformers import AutoModelForSequenceClassification, AutoTokenizer


CHUNK_LENGTH = 512
WINDOW_OVERLAP = 100
MAX_DOCUMENT_TOKENS = 10_000


def _token_ids(text, tokenizer, max_length=None):
    truncation_side = tokenizer.truncation_side
    tokenizer.truncation_side = "left"
    try:
        return tokenizer(
            text,
            add_special_tokens=False,
            truncation=max_length is not None,
            max_length=max_length,
            padding=False,
        )["input_ids"]
    finally:
        tokenizer.truncation_side = truncation_side


def _with_special_tokens(content_ids, tokenizer, chunk_length):
    token_ids = tokenizer.build_inputs_with_special_tokens(content_ids)
    if len(token_ids) > chunk_length:
        raise ValueError("Special tokens make a window exceed chunk_length.")
    if tokenizer.pad_token_id is None:
        raise ValueError("Tokenizer must define a pad token.")
    start = chunk_length - len(token_ids)
    padded = np.full(chunk_length, tokenizer.pad_token_id, dtype=np.int32)
    padded[start:] = token_ids
    mask = np.zeros(chunk_length, dtype=np.uint8)
    mask[start:] = 1
    return padded, mask


def encode_last_window(text, tokenizer, chunk_length=CHUNK_LENGTH):
    """Encode the final window used to fine-tune the XLNet classifier."""
    content_length = chunk_length - tokenizer.num_special_tokens_to_add(pair=False)
    if content_length < 1:
        raise ValueError("chunk_length must leave room for content tokens.")
    content_ids = _token_ids(str(text), tokenizer, content_length)
    input_ids, attention_mask = _with_special_tokens(
        content_ids, tokenizer, chunk_length
    )
    return input_ids, attention_mask


def encode_document_windows(
    text,
    tokenizer,
    chunk_length=CHUNK_LENGTH,
    overlap=WINDOW_OVERLAP,
    max_document_tokens=MAX_DOCUMENT_TOKENS,
):
    """Return all overlapping XLNet windows from the final document token budget.

    The 512-token model window includes XLNet's two special tokens, so each
    window carries at most 510 content tokens. Windows overlap by 100 content
    tokens, matching the paper's released embedding-generation code.
    """
    content_length = chunk_length - tokenizer.num_special_tokens_to_add(pair=False)
    stride = content_length - overlap
    if content_length < 1 or stride < 1:
        raise ValueError("chunk_length and overlap do not leave a valid window.")
    if max_document_tokens < 1:
        raise ValueError("max_document_tokens must be positive.")
    content_ids = _token_ids(str(text), tokenizer, max_document_tokens)
    starts = range(0, max(1, len(content_ids)), stride)
    windows = []
    masks = []
    spans = []
    for start in starts:
        window_ids = content_ids[start : start + content_length]
        if not window_ids and content_ids:
            continue
        token_ids, attention_mask = _with_special_tokens(
            window_ids, tokenizer, chunk_length
        )
        windows.append(token_ids)
        masks.append(attention_mask)
        spans.append((start, min(start + len(window_ids), len(content_ids))))
    if not windows:
        token_ids, attention_mask = _with_special_tokens([], tokenizer, chunk_length)
        windows.append(token_ids)
        masks.append(attention_mask)
        spans.append((0, 0))
    return (
        np.stack(windows),
        np.stack(masks),
        np.asarray(spans, dtype=np.int32),
    )


class XLNetBiGRUClassifier(nn.Module):
    """Two-layer, bidirectional GRU over the full sequence of XLNet chunk vectors."""

    def __init__(self, input_size=768, hidden_size=100, dense_size=30):
        super().__init__()
        self.bigru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
        )
        self.dense = nn.Linear(hidden_size * 2, dense_size)
        self.classifier = nn.Linear(dense_size, 1)

    def forward(self, chunk_embeddings, chunk_mask, labels=None):
        if chunk_embeddings.ndim != 3:
            raise ValueError("chunk_embeddings must have [batch, windows, hidden] shape.")
        if chunk_mask.shape != chunk_embeddings.shape[:2]:
            raise ValueError("chunk_mask must have [batch, windows] shape.")
        lengths = chunk_mask.sum(dim=1).to(device="cpu", dtype=torch.long)
        if torch.any(lengths == 0):
            raise ValueError("Every judgment must contain at least one window.")
        packed = pack_padded_sequence(
            chunk_embeddings,
            lengths,
            batch_first=True,
            enforce_sorted=False,
        )
        _, hidden = self.bigru(packed)
        document_vector = torch.cat((hidden[-2], hidden[-1]), dim=1)
        positive_logit = self.classifier(torch.relu(self.dense(document_vector))).squeeze(1)
        logits = torch.stack((torch.zeros_like(positive_logit), positive_logit), dim=1)
        loss = None
        if labels is not None:
            loss = nn.functional.cross_entropy(logits, labels)
        return {"loss": loss, "logits": logits}


def save_final_model(encoder, tokenizer, classifier, output_dir, label_names):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    encoder.save_pretrained(output_dir / "encoder")
    tokenizer.save_pretrained(output_dir / "encoder")
    torch.save(classifier.state_dict(), output_dir / "bigru_state.pt")
    model_config = {
        "architecture": "xlnet-window-embeddings-two-layer-bigru-no-attention",
        "chunk_length": CHUNK_LENGTH,
        "content_overlap": WINDOW_OVERLAP,
        "max_document_tokens": MAX_DOCUMENT_TOKENS,
        "gru_layers": 2,
        "gru_hidden_size": classifier.bigru.hidden_size,
        "dense_size": classifier.dense.out_features,
        "encoder_hidden_size": classifier.bigru.input_size,
        "num_labels": len(label_names),
        "label_names": list(label_names),
    }
    (output_dir / "cjpe_model_config.json").write_text(
        json.dumps(model_config, indent=2), encoding="utf-8"
    )
    return model_config


def load_final_model(model_dir, device):
    model_dir = Path(model_dir)
    config = json.loads(
        (model_dir / "cjpe_model_config.json").read_text(encoding="utf-8")
    )
    if config["architecture"] != "xlnet-window-embeddings-two-layer-bigru-no-attention":
        raise ValueError(f"Unsupported CJPE architecture in {model_dir}.")
    encoder = AutoModelForSequenceClassification.from_pretrained(
        model_dir / "encoder", output_hidden_states=True
    )
    classifier = XLNetBiGRUClassifier(
        input_size=config["encoder_hidden_size"],
        hidden_size=config["gru_hidden_size"],
        dense_size=config["dense_size"],
    )
    classifier.load_state_dict(
        torch.load(
            model_dir / "bigru_state.pt",
            map_location=device,
            weights_only=True,
        )
    )
    encoder.to(device).eval()
    classifier.to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(model_dir / "encoder")
    return encoder, classifier, tokenizer, config
