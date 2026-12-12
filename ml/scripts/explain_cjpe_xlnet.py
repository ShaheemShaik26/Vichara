"""Rank XLNet-window occlusion effects for a trained hierarchical CJPE model.

Run from the repository root:
python ml/scripts/explain_cjpe_xlnet.py --text-file case.txt
"""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("USE_TF", "0")

import numpy as np
import torch

from cjpe_xlnet_model import encode_document_windows, load_final_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--text-file", required=True, type=Path)
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("storage/checkpoints/prediction/cjpe_xlnet_hierarchical"),
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.model_dir.is_dir():
        raise FileNotFoundError(
            f"Trained model directory not found: {args.model_dir}. "
            "Run ml/scripts/train_cjpe_xlnet.py on a CUDA-capable runtime first."
        )
    if not args.text_file.is_file():
        raise FileNotFoundError(f"Input text file not found: {args.text_file}")
    if args.batch_size < 1 or args.top_k < 1:
        raise ValueError("batch-size and top-k must be positive.")

    text = args.text_file.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError("Input text is empty.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder, bigru, tokenizer, config = load_final_model(args.model_dir, device)
    input_ids, attention_masks, spans = encode_document_windows(
        text,
        tokenizer,
        chunk_length=config["chunk_length"],
        overlap=config["content_overlap"],
        max_document_tokens=config["max_document_tokens"],
    )
    vectors = []
    with torch.inference_mode():
        for offset in range(0, len(input_ids), args.batch_size):
            batch_ids = torch.from_numpy(
                input_ids[offset : offset + args.batch_size].astype(np.int64)
            ).to(device)
            batch_masks = torch.from_numpy(
                attention_masks[offset : offset + args.batch_size].astype(np.int64)
            ).to(device)
            output = encoder(
                input_ids=batch_ids,
                attention_mask=batch_masks,
                output_hidden_states=True,
            )
            vectors.append(output.hidden_states[-1][:, -1, :].float())
    chunk_vectors = torch.cat(vectors, dim=0)
    full_mask = torch.ones(
        (1, len(chunk_vectors)), dtype=torch.bool, device=device
    )
    with torch.inference_mode():
        base_logits = bigru(chunk_vectors.unsqueeze(0), full_mask)["logits"]
        base_probabilities = torch.softmax(base_logits, dim=-1)[0]
    predicted_index = int(base_probabilities.argmax().item())
    effects = []
    for window_index in range(len(chunk_vectors)):
        if len(chunk_vectors) == 1:
            probability_after = None
            probability_drop = None
        else:
            occluded_vectors = torch.cat(
                (chunk_vectors[:window_index], chunk_vectors[window_index + 1 :]),
                dim=0,
            )
            occluded_mask = torch.ones(
                (1, len(occluded_vectors)), dtype=torch.bool, device=device
            )
            with torch.inference_mode():
                occluded_logits = bigru(
                    occluded_vectors.unsqueeze(0), occluded_mask
                )["logits"]
                probability_after = float(
                    torch.softmax(occluded_logits, dim=-1)[0, predicted_index].item()
                )
            probability_drop = float(
                base_probabilities[predicted_index].item() - probability_after
            )
        content_text = tokenizer.decode(
            input_ids[window_index].tolist(), skip_special_tokens=True
        )
        effects.append(
            {
                "window_index": window_index,
                "content_token_span": [
                    int(spans[window_index, 0]),
                    int(spans[window_index, 1]),
                ],
                "window_text": content_text,
                "predicted_class_probability_drop": probability_drop,
                "probability_after_occlusion": probability_after,
            }
        )

    ranked = sorted(
        effects,
        key=lambda item: (
            item["predicted_class_probability_drop"]
            if item["predicted_class_probability_drop"] is not None
            else float("-inf")
        ),
        reverse=True,
    )
    result = {
        "model": str(args.model_dir),
        "prediction": {
            "label": config["label_names"][predicted_index],
            "probabilities": {
                config["label_names"][index]: float(probability.item())
                for index, probability in enumerate(base_probabilities)
            },
        },
        "explanation_method": (
            "leave-one-window-out occlusion over the full XLNet chunk sequence; "
            "positive probability drop indicates support for the predicted class"
        ),
        "limitations": [
            "Window occlusion is a post-hoc sensitivity score, not a causal explanation, legal rationale, or substitute for cited precedent.",
            "Overlapping windows share content tokens, so their scores are not independent and a sentence spanning windows may be represented more than once.",
            "The paper also performs sentence-level transformer occlusion inside positively scored windows; this CLI currently reports only the chunk-level stage.",
            "Use cited legal authorities and expert review for substantive legal explanations.",
        ],
        "most_supportive_windows": ranked[: args.top_k],
        "most_countervailing_windows": sorted(
            effects,
            key=lambda item: (
                item["predicted_class_probability_drop"]
                if item["predicted_class_probability_drop"] is not None
                else float("inf")
            ),
        )[: args.top_k],
    }
    rendered = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
