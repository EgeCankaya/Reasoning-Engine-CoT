"""Download and normalize the RiddleSense dataset into JSONL."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from datasets import DatasetDict, load_dataset

DEFAULT_DATASET = "INK-USC/riddle_sense"
DEFAULT_OUTPUT = Path("data/riddles_raw.jsonl")
DEFAULT_SPLITS = ("train", "validation")


def _extract_choice_answer(example: dict[str, Any]) -> tuple[str, list[dict[str, str]]]:
    choices = example.get("choices") or {}
    labels = [str(label) for label in choices.get("label", [])]
    texts = [str(text) for text in choices.get("text", [])]
    choice_rows = [{"label": label, "text": text} for label, text in zip(labels, texts)]
    mapping = {row["label"]: row["text"] for row in choice_rows}

    answer_key = str(example.get("answerKey", "")).strip()
    if not answer_key or answer_key not in mapping:
        raise ValueError(f"Missing/invalid answerKey '{answer_key}' in choices {list(mapping.keys())}")

    answer_text = str(mapping[answer_key]).strip()
    if not answer_text:
        raise ValueError("Resolved answer text is empty.")
    return answer_text, choice_rows


def _normalize_samples(raw_ds: DatasetDict, dataset_name: str, splits: tuple[str, ...]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for split_name, split in raw_ds.items():
        if split_name not in splits:
            continue
        for _row_idx, row in enumerate(split):
            question = str(row.get("question", "")).strip()
            if not question:
                raise ValueError(f"Found empty question in split '{split_name}'.")

            try:
                answer_text, choice_rows = _extract_choice_answer(row)
            except ValueError:
                # Some datasets ship unlabeled test splits (answerKey="").
                # We skip rows we can't supervise on.
                continue
            record = {
                "id": len(records),
                "split": split_name,
                "dataset": dataset_name,
                "question": question,
                "answer": answer_text,
                "choices": choice_rows,
                "answer_label": str(row.get("answerKey", "")).strip(),
            }
            records.append(record)
    return records


def _write_jsonl(records: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for record in records:
            json.dump(record, handle, ensure_ascii=False)
            handle.write("\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download and flatten the RiddleSense dataset.")
    parser.add_argument("--dataset-name", type=str, default=DEFAULT_DATASET, help="Hugging Face dataset name.")
    parser.add_argument(
        "--splits",
        type=str,
        default=",".join(DEFAULT_SPLITS),
        help="Comma-separated splits to include (default: train,validation).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Where to write riddles_raw.jsonl (JSONL with question/answer).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite the output file if it already exists.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists() and not args.force:
        raise SystemExit(f"{args.output} already exists. Use --force to overwrite.")

    splits = tuple(s.strip() for s in str(args.splits).split(",") if s.strip())
    if not splits:
        raise SystemExit("No splits provided. Example: --splits train,validation")

    try:
        raw_dataset = load_dataset(args.dataset_name, trust_remote_code=True)
    except Exception as exc:
        raise SystemExit(
            f"Failed to load dataset '{args.dataset_name}'.\n"
            "If you're following the default pipeline, the expected dataset is 'INK-USC/riddle_sense'.\n"
            "Tip: open the dataset page in a browser and verify the identifier.\n"
            f"Original error: {type(exc).__name__}: {exc}"
        ) from exc
    if not isinstance(raw_dataset, DatasetDict):
        raise SystemExit(f"Expected DatasetDict from '{args.dataset_name}', got {type(raw_dataset)}")

    records = _normalize_samples(raw_dataset, dataset_name=args.dataset_name, splits=splits)
    _write_jsonl(records, args.output)

    total = len(records)
    split_sizes = {name: len(split) for name, split in raw_dataset.items()}
    print(
        f"Wrote {total} riddles to {args.output} (included splits={list(splits)}) "
        f"(splits: {', '.join(f'{k}={v}' for k, v in split_sizes.items())})"
    )


if __name__ == "__main__":  # pragma: no cover
    main()
