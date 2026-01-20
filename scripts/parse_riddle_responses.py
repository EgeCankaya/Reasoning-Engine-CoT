"""Parse GPT responses for riddle batches into training JSONL."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

from riddle_batch_generator import (
    DEFAULT_PROGRESS_PATH,
    DEFAULT_RAW_PATH,
    load_progress,
    load_riddles,
    save_progress,
)

DEFAULT_OUTPUT = Path("data/riddle_cot.jsonl")


def _normalize_answer(text: str) -> str:
    cleaned = re.sub(r"[^\w\s]", " ", text.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def _parse_pairs(raw_text: str) -> list[tuple[str, str]]:
    pattern = re.compile(r"<thinking>(.*?)</thinking>.*?<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)
    return [(thinking.strip(), answer.strip()) for thinking, answer in pattern.findall(raw_text)]


def _count_sentences(text: str) -> int:
    # Simple heuristic: count segments separated by sentence-ending punctuation that contain words.
    parts = re.split(r"[.!?]+", text)
    return sum(1 for p in parts if re.search(r"\w", p))


def _resolve_batch(riddles: list[dict[str, Any]], progress: dict[str, Any]) -> list[dict[str, Any]]:
    last_batch = progress.get("last_batch") or {}
    batch_ids = last_batch.get("ids")
    if not batch_ids:
        raise ValueError("No recorded batch to parse. Run riddle_batch_generator.py first.")

    batch_set = set(int(x) for x in batch_ids)
    ordered = [row for row in riddles if int(row["id"]) in batch_set]
    if len(ordered) != len(batch_ids):
        raise ValueError("Mismatch between progress ids and available riddles.")
    return ordered


def _append_results(
    output_path: Path, riddles: list[dict[str, Any]], parsed: list[tuple[str, str]]
) -> list[dict[str, Any]]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    records = []
    with output_path.open("a", encoding="utf-8") as handle:
        for riddle, (reasoning, answer) in zip(riddles, parsed):
            record = {
                "id": riddle["id"],
                "question": riddle["question"],
                "reasoning": reasoning,
                "answer": answer,
            }
            json.dump(record, handle, ensure_ascii=False)
            handle.write("\n")
            records.append(record)
    return records


def parse_and_store(
    raw_text: str,
    raw_path: Path,
    progress_path: Path,
    output_path: Path,
    batch_size_fallback: int = 10,
    min_sentences: int = 2,
    strict_answer_match: bool = True,
) -> int:
    riddles = load_riddles(raw_path)
    progress = load_progress(
        progress_path, dataset_path=raw_path, batch_size=batch_size_fallback, total=len(riddles)
    )
    batch_rows = _resolve_batch(riddles, progress)

    parsed_pairs = _parse_pairs(raw_text)
    if len(parsed_pairs) != len(batch_rows):
        raise ValueError(f"Parsed {len(parsed_pairs)} responses but expected {len(batch_rows)}.")

    for riddle, (reasoning, answer) in zip(batch_rows, parsed_pairs):
        if not reasoning.strip():
            raise ValueError(f"Empty reasoning for riddle id {riddle['id']}.")
        if _count_sentences(reasoning) < int(min_sentences):
            raise ValueError(f"Reasoning too short for riddle id {riddle['id']} (need {min_sentences}+ sentences).")

        expected = _normalize_answer(riddle["answer"])
        candidate = _normalize_answer(answer)
        if strict_answer_match:
            if expected != candidate:
                raise ValueError(
                    f"Answer mismatch for riddle id {riddle['id']}: expected '{riddle['answer']}', got '{answer}'."
                )
        else:
            if expected and candidate and expected not in candidate and candidate not in expected:
                raise ValueError(
                    f"Answer mismatch for riddle id {riddle['id']}: expected '{riddle['answer']}', got '{answer}'."
                )

    _append_results(output_path, batch_rows, parsed_pairs)

    completed = set(int(x) for x in progress.get("completed_ids", []))
    completed.update(int(r["id"]) for r in batch_rows)
    progress["completed_ids"] = sorted(completed)
    if progress.get("last_batch"):
        progress["last_batch"]["parsed"] = True
    save_progress(progress_path, progress)
    return len(batch_rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Parse GPT responses for the last generated riddle batch.")
    parser.add_argument("--raw-path", type=Path, default=DEFAULT_RAW_PATH, help="Path to riddles_raw.jsonl.")
    parser.add_argument(
        "--progress-file", type=Path, default=DEFAULT_PROGRESS_PATH, help="Progress file produced by the generator."
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Where to append parsed samples.")
    parser.add_argument("--input-file", type=Path, default=None, help="Optional file containing GPT output text.")
    parser.add_argument(
        "--min-sentences",
        type=int,
        default=2,
        help="Minimum number of sentences required in each <thinking> block (heuristic).",
    )
    parser.add_argument(
        "--strict-answer-match",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Require the normalized <answer> text to exactly match the expected answer (default: true).",
    )
    return parser.parse_args()


def _read_multiline_until_double_blank() -> str:
    print("Paste GPT output for the last batch, then press Enter twice to finish (or Ctrl-Z then Enter on Windows).")
    buf: list[str] = []
    blanks = 0
    while True:
        try:
            line = input()
        except EOFError:
            break

        if not line.strip():
            blanks += 1
            if blanks >= 2:
                break
        else:
            blanks = 0

        buf.append(line)
    return "\n".join(buf)


def main() -> None:
    args = parse_args()
    if args.input_file:
        raw_text = args.input_file.read_text(encoding="utf-8")
    else:
        raw_text = _read_multiline_until_double_blank()

    raw_text = raw_text.strip()
    if not raw_text:
        raise SystemExit("No input provided.")

    written = parse_and_store(
        raw_text,
        args.raw_path,
        args.progress_file,
        args.output,
        min_sentences=args.min_sentences,
        strict_answer_match=bool(args.strict_answer_match),
    )
    print(f"Appended {written} samples to {args.output}")


if __name__ == "__main__":  # pragma: no cover
    main()
