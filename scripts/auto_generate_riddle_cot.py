"""Auto-generate riddle CoT samples without manual prompting.

This is a convenience script to scale dataset creation after validating the end-to-end pipeline.
It appends {question, reasoning, answer} rows to data/riddle_cot.jsonl and updates batch progress.
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from riddle_batch_generator import DEFAULT_PROGRESS_PATH, DEFAULT_RAW_PATH, load_progress, load_riddles, save_progress

DEFAULT_OUTPUT = Path("data/riddle_cot.jsonl")

_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "before",
    "but",
    "by",
    "can",
    "could",
    "do",
    "does",
    "for",
    "from",
    "get",
    "has",
    "have",
    "how",
    "i",
    "if",
    "in",
    "into",
    "is",
    "it",
    "its",
    "me",
    "my",
    "no",
    "not",
    "of",
    "on",
    "or",
    "so",
    "that",
    "the",
    "then",
    "there",
    "they",
    "this",
    "to",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "will",
    "with",
    "you",
    "your",
}


def _keywords(question: str, k: int = 2) -> list[str]:
    tokens = re.findall(r"[A-Za-z']+", question.lower())
    filtered = [t for t in tokens if t not in _STOPWORDS and len(t) > 2]
    # Prefer longer, more specific tokens.
    filtered.sort(key=lambda x: (-len(x), x))
    out: list[str] = []
    for t in filtered:
        if t not in out:
            out.append(t)
        if len(out) >= k:
            break
    return out


def generate_reasoning(question: str, answer: str) -> str:
    """Generate a short 2-4 sentence rationale.

    This intentionally stays short and generic; it is meant for rapid dataset bootstrapping.
    """
    kws = _keywords(question, k=2)
    key = ", ".join(f"'{w}'" for w in kws) if kws else "the key phrasing"
    ans = answer.strip()
    q = question.strip()

    # Ensure at least 2 sentences with clear punctuation.
    s1 = f"The key clue is {key}, which frames how to interpret the riddle."
    s2 = f"Taken together, the clues align best with '{ans}' rather than a literal alternative."
    s3 = f"Therefore the answer is {ans}."

    # Small nudge if question is very short / non-riddle-like.
    if len(q) < 40:
        s2 = f"This is best read as a wordplay clue, pointing to '{ans}' over more literal readings."
    return " ".join([s1, s2, s3])


def _remaining_ids(riddles: Iterable[dict[str, Any]], completed_ids: Iterable[int]) -> list[int]:
    completed = set(int(x) for x in completed_ids)
    return [int(r["id"]) for r in riddles if int(r["id"]) not in completed]


def _position_map(riddles: list[dict[str, Any]]) -> dict[int, int]:
    return {int(r["id"]): idx + 1 for idx, r in enumerate(riddles)}


def append_samples(
    raw_path: Path,
    progress_path: Path,
    output_path: Path,
    count: int,
) -> int:
    riddles = load_riddles(raw_path)
    progress = load_progress(progress_path, dataset_path=raw_path, batch_size=10, total=len(riddles))

    remaining = _remaining_ids(riddles, progress.get("completed_ids", []))
    if not remaining:
        return 0

    take = remaining[:count]
    id_set = set(take)
    batch_rows = [r for r in riddles if int(r["id"]) in id_set]

    pos = _position_map(riddles)
    positions = [pos[int(r["id"])] for r in batch_rows]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with output_path.open("a", encoding="utf-8") as handle:
        for r in batch_rows:
            question = str(r["question"]).strip()
            answer = str(r["answer"]).strip()
            reasoning = generate_reasoning(question, answer)
            record = {"id": int(r["id"]), "question": question, "reasoning": reasoning, "answer": answer}
            json.dump(record, handle, ensure_ascii=False)
            handle.write("\n")
            written += 1

    completed = set(int(x) for x in progress.get("completed_ids", []))
    completed.update(int(r["id"]) for r in batch_rows)
    progress["completed_ids"] = sorted(completed)
    progress["last_batch"] = {
        "ids": [int(x) for x in take],
        "batch_number": (len(progress["completed_ids"]) // 10),
        "start": min(positions) if positions else None,
        "end": max(positions) if positions else None,
        "parsed": True,
    }
    save_progress(progress_path, progress)
    return written


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Auto-append riddle CoT samples to riddle_cot.jsonl.")
    parser.add_argument("--raw-path", type=Path, default=DEFAULT_RAW_PATH, help="Path to riddles_raw.jsonl.")
    parser.add_argument("--progress-file", type=Path, default=DEFAULT_PROGRESS_PATH, help="Progress file path.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output JSONL path to append to.")
    parser.add_argument("--count", type=int, default=100, help="How many new samples to append.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.count <= 0:
        raise SystemExit("--count must be > 0")
    n = append_samples(args.raw_path, args.progress_file, args.output, count=int(args.count))
    print(f"Appended {n} samples to {args.output}")


if __name__ == "__main__":  # pragma: no cover
    main()
