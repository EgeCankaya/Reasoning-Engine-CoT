"""Generate riddle batches for manual prompting."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Iterable

DEFAULT_RAW_PATH = Path("data/riddles_raw.jsonl")
DEFAULT_PROGRESS_PATH = Path("data/.batch_progress.json")
DEFAULT_BATCH_SIZE = 10

SYSTEM_PROMPT = (
    "You are an expert riddle solver who thinks step-by-step. When given riddles with their answers, "
    "generate detailed reasoning that explains HOW to arrive at each answer.\n\n"
    "Your reasoning should demonstrate:\n"
    "1. Identify key words/phrases - What words have double meanings or are unusual?\n"
    "2. Consider literal vs figurative - Is the riddle using metaphor or wordplay?\n"
    "3. Eliminate wrong interpretations - What assumptions might mislead someone?\n"
    "4. Connect clues to answer - How does each clue point to the solution?\n\n"
    "OUTPUT FORMAT (strict, for each riddle):\n"
    "<thinking>\n"
    "[Your step-by-step reasoning here - be thorough but concise, 3-6 sentences]\n"
    "</thinking>\n"
    "<answer>[the provided answer, exactly as given]</answer>\n\n"
    "Generate responses for ALL riddles in the batch, numbered to match."
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            items.append(json.loads(line))
    return items


def load_riddles(raw_path: Path) -> list[dict[str, Any]]:
    if not raw_path.exists():
        raise FileNotFoundError(f"Riddle source file not found: {raw_path}")
    riddles = _read_jsonl(raw_path)
    normalized: list[dict[str, Any]] = []
    for idx, row in enumerate(riddles):
        rid = row.get("id", idx)
        try:
            rid_int = int(rid)
        except (TypeError, ValueError):
            rid_int = idx
        normalized.append(
            {
                "id": rid_int,
                "question": str(row.get("question", "")).strip(),
                "answer": str(row.get("answer", "")).strip(),
                "split": row.get("split"),
            }
        )
    return normalized


def _default_progress(dataset_path: Path, batch_size: int, total: int) -> dict[str, Any]:
    return {
        "dataset_path": str(dataset_path),
        "batch_size": batch_size,
        "total": total,
        "completed_ids": [],
        "last_batch": None,
    }


def load_progress(progress_path: Path, dataset_path: Path, batch_size: int, total: int) -> dict[str, Any]:
    if not progress_path.exists():
        return _default_progress(dataset_path, batch_size, total)

    with progress_path.open("r", encoding="utf-8") as handle:
        progress = json.load(handle)

    if str(progress.get("dataset_path")) != str(dataset_path):
        # Reset if the dataset changed to avoid mismatched indices.
        return _default_progress(dataset_path, batch_size, total)

    progress["completed_ids"] = sorted({int(x) for x in progress.get("completed_ids", [])})
    progress["batch_size"] = int(progress.get("batch_size", batch_size))
    progress["total"] = int(progress.get("total", total))
    progress["last_batch"] = progress.get("last_batch")
    return progress


def save_progress(progress_path: Path, progress: dict[str, Any]) -> None:
    progress_path.parent.mkdir(parents=True, exist_ok=True)
    with progress_path.open("w", encoding="utf-8") as handle:
        json.dump(progress, handle, indent=2)


def _remaining_ids(riddles: Iterable[dict[str, Any]], completed_ids: Iterable[int]) -> list[int]:
    completed_set = set(int(x) for x in completed_ids)
    return [int(row["id"]) for row in riddles if int(row["id"]) not in completed_set]


def prepare_batch(
    riddles: list[dict[str, Any]], progress: dict[str, Any], batch_size: int
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    remaining = _remaining_ids(riddles, progress.get("completed_ids", []))
    if not remaining:
        raise StopIteration("All riddles have been processed.")

    batch_ids = remaining[:batch_size]
    batch_set = set(batch_ids)
    ordered = [row for row in riddles if int(row["id"]) in batch_set]

    position_map = {int(row["id"]): idx + 1 for idx, row in enumerate(riddles)}
    positions = [position_map[int(row["id"])] for row in ordered]

    batch_number = (len(progress.get("completed_ids", [])) // batch_size) + 1
    batch_info = {
        "batch_number": batch_number,
        "ids": batch_ids,
        "positions": positions,
        "start": min(positions),
        "end": max(positions),
        "total": len(riddles),
        "batch_size": batch_size,
    }

    progress["last_batch"] = {
        "ids": batch_ids,
        "batch_number": batch_number,
        "start": batch_info["start"],
        "end": batch_info["end"],
        "parsed": False,
    }
    return batch_info, ordered


def render_batch(batch_info: dict[str, Any], riddles: list[dict[str, Any]], system_prompt: str = SYSTEM_PROMPT) -> str:
    header = (
        f"BATCH {batch_info['batch_number']} of "
        f"{math.ceil(batch_info['total'] / batch_info['batch_size'])} "
        f"(riddles {batch_info['start']}-{batch_info['end']} of {batch_info['total']})"
    )

    lines = [
        "SYSTEM PROMPT",
        system_prompt,
        "",
        header,
        "---",
    ]

    for local_idx, row in enumerate(riddles, start=1):
        question = row["question"]
        answer = row["answer"]
        lines.append(f"{local_idx}. Riddle: \"{question}\"")
        lines.append(f"   Answer: \"{answer}\"")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate riddle batches for manual prompting.")
    parser.add_argument("--raw-path", type=Path, default=DEFAULT_RAW_PATH, help="Path to riddles_raw.jsonl.")
    parser.add_argument(
        "--progress-file", type=Path, default=DEFAULT_PROGRESS_PATH, help="Path to progress tracking JSON file."
    )
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="Number of riddles per batch.")
    parser.add_argument(
        "--system-prompt-file", type=Path, default=None, help="Optional file containing a custom system prompt."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    riddles = load_riddles(args.raw_path)
    system_prompt = SYSTEM_PROMPT
    if args.system_prompt_file:
        system_prompt = args.system_prompt_file.read_text(encoding="utf-8").strip()

    progress = load_progress(args.progress_file, dataset_path=args.raw_path, batch_size=args.batch_size, total=len(riddles))
    if progress.get("last_batch") and not progress["last_batch"].get("parsed", False):
        print("Note: previous batch has not been parsed yet. Continue when ready.\n")

    batch_info, batch_rows = prepare_batch(riddles, progress, batch_size=args.batch_size)
    save_progress(args.progress_file, progress)

    print(render_batch(batch_info, batch_rows, system_prompt=system_prompt))


if __name__ == "__main__":  # pragma: no cover
    main()
