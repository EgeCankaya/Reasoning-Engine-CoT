"""Interactive workflow for generating and parsing riddle batches."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from parse_riddle_responses import DEFAULT_OUTPUT, parse_and_store
from riddle_batch_generator import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_PROGRESS_PATH,
    DEFAULT_RAW_PATH,
    SYSTEM_PROMPT,
    load_progress,
    load_riddles,
    prepare_batch,
    render_batch,
    save_progress,
)


def _read_multiline(prompt: str) -> str:
    print(prompt)
    print("Finish by pressing Enter twice (or Ctrl-Z then Enter on Windows).")
    buf: list[str] = []
    blanks = 0
    while True:
        try:
            line = input()
        except EOFError:
            break
        except KeyboardInterrupt:
            return ""

        if not line.strip():
            blanks += 1
            if blanks >= 2:
                break
        else:
            blanks = 0

        buf.append(line)
    return "\n".join(buf).strip()


def _show_status(progress: dict[str, Any]) -> None:
    total = int(progress.get("total", 0))
    completed = len(progress.get("completed_ids", []))
    remaining = max(total - completed, 0)
    print(f"Progress: {completed}/{total} completed, {remaining} remaining.")
    last_batch = progress.get("last_batch")
    if last_batch:
        status = "parsed" if last_batch.get("parsed") else "pending parse"
        print(
            f"Last batch #{last_batch.get('batch_number')} "
            f"(riddles {last_batch.get('start')}-{last_batch.get('end')}): {status}."
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interactive workflow for riddle data generation.")
    parser.add_argument("--raw-path", type=Path, default=DEFAULT_RAW_PATH, help="Path to riddles_raw.jsonl.")
    parser.add_argument(
        "--progress-file", type=Path, default=DEFAULT_PROGRESS_PATH, help="Shared progress file between steps."
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Where to append parsed samples.")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="Riddles per batch.")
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

    progress = load_progress(
        args.progress_file, dataset_path=args.raw_path, batch_size=args.batch_size, total=len(riddles)
    )
    print("Commands: next, parse, status, quit")

    while True:
        try:
            cmd = input("> ").strip().lower()
        except EOFError:
            break

        if cmd in {"q", "quit", "exit"}:
            break
        if cmd == "status":
            _show_status(progress)
            continue
        if cmd == "next":
            if progress.get("last_batch") and not progress["last_batch"].get("parsed", False):
                print("Previous batch not parsed yet. Parse it before moving on (or continue if intentional).")
            try:
                batch_info, batch_rows = prepare_batch(riddles, progress, batch_size=args.batch_size)
                save_progress(args.progress_file, progress)
                print(render_batch(batch_info, batch_rows, system_prompt=system_prompt))
            except StopIteration as exc:
                print(str(exc))
            continue
        if cmd == "parse":
            raw_text = _read_multiline("Paste the model responses for the last batch:")
            if not raw_text:
                print("No input captured; nothing parsed.")
                continue
            try:
                parse_and_store(
                    raw_text,
                    raw_path=args.raw_path,
                    progress_path=args.progress_file,
                    output_path=args.output,
                    batch_size_fallback=args.batch_size,
                    min_sentences=2,
                    strict_answer_match=True,
                )
                print(f"Responses parsed and appended to {args.output}")
                progress = load_progress(
                    args.progress_file, dataset_path=args.raw_path, batch_size=args.batch_size, total=len(riddles)
                )
            except Exception as exc:
                print(f"Failed to parse responses: {exc}")
            continue

        print("Unknown command. Use: next, parse, status, quit")


if __name__ == "__main__":  # pragma: no cover
    main()
