"""Build a high-quality subset of riddle CoT samples.

This repo's `data/riddle_cot.jsonl` may contain a mix of:
- Manually-written chains (from batch XML parsing)
- Auto-generated or templated reasoning (useful for bootstrapping but noisy)

This script filters to a smaller, higher-quality set for training.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def _count_sentences(text: str) -> int:
    parts = re.split(r"[.!?]+", text)
    return sum(1 for p in parts if re.search(r"\w", p))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Filter riddle_cot.jsonl to a high-quality subset.")
    p.add_argument("--input", type=Path, default=Path("data/riddle_cot.jsonl"))
    p.add_argument("--output", type=Path, default=Path("data/riddle_cot_hq.jsonl"))
    p.add_argument("--min-sentences", type=int, default=3)
    p.add_argument("--min-chars", type=int, default=180, help="Minimum reasoning character length.")
    p.add_argument(
        "--exclude-regex",
        type=str,
        default=r"Taken together, the clues align best|Therefore the answer is",
        help="Case-insensitive regex; if it matches reasoning, the row is excluded.",
    )
    p.add_argument("--max", type=int, default=0, help="Optional cap on number of rows (0 = no cap).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    exclude_re = re.compile(args.exclude_regex, re.IGNORECASE) if args.exclude_regex else None

    kept = 0
    seen_questions: set[str] = set()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as out:
        with args.input.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                ex = json.loads(line)
                q = str(ex.get("question", "")).strip()
                r = str(ex.get("reasoning", "")).strip()
                a = str(ex.get("answer", "")).strip()
                if not q or not r or not a:
                    continue

                # De-dup by question (exact string).
                if q in seen_questions:
                    continue
                seen_questions.add(q)

                if len(r) < int(args.min_chars):
                    continue
                if _count_sentences(r) < int(args.min_sentences):
                    continue
                if exclude_re and exclude_re.search(r):
                    continue

                out.write(json.dumps({"question": q, "reasoning": r, "answer": a}, ensure_ascii=False) + "\n")
                kept += 1
                if args.max and kept >= int(args.max):
                    break

    print(f"wrote={kept} -> {args.output}")


if __name__ == "__main__":  # pragma: no cover
    main()

