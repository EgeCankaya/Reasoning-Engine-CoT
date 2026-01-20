"""Evaluate riddle answering with optional adapters.

Metrics:
- tag_rate: fraction of generations containing both <thinking> and <answer>
- accuracy: exact match after normalization against expected answer
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
from pathlib import Path

from reasoning_engine_cot.inference.generator import ReasoningGenerator
from reasoning_engine_cot.inference.loader import ModelLoader


def _normalize(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate a riddle model on riddles_raw.jsonl.")
    p.add_argument("--raw", type=Path, default=Path("data/riddles_raw.jsonl"))
    p.add_argument("--cot", type=Path, default=Path("data/riddle_cot.jsonl"))
    p.add_argument("--source", type=str, default="raw", choices=["raw", "cot"], help="Which dataset to evaluate on.")
    p.add_argument("--adapter", type=str, default=None, help="Path to LoRA adapters (optional).")
    p.add_argument("--model", type=str, default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu"], help="Run eval on CPU or auto.")
    p.add_argument(
        "--prompt-mode",
        type=str,
        default="auto",
        choices=["auto", "answer_only", "cot"],
        help="Prompt format to use during evaluation.",
    )
    p.add_argument("--n", type=int, default=50, help="Number of samples to evaluate.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-new-tokens", type=int, default=200)
    p.add_argument("--show", type=int, default=0, help="Print the first N predictions for inspection.")
    return p.parse_args()


def load_items(path: Path) -> list[dict]:
    items: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                items.append(json.loads(line))
    return items


def main() -> None:
    args = parse_args()
    if args.device == "cpu":
        # Must be set before model loading; safest approach is to hide CUDA.
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    items = load_items(args.raw if args.source == "raw" else args.cot)
    random.seed(args.seed)
    sample = random.sample(items, k=min(args.n, len(items)))

    loader = ModelLoader(model_name=args.model, adapter_path=args.adapter, max_seq_length=2048, load_in_4bit=False)
    gen = ReasoningGenerator(
        loader,
        max_new_tokens=args.max_new_tokens,
        temperature=0.2,
        top_p=0.9,
        prompt_mode=str(args.prompt_mode),
    )

    total = 0
    with_tags = 0
    correct = 0

    for ex in sample:
        q = str(ex.get("question", "")).strip()
        expected = str(ex.get("answer", "")).strip()
        out = str(gen.generate(q))

        parsed = gen.parse_response(out)
        thinking = parsed.get("thinking")
        answer = parsed.get("answer")
        if thinking is not None and answer is not None:
            with_tags += 1

        pred = answer or ""
        if _normalize(pred) == _normalize(expected):
            correct += 1

        if args.show and total < args.show:
            print("---")
            print(f"Q: {q}")
            print(f"expected: {expected}")
            print(f"pred: {pred}")
            print(f"has_tags: {thinking is not None and answer is not None}")
            print(f"raw: {out.replace(chr(10), ' ')[:300]}")

        total += 1

    tag_rate = with_tags / total if total else 0.0
    acc = correct / total if total else 0.0

    print(f"samples={total}")
    print(f"tag_rate={tag_rate:.3f}")
    print(f"accuracy={acc:.3f}")


if __name__ == "__main__":  # pragma: no cover
    main()

