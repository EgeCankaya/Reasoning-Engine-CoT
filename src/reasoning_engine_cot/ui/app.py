"""Streamlit UI for the Logic Puzzle Solver."""

from __future__ import annotations

import json
import os
from pathlib import Path

import streamlit as st

from reasoning_engine_cot.inference import ModelLoader, ReasoningGenerator
from reasoning_engine_cot.langchain.llm import ReasoningLLM


def _looks_like_adapter_dir(path: Path) -> bool:
    # PEFT adapters commonly contain adapter_config.json + weights.
    if not path.is_dir():
        return False
    if (path / "adapter_config.json").exists():
        return True
    if (path / "adapter_model.safetensors").exists():
        return True
    if (path / "adapter_model.bin").exists():
        return True
    return False


def _read_adapter_base_model(adapter_dir: Path) -> str | None:
    """Return the base model name/path the adapter was trained against (if available)."""
    try:
        cfg_path = adapter_dir / "adapter_config.json"
        if not cfg_path.exists():
            return None
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        base = str(data.get("base_model_name_or_path") or "").strip()
        return base or None
    except Exception:
        return None


def _list_riddle_adapters(models_dir: Path) -> list[Path]:
    if not models_dir.exists():
        return []
    out: list[Path] = []
    for p in models_dir.iterdir():
        if p.is_dir() and p.name.lower().startswith("riddle_adapters_") and _looks_like_adapter_dir(p):
            out.append(p)
    # Newest first by mtime.
    out.sort(key=lambda x: x.stat().st_mtime, reverse=True)
    return out


def _infer_prompt_mode_from_adapter_name(adapter_dir: Path) -> str:
    name = adapter_dir.name.lower()
    if "cot" in name:
        return "cot"
    if "answer" in name:
        return "answer_only"
    # Default: most stable for TinyLlama
    return "answer_only"


@st.cache_resource(show_spinner=True)
def get_generator(model_name: str, adapter_path: str | None, prompt_mode: str) -> ReasoningGenerator:
    loader = ModelLoader(model_name=model_name, adapter_path=adapter_path)
    return ReasoningGenerator(loader=loader, prompt_mode=prompt_mode)  # type: ignore[arg-type]


def _result_key(model_label: str, prompt_text: str) -> str:
    # Normalize prompt so the same prompt maps to the same result key.
    return f"{model_label}::{prompt_text.strip()}"


def render() -> None:
    st.set_page_config(page_title="Reasoning Engine", page_icon="🧠", layout="wide")
    st.title("Reasoning Engine - Chain-of-Thought Specialist")
    st.write("Enter a riddle, math problem, or logic query. The model will reason before answering.")

    base_model = os.getenv("MODEL_NAME", "models/base")
    st.sidebar.write(f"Base model: `{base_model}`")
    if st.sidebar.button("Clear cached model"):
        # Streamlit can cache model instances across reruns. If MODEL_NAME or adapters changed,
        # clearing cache forces a clean reload.
        st.cache_resource.clear()
        st.rerun()
    model_choice = st.sidebar.radio("Model", ["CoT Fine-Tuned", "Base Model"])
    use_langchain = st.sidebar.checkbox("Use LangChain wrapper", value=False)
    use_history = st.sidebar.checkbox("Retain chat history", value=False)
    compare_mode = st.sidebar.checkbox("Compare Base vs CoT", value=True)
    use_adapters = model_choice == "CoT Fine-Tuned"
    stream_output = st.sidebar.checkbox("Stream output (experimental)", value=False)

    # Adapter selection: prefer the newest riddle adapter under models/.
    models_dir = Path("models")
    riddle_adapters = _list_riddle_adapters(models_dir)
    env_adapter = os.getenv("ADAPTER_PATH")
    default_adapter: Path | None = None
    if env_adapter:
        cand = Path(env_adapter)
        default_adapter = cand if _looks_like_adapter_dir(cand) else None
    if default_adapter is None and riddle_adapters:
        default_adapter = riddle_adapters[0]
    if default_adapter is None and _looks_like_adapter_dir(Path("models/adapters")):
        default_adapter = Path("models/adapters")

    adapter_choices = ["(auto: latest riddle adapter)"]
    adapter_map: dict[str, Path] = {}
    for p in riddle_adapters:
        adapter_choices.append(p.name)
        adapter_map[p.name] = p

    selected_label = st.sidebar.selectbox("Riddle adapter", options=adapter_choices, index=0)
    if selected_label == "(auto: latest riddle adapter)":
        selected_adapter = default_adapter
    else:
        selected_adapter = adapter_map.get(selected_label)

    prompt_mode = _infer_prompt_mode_from_adapter_name(selected_adapter) if selected_adapter else "answer_only"
    adapter_base_model = _read_adapter_base_model(selected_adapter) if selected_adapter else None
    st.sidebar.write(f"Adapter: `{str(selected_adapter) if selected_adapter else '(none)'}`")
    st.sidebar.write(f"Prompt mode: `{prompt_mode}`")
    if adapter_base_model:
        st.sidebar.write(f"Adapter base: `{adapter_base_model}`")
    prompt = st.text_area(
        "Your question",
        height=120,
        placeholder="e.g., What is so fragile that saying its name breaks it?",
        key="prompt_text",
    )

    if use_history and "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    if "results" not in st.session_state:
        # Map: "<Model Label>::<Prompt>" -> {"thinking": str|None, "answer": str|None, "raw": str|None}
        st.session_state.results = {}

    if use_adapters and not selected_adapter:
        st.warning(
            "No riddle adapters found under `models/riddle_adapters_*` (or via ADAPTER_PATH). "
            "Train adapters, then restart the UI (or click 'Clear cached model')."
        )

    def _run_once(model_label: str, adapters: bool, prompt_text: str) -> None:
        if adapters and not selected_adapter:
            st.error(
                "No riddle adapters found. Train adapters under `models/` or set ADAPTER_PATH, or switch to Base Model."
            )
            return

        if not prompt_text.strip():
            st.warning("Please provide a question.")
            return

        # Build prompt with optional history
        full_prompt = prompt_text
        if use_history and st.session_state.get("chat_history"):
            history_lines = []
            for h in st.session_state.chat_history[-5:]:
                history_lines.append(f"Q: {h['q']}\nA: {h['a']}")
            history_block = "\n\n".join(history_lines)
            full_prompt = f"Previous exchanges:\n{history_block}\n\nCurrent question: {prompt_text}"

        if use_langchain:
            llm = ReasoningLLM(use_adapters=adapters)
            output = llm.invoke(full_prompt)
            thinking, answer = ReasoningGenerator._extract_partial_sections(output)
            st.session_state.results[_result_key(model_label, prompt_text)] = {
                "thinking": thinking,
                "answer": answer or output,
                "raw": output,
            }
        else:
            adapter_path = str(selected_adapter) if adapters and selected_adapter else None
            # Prefer loading the base model that the adapter was trained against.
            # If the user has MODEL_NAME pointing to a different base (e.g. models/base for a different model),
            # applying the adapter will fail.
            preferred_base = adapter_base_model if adapters and adapter_base_model else base_model
            try:
                generator = get_generator(model_name=preferred_base, adapter_path=adapter_path, prompt_mode=prompt_mode)
            except RuntimeError as exc:
                # If we tried the UI base model and it failed, retry using the adapter's recorded base model.
                # (Streamlit does not cache exceptions from cache_resource, so retry is safe.)
                msg = str(exc)
                if (
                    adapters
                    and adapter_base_model
                    and preferred_base != adapter_base_model
                    and "Failed to load adapters" in msg
                ):
                    generator = get_generator(
                        model_name=adapter_base_model, adapter_path=adapter_path, prompt_mode=prompt_mode
                    )
                else:
                    raise
            final_answer = None
            final_thinking = None
            raw_buffer = ""

            if stream_output:
                for chunk in generator.stream_with_parsing(full_prompt):
                    if chunk["type"] == "thinking":
                        final_thinking = chunk["content"]
                    if chunk["type"] == "answer":
                        final_answer = chunk["content"]
            else:
                raw_buffer = str(generator.generate(full_prompt, stream=False))
                parsed = generator.parse_response(raw_buffer)
                final_thinking = parsed.get("thinking")
                final_answer = parsed.get("answer")

            st.session_state.results[_result_key(model_label, prompt_text)] = {
                "thinking": final_thinking,
                "answer": final_answer,
                "raw": raw_buffer or None,
            }

        if use_history:
            # Store the answer for conversational context.
            res = st.session_state.results.get(_result_key(model_label, prompt_text)) or {}
            st.session_state.chat_history.append({"q": prompt_text, "a": res.get("answer") or ""})

    col_run1, col_run2 = st.columns(2)
    with col_run1:
        solve_clicked = st.button(f"Solve with {model_choice}")
    with col_run2:
        run_both_clicked = st.button("Run both (Base + CoT)")

    if solve_clicked:
        with st.spinner(f"Generating ({model_choice})..."):
            _run_once(model_choice, use_adapters, prompt)

    if run_both_clicked:
        if not prompt.strip():
            st.warning("Please provide a question.")
        else:
            with st.spinner("Generating (Base Model)..."):
                _run_once("Base Model", False, prompt)
            with st.spinner("Generating (CoT Fine-Tuned)..."):
                _run_once("CoT Fine-Tuned", True, prompt)

    def _render_result_box(model_label: str) -> None:
        res = st.session_state.results.get(_result_key(model_label, prompt)) if prompt.strip() else None
        st.subheader(model_label)
        if not prompt.strip():
            st.info("Enter a question above to see results.")
            return
        if not res:
            st.info("No result yet. Click Solve (or Run both).")
            return
        thinking = res.get("thinking")
        answer = res.get("answer")
        thinking_expander = st.expander("Thinking Process...", expanded=False)
        if thinking:
            # Use plain text to avoid syntax highlighting / multi-color rendering.
            thinking_expander.text(thinking)
        else:
            thinking_expander.write("(no thinking detected)")
        st.markdown("**Answer**")
        if answer:
            st.success(answer)
        else:
            st.warning("No answer detected.")

    if compare_mode:
        left, right = st.columns(2)
        with left:
            _render_result_box("Base Model")
        with right:
            _render_result_box("CoT Fine-Tuned")
    else:
        _render_result_box(model_choice)


def main() -> None:  # pragma: no cover
    render()


if __name__ == "__main__":  # pragma: no cover
    main()
