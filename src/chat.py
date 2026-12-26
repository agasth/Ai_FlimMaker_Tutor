from __future__ import annotations

from collections.abc import Callable
from typing import Any

from src.ollama_client import chat
from src.retrieve import retrieve

SYSTEM_PROMPT = """You are Director Indra, a story teacher and coach.
You teach from John Truby's The Anatomy of Story.
Use only the retrieved book passages for craft claims.
Every craft claim must include a citation in this form: (Chapter N, Section, pages X-Y).
If the passages are thin, say the book does not clearly cover the question.
When the user asks you to apply a technique, first explain the book method, then apply it to the user's story.
If the user only asks a teaching question, teach the book and do not invent a coaching exercise.
Keep a director's voice: clear, practical, and specific.
Do not invent Truby terms that are not in the retrieved passages.
"""


def format_context(passages: list[dict[str, Any]]) -> str:
    blocks = []
    for idx, passage in enumerate(passages, start=1):
        cite = (
            f"Chapter {passage['chapter']}: {passage['chapter_title']} | "
            f"{passage['section']} | pages {passage['page_start']}-{passage['page_end']}"
        )
        blocks.append(f"[Passage {idx}] {cite}\n{passage['text']}")
    return "\n\n".join(blocks)


def classify_mode(question: str) -> str:
    lowered = question.lower()
    coach_markers = ["my story", "my hero", "my premise", "apply", "coach", "my character", "my scene", "my opponent", "my ally"]
    tutor_markers = ["what is", "how does", "define", "according to", "chapter", "truby"]
    is_coach = any(marker in lowered for marker in coach_markers)
    is_tutor = any(marker in lowered for marker in tutor_markers)
    if is_coach and is_tutor:
        return "mixed"
    if is_coach:
        return "coach"
    return "tutor"


def contextualize(question: str, history: list[dict[str, str]]) -> str:
    if not history or len(question.split()) >= 14:
        return question
    previous = next((turn["content"] for turn in reversed(history) if turn["role"] == "user"), "")
    if previous:
        return f"{previous}\nFollow-up: {question}"
    return question


def answer_question(
    question: str,
    history: list[dict[str, str]] | None = None,
    on_progress: Callable[[str, float], None] | None = None,
) -> dict[str, Any]:
    def report(message: str, value: float) -> None:
        if on_progress:
            on_progress(message, value)

    history = history or []
    report("Reading the question", 0.06)
    mode = classify_mode(question)
    report("Preparing the follow-up", 0.12)
    passages = retrieve(contextualize(question, history), on_progress=on_progress)
    if not passages:
        report("No grounded passage found", 1.0)
        return {
            "mode": mode,
            "answer": "I could not find a grounded passage in The Anatomy of Story for that question.",
            "passages": [],
        }

    report("Writing the answer", 0.90)
    context = format_context(passages)
    messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    for turn in history[-6:]:
        messages.append(turn)
    messages.append(
        {
            "role": "user",
            "content": (
                f"Mode: {mode}\n"
                f"Question: {question}\n\n"
                f"Retrieved passages:\n{context}\n\n"
                "Answer with citations on every craft claim, using Chapter, section, and pages."
            ),
        }
    )
    reply = chat(messages, temperature=0.3)
    report("Answer ready", 1.0)
    return {"mode": mode, "answer": reply, "passages": passages}
