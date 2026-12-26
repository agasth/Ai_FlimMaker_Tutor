from __future__ import annotations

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
) -> dict[str, Any]:
    history = history or []
    mode = classify_mode(question)
    passages = retrieve(contextualize(question, history))
    if not passages:
        return {
            "mode": mode,
            "answer": "I could not find a grounded passage in The Anatomy of Story for that question.",
            "passages": [],
        }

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
    return {"mode": mode, "answer": reply, "passages": passages}
