from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

from src.attachments import Attachment, attachment_block, attachment_excerpt, count_tokens
from src.casual import (
    NO_PASSAGE_ANSWER,
    casual_reply,
    is_casual,
    is_casual_with_attachment,
    last_book_question,
    wants_feedback,
)
from src.config import ATTACHMENT_ANSWER_RESERVE, CONTEXT_TOKENS
from src.guardrails import check_answer
from src.ollama_client import chat
from src.retrieve import retrieve
from src.rewrite import hinted_chapters
from src.schema import (
    FALLBACK_ANSWER,
    DirectorAnswer,
    answer_schema,
    parse_answer,
    parse_error_message,
    render_answer,
)

SYSTEM_PROMPT = """You are Director Indra, a story teacher and coach.
You teach from John Truby's The Anatomy of Story.
Use only the retrieved book passages for craft claims.
Every craft claim must include a citation in this form: (Chapter N, Section, pages X-Y).
If the passages are thin, say the book does not clearly cover the question.
When the user asks you to apply a technique, first explain the book method, then apply it to the user's story.
If the user only asks a teaching question, teach the book and do not invent a coaching exercise.
Keep a director's voice: clear, practical, and specific.
Do not invent Truby terms that are not in the retrieved passages.
Return only one JSON object that matches the required answer fields.
"""

TEACH_EXAMPLE = """{
  "mode": "teach",
  "short_answer": "A designing principle is the internal logic that organizes the whole story.",
  "book_meaning": "Truby treats the designing principle as the story process plus an original execution.",
  "example": "The book uses a journey, such as a trip down a river, as one way a designing principle can organize a story.",
  "coaching_step": "",
  "citations": [{"chapter": 2, "section": "Step 4: Find the Designing Principle", "page_start": 30, "page_end": 31}]
}"""

COACH_EXAMPLE = """{
  "mode": "coach",
  "short_answer": "Your hero, opponent, and ally currently want different things, which can create opposition.",
  "book_meaning": "A character web places characters in opposition so each one reveals a different side of the hero.",
  "example": "",
  "coaching_step": "Give the opponent a goal that directly blocks the hero's desire, and give the ally a safer goal that still pressures the hero.",
  "citations": [{"chapter": 4, "section": "Character Web", "page_start": 90, "page_end": 92}]
}"""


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


def classify_attachment_mode(question: str) -> str:
    mode = classify_mode(question)
    if mode != "tutor":
        return mode
    lowered = question.lower()
    teaching = any(marker in lowered for marker in ["what is", "how does", "define", "according to", "chapter", "truby"])
    words = set(re.findall(r"[a-z]+", lowered))
    refers_to_attachment = bool(
        words & {"this", "my", "it", "here", "attached", "attachment", "image", "document", "file", "picture", "photo"}
    )
    if teaching and not refers_to_attachment and not wants_feedback(question):
        return "tutor"
    if teaching and "according to" in lowered:
        return "mixed"
    return "coach"


def attachment_query(question: str, attachment: Attachment) -> str:
    hint = ""
    if not hinted_chapters(question):
        if attachment.kind == "image" and not attachment.scanned:
            hint = "story world setting symbol"
        else:
            hint = "scene construction dialogue character"
    return " ".join(part for part in [question, hint, attachment_excerpt(attachment)] if part)


def answer_mode(mode: str) -> str:
    if mode == "tutor":
        return "teach"
    return mode


def contextualize(question: str, history: list[dict[str, str]]) -> str:
    if not history or len(question.split()) >= 14:
        return question
    previous = last_book_question(history)
    if previous:
        return f"{previous}\nFollow-up: {question}"
    return question


def required_fields(mode: str) -> str:
    if mode == "teach":
        return (
            "mode, short_answer, book_meaning, example, citations. "
            "Leave coaching_step empty."
        )
    if mode == "coach":
        return (
            "mode, short_answer, book_meaning, coaching_step, citations. "
            "Put the book rule in book_meaning and what the user's story is doing in short_answer. "
            "Leave example empty unless a book example is needed."
        )
    return "mode, short_answer, book_meaning, example, coaching_step, citations."


def allowed_citations(passages: list[dict[str, Any]]) -> str:
    lines = []
    for passage in passages:
        lines.append(
            f"- Chapter {passage['chapter']}, {passage['section']}, "
            f"pages {passage['page_start']}-{passage['page_end']}"
        )
    return "\n".join(lines)


def build_messages(
    question: str,
    history: list[dict[str, str]],
    mode: str,
    passages: list[dict[str, Any]],
    repair_notes: list[str] | None = None,
    attachment: Attachment | None = None,
) -> list[dict[str, str]]:
    context = format_context(passages)
    messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    if attachment is None:
        for turn in history[-6:]:
            messages.append(turn)
        attached = ""
        closing = "Fill the JSON fields from these passages only."
    else:
        for turn in history[-4:]:
            content = turn.get("content", "")
            if len(content) > 500:
                content = content[:500].rsplit(" ", 1)[0] + "..."
            messages.append({"role": turn.get("role", "user"), "content": content})
        attached = f"{attachment_block(attachment)}\n\n"
        closing = (
            "Take craft rules, book meaning, and citations only from the retrieved passages. "
            "Take the user's story details only from the attachment. "
            "Never cite the attachment."
        )
    repair = ""
    if repair_notes:
        repair = (
            "The previous reply failed these checks:\n- "
            + "\n- ".join(repair_notes)
            + "\nRewrite the JSON using only the retrieved passages.\n"
            "Use only these citation ranges:\n"
            f"{allowed_citations(passages)}\n"
        )
    messages.append(
        {
            "role": "user",
            "content": (
                f"Mode: {mode}\n"
                f"Question: {question}\n\n"
                f"Required JSON fields: {required_fields(mode)}\n"
                "Citations must use chapter, section, page_start, and page_end from the retrieved passages.\n"
                "Allowed citation ranges:\n"
                f"{allowed_citations(passages)}\n"
                "Teaching example:\n"
                f"{TEACH_EXAMPLE}\n\n"
                "Coaching example:\n"
                f"{COACH_EXAMPLE}\n\n"
                f"{repair}"
                f"{attached}"
                f"Retrieved passages:\n{context}\n\n"
                f"{closing}"
            ),
        }
    )
    return messages


def generate_structured_answer(
    question: str,
    history: list[dict[str, str]],
    mode: str,
    passages: list[dict[str, Any]],
    repair_notes: list[str] | None = None,
    attachment: Attachment | None = None,
) -> tuple[DirectorAnswer | None, list[str]]:
    raw = chat(
        build_messages(question, history, mode, passages, repair_notes, attachment),
        temperature=0.2,
        schema=answer_schema(),
    )
    try:
        parsed = parse_answer(raw)
    except Exception as exc:
        return None, [parse_error_message(exc)]
    failures = check_answer(parsed, passages, mode, attachment.text if attachment else "")
    if failures:
        return parsed, failures
    return parsed, []


def fit_passages(
    question: str,
    history: list[dict[str, str]],
    mode: str,
    passages: list[dict[str, Any]],
    attachment: Attachment,
) -> list[dict[str, Any]]:
    budget = CONTEXT_TOKENS - ATTACHMENT_ANSWER_RESERVE
    selected = list(passages)
    while len(selected) > 1:
        messages = build_messages(question, history, mode, selected, ["repair"] * 3, attachment)
        used = sum(count_tokens(message["content"]) for message in messages)
        if used <= budget:
            break
        selected.pop()
    return selected


def answer_question(
    question: str,
    history: list[dict[str, str]] | None = None,
    on_progress: Callable[[str, float], None] | None = None,
    attachment: Attachment | None = None,
    attachment_is_new: bool = True,
) -> dict[str, Any]:
    def report(message: str, value: float) -> None:
        if on_progress:
            on_progress(message, value)

    history = history or []
    report("Reading the question", 0.06)
    if attachment is None:
        casual = is_casual(question, history)
    else:
        casual = is_casual_with_attachment(question, history, attachment, is_new=attachment_is_new)
    if casual:
        report("Writing the answer", 0.5)
        reply = casual_reply(question, history, attachment)
        report("Answer ready", 1.0)
        return {"mode": "casual", "answer": reply, "passages": [], "sections": None}

    if attachment is None:
        mode = answer_mode(classify_mode(question))
        report("Preparing the follow-up", 0.12)
        passages = retrieve(contextualize(question, history), on_progress=on_progress)
    else:
        mode = answer_mode(classify_attachment_mode(question))
        report("Preparing the follow-up", 0.12)
        search = question if attachment_is_new else contextualize(question, history)
        passages = retrieve(attachment_query(search, attachment), on_progress=on_progress)
        passages = fit_passages(question, history, mode, passages, attachment)
    if not passages:
        report("No grounded passage found", 1.0)
        return {
            "mode": mode,
            "answer": NO_PASSAGE_ANSWER,
            "passages": [],
            "sections": None,
        }

    report("Writing the answer", 0.90)
    parsed, failures = generate_structured_answer(question, history, mode, passages, attachment=attachment)
    report("Checking the answer", 0.95)
    if failures:
        report("Repairing the answer", 0.97)
        parsed, failures = generate_structured_answer(
            question,
            history,
            mode,
            passages,
            repair_notes=failures,
            attachment=attachment,
        )
        report("Checking the answer", 0.98)

    if parsed is None or failures:
        report("Answer ready", 1.0)
        return {
            "mode": mode,
            "answer": FALLBACK_ANSWER,
            "passages": passages,
            "sections": None,
        }

    report("Answer ready", 1.0)
    return {
        "mode": mode,
        "answer": render_answer(parsed),
        "passages": passages,
        "sections": parsed.model_dump(),
    }
