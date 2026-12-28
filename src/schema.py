from __future__ import annotations

import json
import re
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

AnswerMode = Literal["teach", "coach", "mixed"]

FALLBACK_ANSWER = (
    "I found relevant pages, but I could not produce a fully cited answer."
)


class Citation(BaseModel):
    chapter: int = Field(ge=1, le=11)
    section: str
    page_start: int = Field(ge=1)
    page_end: int = Field(ge=1)


class DirectorAnswer(BaseModel):
    mode: AnswerMode
    short_answer: str = ""
    book_meaning: str = ""
    example: str = ""
    coaching_step: str = ""
    citations: list[Citation] = Field(default_factory=list)


def answer_schema() -> dict[str, Any]:
    return DirectorAnswer.model_json_schema()


def extract_json_object(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("Model reply did not contain a JSON object.")
    return cleaned[start : end + 1]


def parse_answer(text: str) -> DirectorAnswer:
    payload = json.loads(extract_json_object(text))
    return DirectorAnswer.model_validate(payload)


def citation_line(citation: Citation) -> str:
    pages = (
        str(citation.page_start)
        if citation.page_start == citation.page_end
        else f"{citation.page_start}-{citation.page_end}"
    )
    section = citation.section.strip() or "Untitled section"
    return f"(Chapter {citation.chapter}, {section}, pages {pages})"


def render_answer(answer: DirectorAnswer) -> str:
    blocks: list[str] = []
    if answer.mode in {"teach", "mixed"}:
        blocks.extend(
            [
                f"**Short answer**\n\n{answer.short_answer.strip()}",
                f"**What Truby means**\n\n{answer.book_meaning.strip()}",
                f"**Book example**\n\n{answer.example.strip()}",
            ]
        )
    if answer.mode == "coach":
        blocks.append(f"**Book rule**\n\n{answer.book_meaning.strip()}")
        blocks.append(f"**What your story is doing**\n\n{answer.short_answer.strip()}")
        blocks.append(f"**One next step**\n\n{answer.coaching_step.strip()}")
    elif answer.mode == "mixed":
        blocks.append(f"**One next step**\n\n{answer.coaching_step.strip()}")
    citation_text = "\n\n".join(citation_line(item) for item in answer.citations)
    blocks.append(f"**Citations**\n\n{citation_text}")
    return "\n\n".join(blocks)


def parse_error_message(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        return "The model reply did not match the required answer fields."
    return str(exc) or "The model reply could not be parsed."
