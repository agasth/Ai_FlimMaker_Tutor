from __future__ import annotations

from typing import Any

from src.schema import DirectorAnswer

WATCHED_TERMS = [
    "designing principle",
    "moral argument",
    "character web",
    "fake-ally",
    "fake ally",
    "story world",
    "symbol web",
    "scene weave",
    "symphonic dialogue",
    "self-revelation",
    "psychological need",
    "moral need",
    "twenty-two",
    "premise",
]


def _filled(value: str) -> bool:
    return bool(value and value.strip())


def _answer_text(answer: DirectorAnswer) -> str:
    return " ".join(
        [
            answer.short_answer,
            answer.book_meaning,
            answer.example,
            answer.coaching_step,
        ]
    ).lower()


def _passage_text(passages: list[dict[str, Any]]) -> str:
    return " ".join(
        f"{item.get('chapter_title', '')} {item.get('section', '')} {item.get('text', '')}"
        for item in passages
    ).lower()


def _pages_overlap(start: int, end: int, passage: dict[str, Any]) -> bool:
    return not (end < int(passage["page_start"]) or start > int(passage["page_end"]))


def check_answer(
    answer: DirectorAnswer,
    passages: list[dict[str, Any]],
    expected_mode: str,
    attachment_text: str = "",
) -> list[str]:
    failures: list[str] = []
    if answer.mode != expected_mode:
        failures.append(f"Mode must be {expected_mode}.")

    if expected_mode in {"teach", "mixed"}:
        if not _filled(answer.short_answer):
            failures.append("Teaching answers need a short answer.")
        if not _filled(answer.example):
            failures.append("Teaching answers need a book example.")
    if expected_mode in {"teach", "coach", "mixed"} and not _filled(answer.book_meaning):
        failures.append("The answer needs the book meaning or book rule.")
    if expected_mode in {"coach", "mixed"}:
        if not _filled(answer.short_answer):
            failures.append("Coaching answers need a note on what the story is doing.")
        if not _filled(answer.coaching_step):
            failures.append("Coaching answers need one next step.")
    if expected_mode == "teach" and _filled(answer.coaching_step):
        failures.append("A teaching answer must not include a coaching step.")

    if not answer.citations:
        failures.append("The answer needs at least one citation.")

    retrieved_chapters = {int(item["chapter"]) for item in passages}
    for citation in answer.citations:
        if citation.page_end < citation.page_start:
            failures.append("A citation has an invalid page range.")
            continue
        if citation.chapter not in retrieved_chapters:
            failures.append(
                f"Citation chapter {citation.chapter} was not in the retrieved passages."
            )
            continue
        chapter_passages = [
            item for item in passages if int(item["chapter"]) == citation.chapter
        ]
        if not any(
            _pages_overlap(citation.page_start, citation.page_end, item)
            for item in chapter_passages
        ):
            failures.append(
                "Citation pages "
                f"{citation.page_start}-{citation.page_end} were not in the retrieved passages."
            )

    answer_blob = _answer_text(answer)
    passage_blob = f"{_passage_text(passages)} {attachment_text.lower()}"
    for term in WATCHED_TERMS:
        if term in answer_blob and term not in passage_blob:
            failures.append(f"The answer used '{term}', which is not in the retrieved passages.")

    return failures
