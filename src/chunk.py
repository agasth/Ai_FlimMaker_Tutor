from __future__ import annotations

import json
import re
from typing import Any

import tiktoken

from src.config import (
    CHILD_OVERLAP_TOKENS,
    CHILD_TARGET_TOKENS,
    CHILDREN_PATH,
    PAGES_PATH,
    PARENT_MAX_TOKENS,
    PARENTS_PATH,
    WORK_TITLES,
)

ENCODER = tiktoken.get_encoding("cl100k_base")
HEADING_RE = re.compile(r"^[A-Z0-9][A-Z0-9 \-–—'’/,&:]{6,}$")
EXERCISE_RE = re.compile(r"writing exercise", re.I)
STEP_RE = re.compile(r"^(?:\d+\.|■)\s+")


def token_len(text: str) -> int:
    return len(ENCODER.encode(text))


def detect_work_title(text: str) -> str | None:
    lowered = text.lower()
    for title in WORK_TITLES:
        if title.lower() in lowered:
            return title
    return None


def detect_chunk_type(section: str, text: str) -> str:
    blob = f"{section}\n{text}"
    if EXERCISE_RE.search(blob):
        return "exercise"
    if "KEY POINT" in blob:
        return "key_point"
    if "TECHNIQUE" in section.upper():
        return "technique"
    if STEP_RE.search(text) and len(re.findall(r"^\d+\.", text, re.M)) >= 3:
        return "step_list"
    if detect_work_title(blob):
        return "example"
    return "concept"


def is_heading(line: str) -> bool:
    stripped = line.strip()
    if len(stripped) < 7 or len(stripped) > 80:
        return False
    if stripped.isupper() and HEADING_RE.match(stripped):
        return True
    if EXERCISE_RE.search(stripped):
        return True
    if stripped in WORK_TITLES or stripped.rstrip(":") in WORK_TITLES:
        return True
    if stripped.endswith("SCENE WEAVE") or stripped.endswith("Scene Weave"):
        return True
    return False


def split_sections(pages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    sections: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None

    def start_section(page: dict[str, Any], heading: str) -> dict[str, Any]:
        return {
            "chapter": page["chapter"],
            "chapter_title": page["chapter_title"],
            "section": heading,
            "page_start": page["page"],
            "page_end": page["page"],
            "lines": [],
        }

    for page in pages:
        if not page["text"].strip():
            continue
        lines = page["text"].splitlines()
        if current is None:
            current = start_section(page, page["chapter_title"])
        elif current["chapter"] != page["chapter"]:
            if current["lines"]:
                sections.append(current)
            current = start_section(page, page["chapter_title"])
        for line in lines:
            if is_heading(line) and current["lines"]:
                current["page_end"] = page["page"]
                sections.append(current)
                current = start_section(page, line.strip())
                continue
            current["lines"].append(line)
            current["page_end"] = page["page"]
    if current and current["lines"]:
        sections.append(current)

    parents: list[dict[str, Any]] = []
    for section in sections:
        text = "\n".join(section["lines"]).strip()
        if token_len(text) < 40:
            if parents:
                parents[-1]["text"] = (parents[-1]["text"] + "\n" + text).strip()
                parents[-1]["page_end"] = section["page_end"]
            continue
        chunks = split_parent_text(text)
        for idx, chunk in enumerate(chunks, start=1):
            parent_id = f"p{section['chapter']:02d}_{section['page_start']:03d}_{len(parents)+1:03d}"
            parents.append(
                {
                    "parent_id": parent_id,
                    "chapter": section["chapter"],
                    "chapter_title": section["chapter_title"],
                    "section": section["section"],
                    "page_start": section["page_start"],
                    "page_end": section["page_end"],
                    "chunk_type": detect_chunk_type(section["section"], chunk),
                    "work_title": detect_work_title(chunk) or "",
                    "text": chunk,
                }
            )
    return parents


def split_parent_text(text: str) -> list[str]:
    if token_len(text) <= PARENT_MAX_TOKENS:
        return [text]
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    if len(paragraphs) == 1:
        paragraphs = [line for line in text.splitlines() if line.strip()]
    chunks: list[str] = []
    buf: list[str] = []
    for para in paragraphs:
        candidate = "\n\n".join(buf + [para])
        if buf and token_len(candidate) > PARENT_MAX_TOKENS:
            chunks.append("\n\n".join(buf))
            buf = [para]
        else:
            buf.append(para)
    if buf:
        chunks.append("\n\n".join(buf))
    return chunks


def split_children(parent: dict[str, Any]) -> list[dict[str, Any]]:
    tokens = ENCODER.encode(parent["text"])
    children: list[dict[str, Any]] = []
    start = 0
    index = 1
    while start < len(tokens):
        end = min(len(tokens), start + CHILD_TARGET_TOKENS)
        piece = ENCODER.decode(tokens[start:end]).strip()
        if piece:
            children.append(
                {
                    "child_id": f"{parent['parent_id']}_c{index:02d}",
                    "parent_id": parent["parent_id"],
                    "chapter": parent["chapter"],
                    "chapter_title": parent["chapter_title"],
                    "section": parent["section"],
                    "page_start": parent["page_start"],
                    "page_end": parent["page_end"],
                    "chunk_type": parent["chunk_type"],
                    "work_title": parent["work_title"],
                    "text": piece,
                }
            )
            index += 1
        if end >= len(tokens):
            break
        start = max(end - CHILD_OVERLAP_TOKENS, start + 1)
    return children


def build_chunks(pages: list[dict[str, Any]] | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if pages is None:
        pages = json.loads(PAGES_PATH.read_text())
    parents = split_sections(pages)
    children: list[dict[str, Any]] = []
    for parent in parents:
        children.extend(split_children(parent))
    PARENTS_PATH.write_text(json.dumps(parents, indent=2))
    CHILDREN_PATH.write_text(json.dumps(children, indent=2))
    print(f"Built {len(parents)} parents and {len(children)} children")
    return parents, children


if __name__ == "__main__":
    build_chunks()
