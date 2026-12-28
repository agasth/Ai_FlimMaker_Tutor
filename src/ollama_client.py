from __future__ import annotations

import math
import re
from typing import Any

import ollama

from src.config import CHAT_MODEL, CONTEXT_TOKENS, EMBED_MODEL, RERANK_MODEL


def embed_texts(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    response = ollama.embed(model=EMBED_MODEL, input=texts)
    embeddings = response.get("embeddings") or []
    if len(embeddings) != len(texts):
        raise RuntimeError("Embedding model returned an unexpected number of vectors.")
    return embeddings


def chat(
    messages: list[dict[str, Any]],
    *,
    temperature: float = 0.3,
    images: list[str] | list[bytes] | None = None,
    schema: dict[str, Any] | None = None,
    max_tokens: int | None = None,
) -> str:
    payload_messages = [dict(message) for message in messages]
    if images:
        payload_messages[-1]["images"] = images
    request: dict[str, Any] = {
        "model": CHAT_MODEL,
        "messages": payload_messages,
        "options": {
            "temperature": temperature,
            "num_ctx": CONTEXT_TOKENS,
        },
        "think": False,
    }
    if max_tokens is not None:
        request["options"]["num_predict"] = max_tokens
    if schema is not None:
        request["format"] = schema
    response = ollama.chat(**request)
    message = response.get("message") or {}
    return (message.get("content") or "").strip()


def transcribe_page(image_path: str) -> str:
    prompt = (
        "Transcribe every readable word on this book page. "
        "Keep headings, numbered lists, bullets, scene numbers, and character names. "
        "If the page is a diagram or table, convert it into clear structured text. "
        "Do not summarize. Do not add commentary."
    )
    return chat(
        [{"role": "user", "content": prompt}],
        temperature=0.0,
        images=[image_path],
    )


def _score_from_text(text: str) -> float | None:
    lowered = text.strip().lower()
    if lowered.startswith("yes"):
        return 0.92
    if lowered.startswith("no"):
        return 0.08
    match = re.search(r"0?\.\d+|1(?:\.0+)?|0", text)
    if match:
        value = float(match.group(0))
        if math.isfinite(value):
            return max(0.0, min(1.0, value))
    return None


def cosine_from_vectors(left: list[float], right: list[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = sum(a * a for a in left) ** 0.5
    right_norm = sum(b * b for b in right) ** 0.5
    if not left_norm or not right_norm:
        return 0.0
    return dot / (left_norm * right_norm)


def cosine_score(query: str, document: str) -> float:
    vectors = embed_texts([query, document[:4000]])
    return cosine_from_vectors(vectors[0], vectors[1])


def rerank_score(query: str, document: str) -> float:
    instruction = "Given a question about a storytelling textbook, retrieve passages that answer the question"
    user_prompt = (
        f"<Instruct>: {instruction}\n"
        f"<Query>: {query}\n"
        f"<Document>: {document[:3500]}"
    )
    messages = [
        {
            "role": "system",
            "content": (
                "Judge whether the Document meets the requirements based on the Query and the Instruct provided. "
                'Note that the answer can only be "yes" or "no".'
            ),
        },
        {"role": "user", "content": user_prompt},
    ]
    try:
        response = ollama.chat(
            model=RERANK_MODEL,
            messages=messages,
            options={"temperature": 0.0, "num_ctx": 4096, "num_predict": 8},
        )
        text = ((response.get("message") or {}).get("content") or "").strip()
        score = _score_from_text(text)
        if score is not None:
            return score
    except Exception:
        pass

    try:
        response = ollama.generate(
            model=RERANK_MODEL,
            prompt=user_prompt,
            options={"temperature": 0.0, "num_ctx": 4096, "num_predict": 8},
        )
        text = (response.get("response") or "").strip()
        score = _score_from_text(text)
        if score is not None:
            return score
    except Exception:
        pass
    return cosine_score(query, document)
