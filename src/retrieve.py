from __future__ import annotations

import pickle
from collections.abc import Callable
from typing import Any

import chromadb

from src.config import (
    BM25_K,
    BM25_PATH,
    CHROMA_COLLECTION,
    CHROMA_DIR,
    CONTEXT_CHAR_BUDGET,
    DENSE_K,
    FINAL_K,
    FUSED_K,
    RERANK_FLOOR,
)
from src.index import tokenize
from src.ollama_client import cosine_from_vectors, embed_texts
from src.rewrite import hinted_chapters, rewrite_query

_CACHE: dict[str, Any] = {}


def load_store() -> tuple[Any, dict[str, Any]]:
    stamp = BM25_PATH.stat().st_mtime
    if _CACHE.get("stamp") != stamp:
        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        _CACHE["collection"] = client.get_collection(CHROMA_COLLECTION)
        _CACHE["bm25"] = pickle.loads(BM25_PATH.read_bytes())
        _CACHE["stamp"] = stamp
    return _CACHE["collection"], _CACHE["bm25"]


def rrf_merge(rank_lists: list[list[str]], k: int = 60) -> list[str]:
    scores: dict[str, float] = {}
    for ranking in rank_lists:
        for rank, item_id in enumerate(ranking, start=1):
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (k + rank)
    return [item_id for item_id, _ in sorted(scores.items(), key=lambda pair: pair[1], reverse=True)]


def retrieve(
    query: str,
    *,
    use_rerank: bool = True,
    on_progress: Callable[[str, float], None] | None = None,
) -> list[dict[str, Any]]:
    def report(message: str, value: float) -> None:
        if on_progress:
            on_progress(message, value)

    report("Opening the book index", 0.18)
    collection, store = load_store()
    children = {item["child_id"]: item for item in store["children"]}
    parents = store["parents"]
    hints = hinted_chapters(query)
    report("Rewriting the search query", 0.26)
    query = rewrite_query(query)

    report("Embedding the question", 0.36)
    query_vec = embed_texts([query])[0]
    report("Retrieving passages from the book", 0.48)
    dense = collection.query(query_embeddings=[query_vec], n_results=DENSE_K)
    dense_ids = dense.get("ids", [[]])[0]

    bm25_scores = store["bm25"].get_scores(tokenize(query))
    ranked = sorted(range(len(bm25_scores)), key=lambda idx: bm25_scores[idx], reverse=True)[:BM25_K]
    bm25_ids = [store["children"][idx]["child_id"] for idx in ranked]

    report("Combining dense and keyword results", 0.58)
    fused_ids = rrf_merge([dense_ids, bm25_ids])[:FUSED_K]
    candidates = []
    seen_parents: set[str] = set()
    for child_id in fused_ids:
        child = children.get(child_id)
        if not child:
            continue
        parent = parents.get(child["parent_id"])
        if not parent or parent["chapter"] == 0 or parent["parent_id"] in seen_parents:
            continue
        seen_parents.add(parent["parent_id"])
        candidates.append({"child": child, "parent": parent, "score": 0.0})

    query_tokens = set(tokenize(query))
    if use_rerank and candidates:
        report("Reranking the best passages", 0.70)
        parent_embeddings = store.get("parent_embeddings") or {}
        missing = [item["parent"] for item in candidates if item["parent"]["parent_id"] not in parent_embeddings]
        if missing:
            vectors = embed_texts([parent["text"][:4000] for parent in missing])
            for parent, vector in zip(missing, vectors):
                parent_embeddings[parent["parent_id"]] = vector
        for item in candidates:
            parent = item["parent"]
            semantic = cosine_from_vectors(query_vec, parent_embeddings[parent["parent_id"]])
            parent_tokens = set(tokenize(f"{parent['chapter_title']} {parent['section']} {parent['text']}"))
            overlap = len(query_tokens & parent_tokens) / max(len(query_tokens), 1)
            chapter_boost = 0.12 if parent["chapter"] in hints else 0.0
            if hints and parent["chapter"] == hints[-1]:
                chapter_boost = 0.18
            item["score"] = semantic + (0.08 * overlap) + chapter_boost
        candidates.sort(key=lambda item: item["score"], reverse=True)
        filtered = [item for item in candidates if item["score"] >= RERANK_FLOOR]
        if filtered:
            candidates = filtered
    else:
        for rank, item in enumerate(candidates):
            item["score"] = 1.0 / (rank + 1)

    report("Selecting the passages for the answer", 0.82)
    selected: list[dict[str, Any]] = []
    seen: set[str] = set()
    budget = 0
    for item in candidates:
        parent_id = item["parent"]["parent_id"]
        if parent_id in seen:
            continue
        if item["parent"]["chapter"] == 0:
            continue
        text = item["parent"]["text"]
        if selected and budget + len(text) > CONTEXT_CHAR_BUDGET:
            continue
        selected.append(
            {
                "parent_id": parent_id,
                "chapter": item["parent"]["chapter"],
                "chapter_title": item["parent"]["chapter_title"],
                "section": item["parent"]["section"],
                "page_start": item["parent"]["page_start"],
                "page_end": item["parent"]["page_end"],
                "chunk_type": item["parent"]["chunk_type"],
                "work_title": item["parent"]["work_title"],
                "score": item["score"],
                "text": text,
            }
        )
        seen.add(parent_id)
        budget += len(text)
        if len(selected) >= FINAL_K:
            break
    return selected
