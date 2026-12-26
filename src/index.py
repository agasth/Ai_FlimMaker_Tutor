from __future__ import annotations

import json
import pickle
from typing import Any

import chromadb
from rank_bm25 import BM25Okapi

from src.config import (
    BM25_PATH,
    CHILDREN_PATH,
    CHROMA_COLLECTION,
    CHROMA_DIR,
    PARENTS_PATH,
)
from src.ollama_client import embed_texts


def tokenize(text: str) -> list[str]:
    return [token.lower() for token in text.replace("/", " ").split() if token.strip()]


def build_index() -> None:
    children = json.loads(CHILDREN_PATH.read_text())
    parents = json.loads(PARENTS_PATH.read_text())
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    try:
        client.delete_collection(CHROMA_COLLECTION)
    except Exception:
        pass
    collection = client.create_collection(name=CHROMA_COLLECTION, metadata={"hnsw:space": "cosine"})

    batch_size = 16
    for start in range(0, len(children), batch_size):
        batch = children[start : start + batch_size]
        embeddings = embed_texts([item["text"] for item in batch])
        collection.add(
            ids=[item["child_id"] for item in batch],
            embeddings=embeddings,
            documents=[item["text"] for item in batch],
            metadatas=[
                {
                    "parent_id": item["parent_id"],
                    "chapter": int(item["chapter"]),
                    "chapter_title": item["chapter_title"],
                    "section": item["section"][:200],
                    "page_start": int(item["page_start"]),
                    "page_end": int(item["page_end"]),
                    "chunk_type": item["chunk_type"],
                    "work_title": item["work_title"],
                }
                for item in batch
            ],
        )
        print(f"Embedded children {start + 1}-{start + len(batch)} / {len(children)}")

    parent_embeddings: dict[str, list[float]] = {}
    parent_ids = [parent["parent_id"] for parent in parents]
    for start in range(0, len(parents), batch_size):
        batch = parents[start : start + batch_size]
        vectors = embed_texts([item["text"][:4000] for item in batch])
        for parent, vector in zip(batch, vectors):
            parent_embeddings[parent["parent_id"]] = vector
        print(f"Embedded parents {start + 1}-{start + len(batch)} / {len(parents)}")

    corpus = [tokenize(item["text"]) for item in children]
    payload: dict[str, Any] = {
        "bm25": BM25Okapi(corpus),
        "children": children,
        "parents": {parent["parent_id"]: parent for parent in parents},
        "parent_embeddings": parent_embeddings,
        "parent_ids": parent_ids,
    }
    BM25_PATH.write_bytes(pickle.dumps(payload))
    print(f"Indexed {len(children)} children and {len(parents)} parents")


if __name__ == "__main__":
    build_index()
