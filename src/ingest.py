from __future__ import annotations

import json
from typing import Any

import pymupdf

from src.clean import clean_page_text
from src.config import BOOK_PDF, CHAPTERS, IMAGE_DIR, PAGES_PATH, PROCESSED_DIR
from src.ollama_client import transcribe_page


def chapter_for_page(page_number: int) -> dict[str, Any]:
    for chapter in CHAPTERS:
        if chapter["start"] <= page_number <= chapter["end"]:
            return chapter
    if page_number < 6:
        return {"number": 0, "title": "Front Matter", "start": 1, "end": 5}
    return CHAPTERS[-1]


def extract_layout_text(page: pymupdf.Page) -> str:
    blocks = page.get_text("blocks") or []
    text_blocks = [block for block in blocks if len(block) >= 7 and block[6] == 0 and str(block[4]).strip()]
    text_blocks.sort(key=lambda block: (round(block[1], 1), round(block[0], 1)))
    if text_blocks:
        return "\n".join(str(block[4]).strip() for block in text_blocks)
    return page.get_text("text") or ""


def page_needs_vision(text: str, image_count: int) -> bool:
    words = len(text.split())
    if words == 0:
        return True
    return image_count > 0 and words < 20


def render_page_image(doc: pymupdf.Document, page_index: int) -> str:
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    path = IMAGE_DIR / f"page_{page_index + 1:03d}.png"
    if not path.exists():
        page = doc[page_index]
        pix = page.get_pixmap(matrix=pymupdf.Matrix(1.7, 1.7), alpha=False)
        pix.save(path.as_posix())
    return path.as_posix()


def ingest(transcribe_images: bool = True) -> list[dict[str, Any]]:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(BOOK_PDF)
    pages: list[dict[str, Any]] = []
    vision_pages = 0
    prior: dict[int, dict[str, Any]] = {}
    if PAGES_PATH.exists():
        try:
            prior = {item["page"]: item for item in json.loads(PAGES_PATH.read_text())}
        except Exception:
            prior = {}

    for index, page in enumerate(doc):
        page_number = index + 1
        raw = extract_layout_text(page)
        cleaned = clean_page_text(raw)
        images = page.get_images(full=True)
        chapter = chapter_for_page(page_number)
        source = "text"
        text = cleaned
        cached = prior.get(page_number)
        if (
            transcribe_images
            and cached
            and cached.get("source") == "vision"
            and cached.get("word_count", 0) > len(cleaned.split())
        ):
            text = cached["text"]
            source = "vision"
            vision_pages += 1
        elif transcribe_images and page_needs_vision(cleaned, len(images)):
            image_path = render_page_image(doc, index)
            try:
                vision_text = clean_page_text(transcribe_page(image_path))
            except Exception as exc:
                vision_text = ""
                print(f"Vision transcription failed on page {page_number}: {exc}")
            if len(vision_text.split()) > len(cleaned.split()):
                text = vision_text
                source = "vision"
                vision_pages += 1

        pages.append(
            {
                "page": page_number,
                "chapter": chapter["number"],
                "chapter_title": chapter["title"],
                "section_hint": next((line for line in text.splitlines() if line.isupper() and len(line) > 6), ""),
                "text": text,
                "source": source,
                "word_count": len(text.split()),
            }
        )
        print(f"Ingested page {page_number}/{len(doc)} ({source}, {len(text.split())} words)")
        if page_number % 10 == 0 or source == "vision":
            PAGES_PATH.write_text(json.dumps(pages, indent=2))

    PAGES_PATH.write_text(json.dumps(pages, indent=2))
    print(f"Wrote {len(pages)} pages, {vision_pages} from vision")
    return pages


if __name__ == "__main__":
    ingest()
