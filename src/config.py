from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BOOK_PDF = ROOT / "book" / "The_Anatomy_of_Story_-_John_Truby.pdf"
DATA_DIR = ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
IMAGE_DIR = DATA_DIR / "page_images"
CHROMA_DIR = DATA_DIR / "chroma"
BM25_PATH = DATA_DIR / "bm25.pkl"
PARENTS_PATH = PROCESSED_DIR / "parents.json"
CHILDREN_PATH = PROCESSED_DIR / "children.json"
PAGES_PATH = PROCESSED_DIR / "pages.json"


def _dictionary_path() -> Path:
    candidates = [
        Path("/usr/share/dict/words"),
        Path("/usr/share/dict/web2"),
        Path("/usr/dict/words"),
    ]
    for path in candidates:
        if path.exists():
            return path
    return candidates[0]


WORDS_PATH = _dictionary_path()

CHAT_MODEL = "qwen3.5:4b"
EMBED_MODEL = "qwen3-embedding:0.6b"
RERANK_MODEL = "dengcao/Qwen3-Reranker-0.6B:Q8_0"

CHROMA_COLLECTION = "anatomy_of_story"
CONTEXT_TOKENS = 8192
PARENT_MIN_TOKENS = 800
PARENT_MAX_TOKENS = 1400
CHILD_TARGET_TOKENS = 400
CHILD_OVERLAP_TOKENS = 60

DENSE_K = 12
BM25_K = 12
FUSED_K = 20
FINAL_K = 6
RERANK_FLOOR = 0.25
CONTEXT_CHAR_BUDGET = 12000

ATTACHMENT_MAX_BYTES = 5 * 1024 * 1024
ATTACHMENT_DOCUMENT_TOKENS = 800
ATTACHMENT_IMAGE_TOKENS = 250
ATTACHMENT_IMAGE_MAX_SIDE = 1024
ATTACHMENT_PDF_MAX_PAGES = 3
ATTACHMENT_ANSWER_RESERVE = 1200

CHAPTERS = [
    {"number": 1, "title": "Story Space / Story Time", "start": 6, "end": 20},
    {"number": 2, "title": "Premise", "start": 21, "end": 46},
    {"number": 3, "title": "Seven Key Story Structure Steps", "start": 47, "end": 68},
    {"number": 4, "title": "Character", "start": 69, "end": 131},
    {"number": 5, "title": "Moral Argument", "start": 132, "end": 175},
    {"number": 6, "title": "Story World", "start": 176, "end": 263},
    {"number": 7, "title": "Symbol Web", "start": 264, "end": 307},
    {"number": 8, "title": "Plot", "start": 308, "end": 427},
    {"number": 9, "title": "Scene Weave", "start": 428, "end": 467},
    {"number": 10, "title": "Scene Construction and Symphonic Dialogue", "start": 468, "end": 518},
    {"number": 11, "title": "The Never-Ending Story", "start": 519, "end": 523},
]

WORK_TITLES = [
    "The Godfather",
    "Godfather",
    "Tootsie",
    "Casablanca",
    "Chinatown",
    "Star Wars",
    "The Empire Strikes Back",
    "Empire Strikes Back",
    "Ulysses",
    "Harry Potter",
    "The Lord of the Rings",
    "Lord of the Rings",
    "Sunset Boulevard",
    "Citizen Kane",
    "Vertigo",
    "The Silence of the Lambs",
    "Silence of the Lambs",
    "Four Weddings and a Funeral",
    "Moonstruck",
    "Witness",
    "American Beauty",
    "A Streetcar Named Desire",
    "Long Day's Journey Into Night",
    "Hamlet",
    "The Iliad",
]
