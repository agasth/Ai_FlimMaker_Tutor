from src.chunk import build_chunks
from src.index import build_index
from src.ingest import ingest


def build_all(transcribe_images: bool = True) -> None:
    pages = ingest(transcribe_images=transcribe_images)
    build_chunks(pages)
    build_index()


if __name__ == "__main__":
    build_all()
