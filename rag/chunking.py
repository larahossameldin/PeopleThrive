"""Split cleaned pages into overlapping chunks that carry source metadata."""
from __future__ import annotations

from langchain_text_splitters import RecursiveCharacterTextSplitter

MIN_CHUNK_CHARS = 60  # ignore tiny leftovers (page fragments, lone headings)


def chunk_document(doc: dict, pages: list[tuple[int | None, str]],
                   chunk_size: int = 900, chunk_overlap: int = 150) -> list[dict]:
    """Return [{"id", "text", "embed_text", "metadata"}].

    * text       - the passage shown to the agent / user
    * embed_text - "<title>\\n<text>" so the title also helps the search
    * metadata   - everything needed later for citations (title, URL, page, type, origin)
    """
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n## ", "\n# ", "\n\n", "\n", ". ", "; ", ", ", " ", ""],
    )
    chunks: list[dict] = []
    for page_number, text in pages:
        for i, piece in enumerate(splitter.split_text(text)):
            piece = piece.strip()
            if len(piece) < MIN_CHUNK_CHARS:
                continue
            chunks.append({
                "id": f"{doc['doc_id']}-p{page_number or 0}-c{i}",
                "text": piece,
                "embed_text": f"{doc['title']}\n{piece}",
                "metadata": {
                    "doc_id": doc["doc_id"],
                    "source_title": doc["title"],
                    "publisher": doc["publisher"],
                    "url": doc["url"],
                    "doc_type": doc["doc_type"],
                    "origin": doc["origin"],
                    "page": page_number or 0,        # 0 = not a paged document
                    "chunk_index": i,
                },
            })
    return chunks
