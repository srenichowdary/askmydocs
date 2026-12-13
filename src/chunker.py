def chunk_text(text: str, size: int = 150, overlap: int = 30) -> list[str]:
    """Split text into overlapping word windows (this also normalises whitespace)."""
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("Need size > 0 and 0 <= overlap < size")
    words = text.split()
    chunks = []
    for start in range(0, len(words), size - overlap):
        chunks.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
    return chunks
