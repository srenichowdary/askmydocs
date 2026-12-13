import hashlib

import chromadb
from sentence_transformers import SentenceTransformer

from . import config
from .chunker import chunk_text
from .document_loader import load_pages


class VectorStore:
    def __init__(self) -> None:
        self.model = SentenceTransformer(config.EMBED_MODEL)
        self.client = chromadb.PersistentClient(path=config.DB_PATH)
        self.collection = self._open()

    def _open(self):
        return self.client.get_or_create_collection("docs", metadata={"hnsw:space": "cosine"})

    def add(self, name: str, data: bytes, size: int, overlap: int) -> int:
        """Index one file. Returns chunks added, or 0 if it was already indexed."""
        doc_id = hashlib.sha256(data).hexdigest()
        if self.collection.get(where={"doc_id": doc_id}, limit=1)["ids"]:
            return 0
        texts, metas = [], []
        for page, text in load_pages(name, data):
            for part in chunk_text(text, size, overlap):
                texts.append(part)
                metas.append({"doc_id": doc_id, "source": name, "page": page})
        if not texts:
            raise ValueError("No extractable text (a scanned PDF needs OCR)")
        self.collection.add(
            ids=[f"{doc_id}-{i}" for i in range(len(texts))],
            documents=texts,
            metadatas=metas,
            embeddings=self.model.encode(texts).tolist(),
        )
        return len(texts)

    def all_chunks(self) -> list[dict]:
        result = self.collection.get()
        return [{"id": i, "text": t, **m} for i, t, m in
                zip(result["ids"], result["documents"], result["metadatas"])]

    def search_ids(self, query: str, sources: list[str], k: int) -> list[str]:
        return self.collection.query(
            query_embeddings=self.model.encode([query]).tolist(),
            n_results=k,
            where={"source": {"$in": sources}},
        )["ids"][0]

    def clear(self) -> None:
        self.client.delete_collection("docs")
        self.collection = self._open()
