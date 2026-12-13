import re

from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from . import config
from .fusion import reciprocal_rank_fusion
from .vector_store import VectorStore


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class Retriever:
    def __init__(self, store: VectorStore) -> None:
        self.store = store
        self.reranker = CrossEncoder(config.RERANK_MODEL)

    def retrieve(self, query: str, sources: list[str], top_k: int = 4) -> list[dict]:
        chunks = {c["id"]: c for c in self.store.all_chunks() if c["source"] in sources}
        if not chunks:
            return []
        ids = list(chunks)
        scores = BM25Okapi([tokenize(chunks[i]["text"]) for i in ids]).get_scores(tokenize(query))
        words = set(tokenize(query))
        keyword = [i for _, i in sorted(zip(scores, ids), reverse=True)
                   if words & set(tokenize(chunks[i]["text"]))][:20]
        semantic = self.store.search_ids(query, sources, min(20, len(ids)))
        candidates = reciprocal_rank_fusion([semantic, keyword])[:20]
        ranked = self.reranker.predict([(query, chunks[i]["text"]) for i in candidates])
        best = sorted(zip(ranked, candidates), reverse=True)[:top_k]
        return [chunks[i] for score, i in best if score >= config.MIN_RERANK_SCORE]
