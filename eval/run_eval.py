"""Run from the project folder: python -m eval.run_eval"""
import json
import re
import time

from rank_bm25 import BM25Okapi

from src.evaluation import reciprocal_rank
from src.fusion import reciprocal_rank_fusion
from src.retriever import Retriever, tokenize
from src.vector_store import VectorStore

K = 4


def clean(text: str) -> str:
    return re.sub(r"[\s\-]", "", text.lower())  # PDFs often break words


store = VectorStore()
retriever = Retriever(store)
chunks = {c["id"]: c for c in store.all_chunks()}
if not chunks:
    raise SystemExit("Add your document in the app first.")
ids = list(chunks)
sources = sorted({c["source"] for c in chunks.values()})
bm25 = BM25Okapi([tokenize(chunks[i]["text"]) for i in ids])


def vector(q):
    return store.search_ids(q, sources, min(20, len(ids)))


def hybrid(q):
    ranked = sorted(zip(bm25.get_scores(tokenize(q)), ids), reverse=True)[:20]
    return reciprocal_rank_fusion([vector(q), [i for s, i in ranked if s > 0]])


def reranked(q):
    return [c["id"] for c in retriever.retrieve(q, sources, K)]


with open("eval/questions.json", encoding="utf-8") as f:
    questions = json.load(f)
answerable = [x for x in questions if x["expected"]]
unanswerable = [x for x in questions if not x["expected"]]

for name, search in [("vector", vector), ("hybrid", hybrid), ("hybrid+rerank", reranked)]:
    hits, mrr, seconds = 0, 0.0, 0.0
    for item in answerable:
        start = time.perf_counter()
        found = search(item["question"])[:K]
        seconds += time.perf_counter() - start
        relevant = {i for i in ids if clean(item["expected"]) in clean(chunks[i]["text"])}
        if not relevant:
            print(f"Warning: '{item['expected']}' is not in any chunk")
        hits += bool(relevant & set(found))
        mrr += reciprocal_rank(found, relevant)
    n = len(answerable)
    print(f"{name:14} hit@{K}={hits / n:.2f}  MRR@{K}={mrr / n:.2f}  avg={seconds / n:.2f}s")

refused = sum(not reranked(x["question"]) for x in unanswerable)
print(f"Retrieval-stage refusals: {refused}/{len(unanswerable)}")
