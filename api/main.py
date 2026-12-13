"""Run: uvicorn api.main:app --reload"""
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, UploadFile
from pydantic import BaseModel

from src.generator import generate
from src.retriever import Retriever
from src.vector_store import VectorStore

load_dotenv()
app = FastAPI(title="AskMyDocs")
store = VectorStore()
retriever = Retriever(store)


class Question(BaseModel):
    question: str
    top_k: int = 4


@app.post("/documents")
def add_document(file: UploadFile):
    try:
        return {"chunks_added": store.add(file.filename, file.file.read(), 150, 30)}
    except ValueError as error:
        raise HTTPException(400, str(error))


@app.post("/ask")
def ask(body: Question):
    sources = sorted({c["source"] for c in store.all_chunks()})
    chunks = retriever.retrieve(body.question, sources, body.top_k)
    return {"answer": generate(body.question, chunks),
            "sources": [{"source": c["source"], "page": c["page"]} for c in chunks]}
