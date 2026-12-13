# AskMyDocs

Ask questions about your documents and get cited answers (RAG, version 1).

**Flow:** upload → chunk → embed → ChromaDB.
Question → vector + BM25 → rank fusion → reranking → Groq LLM → answer with sources.

## Run
Needs Python 3.10+ and a [Groq API key](https://console.groq.com/keys).

    python -m venv venv
    venv\Scripts\activate        # Mac/Linux: source venv/bin/activate
    pip install -r requirements.txt
    streamlit run app.py

Create a `.env` file containing `GROQ_API_KEY=your_key_here`.

API: `uvicorn api.main:app --reload`, then open http://127.0.0.1:8000/docs

## Early results
8 answerable questions on one research paper, "Sankalp: AI-Powered Career Guidance System".

| Method | Hit@4 | MRR@4 | Avg search time |
|---|---|---|---|
| Vector | 0.62 | 0.42 | 0.02 s |
| Hybrid | 1.00 | 0.52 | 0.02 s |
| Hybrid + rerank | 1.00 | 0.84 | 1.40 s |

To reproduce, add that PDF in the app, stop it, then run `python -m eval.run_eval`.

## Limits
No OCR or table handling, no separate data per user. Small test set.