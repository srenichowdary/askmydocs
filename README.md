# AskMyDocs

Ask questions about your documents and get cited answers using Retrieval-Augmented Generation (RAG).

**AskMyDocs** is a document-based question-answering application that retrieves relevant information from uploaded documents and generates answers with supporting sources.

## Architecture

Document processing: Upload → Chunking → Embeddings → ChromaDB

Retrieval pipeline: Question → Vector Search + BM25 → Rank Fusion → Cross-Encoder Reranking → Groq LLM → Answer with Sources

## Tech Stack

- Python
- Streamlit
- FastAPI
- ChromaDB
- BM25
- Sentence Transformers
- Cross-Encoder Reranking
- Groq LLM

## Getting Started

**Requirements:** Python 3.10+ and a [Groq API key](https://console.groq.com/keys).

```bash
python -m venv venv
```

Activate the environment:

```bash
# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_key_here
```

Run the Streamlit application:

```bash
streamlit run app.py
```

### API

Start the FastAPI server:

```bash
uvicorn api.main:app --reload
```

API documentation: http://127.0.0.1:8000/docs

## Evaluation

The project includes an evaluation pipeline to assess retrieval quality using metrics such as Hit@K and Mean Reciprocal Rank (MRR).

Run the evaluation:

```bash
python -m eval.run_eval
```

## Current Limitations

- No OCR support.
- Limited handling of tables and structured content.
- No separate user-level document isolation.
- Retrieval evaluation requires broader testing across diverse documents and queries.

## Future Improvements

- OCR and improved table extraction.
- User-level data isolation.
- Expanded evaluation across diverse document collections.
- Improved retrieval and response quality.
