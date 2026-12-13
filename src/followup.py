import os

import requests
from dotenv import load_dotenv

load_dotenv()


def rewrite(question: str, history: list[dict]) -> str:
    """Turn a follow-up into a standalone search query. Falls back to the original."""
    past = [m["text"] for m in history if m["role"] == "user"][-3:]
    if not past:
        return question
    prompt = ("Rewrite the last question so it makes sense on its own, using the earlier "
              "questions only if needed. Reply with the question only.\n"
              f"Earlier: {past}\nLast: {question}")
    try:
        response = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {os.environ['GROQ_API_KEY']}"},
            timeout=30,
            json={"model": os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"), "temperature": 0,
                  "messages": [{"role": "user", "content": prompt}]},
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"].strip() or question
    except (requests.RequestException, KeyError):
        return question
