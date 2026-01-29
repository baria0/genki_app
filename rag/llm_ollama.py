from __future__ import annotations
from typing import List, Dict
import requests


def ask_ollama_with_context(
    question: str,
    contexts: List[Dict[str, str]],
    model: str = "mistral",
    temperature: float = 0.2,
    timeout_s: int = 120,
) -> str:
    """
    Calls Ollama local server (http://localhost:11434) using /api/generate.
    contexts: [{"source": "...", "text": "..."}]
    """

    # Build context block
    context_block = ""
    for i, c in enumerate(contexts, start=1):
        context_block += f"\n\n[Source {i}: {c['source']}]\n{c['text']}"

    prompt = f"""
You are a careful engineering assistant.

Use ONLY the information in the context below.
If the answer is not contained in the context, say:
"Insufficient information in the provided documents."
Do NOT guess.

Context:
{context_block}

Question:
{question}

Answer:
""".strip()

    resp = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": model,
            "prompt": prompt,
            "temperature": temperature,
            "stream": False,
        },
        timeout=timeout_s,
    )
    resp.raise_for_status()
    return resp.json()["response"].strip()
