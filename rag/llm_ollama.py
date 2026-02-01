from __future__ import annotations

from typing import Dict, List

import requests


def ollama_is_running() -> bool:
    try:
        requests.get("http://localhost:11434", timeout=2)
        return True
    except Exception:
        return False


def ask_ollama_with_context(
    question: str,
    contexts: List[Dict[str, str]],
    model: str = "mistral",
    temperature: float = 0.2,
    timeout_s: int = 300,
) -> str:
    """
    Calls Ollama local server (http://localhost:11434) using /api/generate.
    Enforces a "document-grounded with citations" answer style.
    """
    context_block = ""
    for c in contexts:
        context_block += f"\n\n[EVIDENCE: {c['source']}]\n{c['text']}"

    prompt = f"""
You are a careful engineering assistant.

Use ONLY the information in the evidence blocks below.

IMPORTANT RULES:
- Every factual statement MUST be followed by a citation.
- Citations must use the exact EVIDENCE label.
- Citations must be written exactly as: [EVIDENCE: <label>]
- If multiple facts come from different evidence blocks, cite each one separately.
- Do NOT combine multiple facts under a single citation.
- If a fact is not supported by the evidence, do NOT include it.

If the answer is not fully supported by the evidence, say:
"Insufficient information in the provided documents."

Evidence:
{context_block}

Question:
{question}

Answer (use bullet points, each bullet with its own citation):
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

    if resp.status_code != 200:
        raise RuntimeError(f"Ollama error {resp.status_code}: {resp.text}")

    data = resp.json()
    answer = (data.get("response") or "").strip()
    if not answer:
        raise RuntimeError(f"Ollama returned empty response. Payload: {data}")

    return answer
