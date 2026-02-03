from __future__ import annotations

import json
from typing import Dict, Iterable, List, Tuple

import requests


def ollama_is_running() -> bool:
    try:
        requests.get("http://localhost:11434", timeout=2)
        return True
    except Exception:
        return False


def _build_prompt(
    question: str,
    contexts: List[Dict[str, str]],
    mode: str = "answer",
    extra_rules: str | None = None,
) -> str:
    context_block = ""
    for c in contexts:
        context_block += f"\n\n[EVIDENCE: {c['source']}]\n{c['text']}"

    facilitation_rules = ""
    if mode == "facilitate":
        facilitation_rules = (
            "\n- If the evidence is insufficient, ask up to 2 clarifying questions instead of answering.\n"
            "- Clarifying questions do not need citations.\n"
        )

    extra_rules = (extra_rules or "").strip()
    if extra_rules:
        extra_rules = f"\n{extra_rules}\n"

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
{facilitation_rules}{extra_rules}

If the answer is not fully supported by the evidence, say:
"Insufficient information in the provided documents."

Evidence:
{context_block}

Question:
{question}

Answer (use bullet points, each bullet with its own citation):
""".strip()

    return prompt


def validate_citations(answer: str, allow_questions: bool = False) -> bool:
    if not answer:
        return False
    if "Insufficient information in the provided documents." in answer:
        return True
    if allow_questions and "?" in answer:
        return True
    lines = [l.strip() for l in answer.splitlines() if l.strip()]
    bullets = [l for l in lines if l.startswith(("-", "*"))]
    if bullets:
        return all("[EVIDENCE:" in b for b in bullets)
    return "[EVIDENCE:" in answer


def ask_ollama_with_context(
    question: str,
    contexts: List[Dict[str, str]],
    model: str = "mistral",
    temperature: float = 0.2,
    mode: str = "answer",
    extra_rules: str | None = None,
    timeout_s: int = 300,
) -> str:
    """
    Calls Ollama local server (http://localhost:11434) using /api/generate.
    Enforces a "document-grounded with citations" answer style.
    """
    prompt = _build_prompt(question, contexts, mode=mode, extra_rules=extra_rules)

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

    if not validate_citations(answer, allow_questions=(mode == "facilitate")):
        return "Insufficient information in the provided documents."

    return answer


def stream_ollama_with_context(
    question: str,
    contexts: List[Dict[str, str]],
    model: str = "mistral",
    temperature: float = 0.2,
    mode: str = "answer",
    extra_rules: str | None = None,
    timeout_s: int = 300,
) -> Tuple[Iterable[str], callable]:
    prompt = _build_prompt(question, contexts, mode=mode, extra_rules=extra_rules)

    resp = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": model,
            "prompt": prompt,
            "temperature": temperature,
            "stream": True,
        },
        stream=True,
        timeout=timeout_s,
    )

    if resp.status_code != 200:
        raise RuntimeError(f"Ollama error {resp.status_code}: {resp.text}")

    def iter_chunks() -> Iterable[str]:
        for line in resp.iter_lines():
            if not line:
                continue
            try:
                payload = json.loads(line.decode("utf-8"))
            except Exception:
                continue
            if payload.get("done"):
                break
            yield payload.get("response") or ""

    def cleanup() -> None:
        try:
            resp.close()
        except Exception:
            pass

    return iter_chunks(), cleanup
