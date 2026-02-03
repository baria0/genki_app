from __future__ import annotations

from typing import Dict, List

from rag.llm_ollama import validate_citations


def ask_with_langchain(
    question: str,
    contexts: List[Dict[str, str]],
    model: str,
    temperature: float,
    mode: str = "answer",
    extra_rules: str | None = None,
) -> str:
    try:
        from langchain_ollama import Ollama
    except Exception as exc:  # pragma: no cover - optional dependency
        raise RuntimeError("Missing dependency: langchain-ollama") from exc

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

    llm = Ollama(model=model, temperature=temperature)
    answer = (llm.invoke(prompt) or "").strip()
    if not validate_citations(answer, allow_questions=(mode == "facilitate")):
        return "Insufficient information in the provided documents."
    return answer
