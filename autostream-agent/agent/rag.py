"""
rag.py – Retrieval-Augmented Generation pipeline for AutoStream knowledge base.

Uses simple TF-IDF style keyword matching + structured JSON lookup so the
project works without an external vector DB.  For production you'd swap this
for ChromaDB / Pinecone + embeddings.
"""

import json
import re
from pathlib import Path
from typing import Optional

KB_PATH = Path(__file__).parent.parent / "knowledge_base" / "autostream_kb.json"


def _load_kb() -> dict:
    with open(KB_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def _flatten_kb(kb: dict) -> list[dict]:
    """
    Convert the structured KB into a flat list of searchable chunks,
    each with a 'text' field and an optional 'section' label.
    """
    chunks = []

    product = kb["product"]
    chunks.append({
        "section": "overview",
        "text": f"{product['name']}: {product['tagline']}. {product['description']}"
    })

    for plan_key, plan in kb["plans"].items():
        feature_str = "; ".join(plan["features"])
        limit_str   = "; ".join(plan["limitations"]) if plan["limitations"] else "none"
        chunks.append({
            "section": f"plan_{plan_key}",
            "text": (
                f"{plan['name']} costs ${plan['price_monthly']}/month "
                f"(or ${plan['price_annual']}/year). "
                f"Features: {feature_str}. "
                f"Limitations: {limit_str}."
            )
        })

    for policy_key, policy_text in kb["policies"].items():
        chunks.append({
            "section": f"policy_{policy_key}",
            "text": policy_text
        })

    for faq in kb["faqs"]:
        chunks.append({
            "section": "faq",
            "text": f"Q: {faq['question']} A: {faq['answer']}"
        })

    return chunks


def _score(chunk_text: str, query: str) -> int:
    """Simple keyword overlap score (case-insensitive)."""
    query_words = set(re.findall(r"\w+", query.lower()))
    chunk_words = set(re.findall(r"\w+", chunk_text.lower()))
    return len(query_words & chunk_words)


def retrieve(query: str, top_k: int = 3) -> str:
    """
    Retrieve the most relevant KB chunks for a given query.

    Returns a formatted string ready to be injected into the LLM prompt.
    """
    kb     = _load_kb()
    chunks = _flatten_kb(kb)

    scored = [(c, _score(c["text"], query)) for c in chunks]
    scored.sort(key=lambda x: x[1], reverse=True)

    top_chunks = [c for c, score in scored[:top_k] if score > 0]

    if not top_chunks:
        return "No specific information found in the knowledge base."

    context_parts = [f"[{c['section'].upper()}] {c['text']}" for c in top_chunks]
    return "\n\n".join(context_parts)


def get_full_pricing_summary() -> str:
    """Return a human-readable pricing summary (used for greeting/pricing intents)."""
    kb = _load_kb()
    plans = kb["plans"]
    lines = ["AutoStream offers two plans:\n"]
    for plan in plans.values():
        lines.append(f"**{plan['name']}** – ${plan['price_monthly']}/month")
        for feat in plan["features"]:
            lines.append(f"  • {feat}")
        lines.append("")
    return "\n".join(lines)
