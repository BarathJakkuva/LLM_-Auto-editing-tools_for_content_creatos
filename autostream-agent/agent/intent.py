"""
intent.py – Rule-augmented intent classifier for the AutoStream agent.

A lightweight regex/keyword layer runs first for speed.
If ambiguous, it falls back to the LLM for classification.
"""

import re
from enum import Enum


class Intent(str, Enum):
    GREETING        = "greeting"
    PRODUCT_INQUIRY = "product_inquiry"
    HIGH_INTENT     = "high_intent"
    LEAD_INFO       = "lead_info"        # user is supplying name/email/platform
    OFF_TOPIC       = "off_topic"
    UNKNOWN         = "unknown"


# ── Keyword sets ──────────────────────────────────────────────────────────────

_GREETING_PATTERNS = re.compile(
    r"\b(hi|hello|hey|howdy|good\s(morning|afternoon|evening)|sup|what'?s up)\b",
    re.IGNORECASE
)

_PRICING_PATTERNS = re.compile(
    r"\b(price|pricing|cost|plan|subscription|how much|tier|package|fee|rate|"
    r"basic|pro|free\s?trial|discount|annual|monthly)\b",
    re.IGNORECASE
)

_PRODUCT_PATTERNS = re.compile(
    r"\b(feature|support|resolution|4k|720p|caption|upload|export|edit|video|"
    r"refund|cancel|policy|trial|platform|work|does it|can i|autostream)\b",
    re.IGNORECASE
)

_HIGH_INTENT_PATTERNS = re.compile(
    r"\b(sign\s?up|sign\s?me\s?up|subscribe|get\s(started|access)|ready\sto|"
    r"want\sto\s(try|join|buy|start|use)|let'?s\s(do|go|start)|interested\sin"
    r"|i('?ll| will| want| would like)\s(take|go with|try|use|get|buy)|"
    r"sounds?\s(good|great|perfect|amazing)|purchase|checkout|upgrade|"
    r"register|create\s(an?\s)?account)\b",
    re.IGNORECASE
)

_EMAIL_PATTERN = re.compile(r"[\w\.\+\-]+@[\w\-]+\.[a-zA-Z]{2,}")
_NAME_COLLECTING = re.compile(
    r"\b(my name is|i('?m| am)|call me)\b", re.IGNORECASE
)


def classify_intent(text: str, collecting_lead: bool = False) -> Intent:
    """
    Classify the user's intent from raw message text.

    Args:
        text:            The latest user message.
        collecting_lead: True when the agent is mid-way through lead collection.

    Returns:
        An Intent enum value.
    """
    text = text.strip()

    # If we're collecting lead info, treat any substantive reply as LEAD_INFO
    if collecting_lead:
        return Intent.LEAD_INFO

    # Email present → probably supplying contact info
    if _EMAIL_PATTERN.search(text):
        return Intent.LEAD_INFO

    # High-intent check (before generic product, so "I want to try Pro" wins)
    if _HIGH_INTENT_PATTERNS.search(text):
        return Intent.HIGH_INTENT

    # Pricing / feature question
    if _PRICING_PATTERNS.search(text) or _PRODUCT_PATTERNS.search(text):
        return Intent.PRODUCT_INQUIRY

    # Pure greeting
    if _GREETING_PATTERNS.search(text) and len(text.split()) <= 10:
        return Intent.GREETING

    return Intent.UNKNOWN
