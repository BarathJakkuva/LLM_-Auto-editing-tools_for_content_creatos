"""
tests/test_agent.py – Automated tests for core agent components.

Run with:  pytest tests/ -v
"""

import pytest
from agent.intent import classify_intent, Intent
from agent.rag import retrieve, get_full_pricing_summary
from tools.tools import mock_lead_capture, is_valid_email, normalise_platform


# ── Intent Detection Tests ────────────────────────────────────────────────────

class TestIntentClassification:

    def test_greeting_hi(self):
        assert classify_intent("Hi there!") == Intent.GREETING

    def test_greeting_hello(self):
        assert classify_intent("Hello, how are you?") == Intent.GREETING

    def test_pricing_inquiry(self):
        assert classify_intent("What are your pricing plans?") == Intent.PRODUCT_INQUIRY

    def test_feature_inquiry(self):
        assert classify_intent("Does it support 4K resolution?") == Intent.PRODUCT_INQUIRY

    def test_refund_policy(self):
        assert classify_intent("What's your refund policy?") == Intent.PRODUCT_INQUIRY

    def test_high_intent_signup(self):
        assert classify_intent("I want to sign up for the Pro plan") == Intent.HIGH_INTENT

    def test_high_intent_try(self):
        assert classify_intent("That sounds great, I'd like to try it") == Intent.HIGH_INTENT

    def test_high_intent_ready(self):
        assert classify_intent("I'm ready to get started with AutoStream") == Intent.HIGH_INTENT

    def test_lead_info_email(self):
        assert classify_intent("My email is jane@example.com") == Intent.LEAD_INFO

    def test_collecting_lead_mode(self):
        # When collecting, any message should be LEAD_INFO
        assert classify_intent("John Smith", collecting_lead=True) == Intent.LEAD_INFO


# ── RAG Retrieval Tests ───────────────────────────────────────────────────────

class TestRAG:

    def test_pricing_retrieval(self):
        result = retrieve("What is the price of the Pro plan?")
        assert "79" in result or "Pro" in result

    def test_basic_plan_retrieval(self):
        result = retrieve("Tell me about the Basic plan features")
        assert "Basic" in result or "29" in result

    def test_refund_policy_retrieval(self):
        result = retrieve("What is the refund policy?")
        assert "refund" in result.lower() or "7 days" in result

    def test_support_retrieval(self):
        result = retrieve("Is 24/7 support available?")
        assert "support" in result.lower()

    def test_full_pricing_summary(self):
        summary = get_full_pricing_summary()
        assert "Basic" in summary
        assert "Pro" in summary
        assert "$29" in summary
        assert "$79" in summary


# ── Tool Tests ────────────────────────────────────────────────────────────────

class TestLeadCapture:

    def test_mock_lead_capture_returns_success(self):
        result = mock_lead_capture("Jane Doe", "jane@example.com", "YouTube")
        assert result["status"] == "success"
        assert "LEAD-" in result["lead_id"]
        assert "jane@example.com" in result["message"]

    def test_valid_email(self):
        assert is_valid_email("user@example.com") is True
        assert is_valid_email("user+tag@sub.domain.co") is True

    def test_invalid_email(self):
        assert is_valid_email("notanemail") is False
        assert is_valid_email("missing@") is False
        assert is_valid_email("@nodomain.com") is False

    def test_normalise_platform_known(self):
        assert normalise_platform("YouTube") == "Youtube"
        assert normalise_platform("instagram") == "Instagram"
        assert normalise_platform("I use TikTok mainly") == "Tiktok"

    def test_normalise_platform_custom(self):
        # Should accept reasonable custom strings
        result = normalise_platform("Rumble")
        assert result is not None

    def test_normalise_platform_garbage(self):
        result = normalise_platform("!!@@##")
        assert result is None


# ── Integration-style flow test (no LLM) ─────────────────────────────────────

class TestLeadFlow:
    """Test that the lead state machine collects fields correctly."""

    def test_full_lead_fields_valid(self):
        name     = "Alice Chen"
        email    = "alice@youtube.com"
        platform = "YouTube"

        assert name
        assert is_valid_email(email)
        assert normalise_platform(platform) is not None

        result = mock_lead_capture(name, email, platform)
        assert result["status"] == "success"
