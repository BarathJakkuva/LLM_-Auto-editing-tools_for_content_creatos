"""
tools.py – Tool definitions for the AutoStream agent.

The lead capture tool is intentionally kept as a plain function (mock).
In production this would POST to a CRM like HubSpot / Salesforce.
"""

import re
from datetime import datetime, timezone


# ──────────────────────────────────────────────
# Mock Lead Capture (as specified in assignment)
# ──────────────────────────────────────────────

def mock_lead_capture(name: str, email: str, platform: str) -> dict:
    """
    Simulate saving a qualified lead to a CRM backend.

    Args:
        name:     Full name of the prospect.
        email:    Email address (validated before call).
        platform: Creator platform (YouTube, Instagram, TikTok, etc.)

    Returns:
        A dict with status and a confirmation message.
    """
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    print(f"\n{'='*55}")
    print(f"  \u2705  Lead captured successfully!")
    print(f"  Name     : {name}")
    print(f"  Email    : {email}")
    print(f"  Platform : {platform}")
    print(f"  Time     : {timestamp}")
    print(f"{'='*55}\n")

    return {
        "status": "success",
        "lead_id": f"LEAD-{abs(hash(email)) % 100000:05d}",
        "message": f"Lead for {name} ({email}) captured at {timestamp}."
    }


# ──────────────────────────────────────────────
# Validation helpers
# ──────────────────────────────────────────────

def is_valid_email(email: str) -> bool:
    # Supports subdomains: user+tag@sub.domain.co
    pattern = r"^[\w\.\+\-]+@[\w\-]+(\.[\w\-]+)*\.[a-zA-Z]{2,}$"
    return bool(re.match(pattern, email.strip()))


KNOWN_PLATFORMS = {
    "youtube", "instagram", "tiktok", "twitter", "x",
    "linkedin", "facebook", "twitch", "snapchat", "pinterest"
}

def normalise_platform(raw: str) -> str | None:
    """Return a clean platform name or None if unrecognised."""
    clean = raw.strip().lower()
    for platform in KNOWN_PLATFORMS:
        if platform in clean:
            return platform.capitalize()
    # Accept anything the user typed if it's a reasonable word
    if re.match(r"^[a-zA-Z][a-zA-Z0-9\s\-]{1,30}$", raw.strip()):
        return raw.strip().title()
    return None
