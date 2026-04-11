#!/usr/bin/env python3
"""
main.py – CLI entry-point for the AutoStream AI Agent.

Run:
    python main.py

Environment variables:
    ANTHROPIC_API_KEY   (required) – your Anthropic API key
"""

import os
import sys
from dotenv import load_dotenv

load_dotenv()

# Validate API key early
# REPLACE with:
if not os.getenv("GOOGLE_API_KEY"):
    os.environ["GOOGLE_API_KEY"] = "AIzaSyBH6XY****************************z3ZSJSbQGKoigcWC4k"

from agent.agent import chat, initial_state  # noqa: E402 (after env check)

BANNER = """
╔══════════════════════════════════════════════════════╗
║           AutoStream AI Assistant  🎬                ║
║   AI-powered video editing for content creators      ║
╠══════════════════════════════════════════════════════╣
║  Type your message and press Enter.                  ║
║  Type  'quit'  or  'exit'  to end the session.      ║
╚══════════════════════════════════════════════════════╝
"""


def run_cli():
    import sys
    sys.stdout.flush()
    print(BANNER)

    state = initial_state()

    opening_reply, state = chat("hello", state)
    sys.stdout.flush()
    print(f"\nAlex: {opening_reply}\n")
    sys.stdout.flush()

    while True:
        sys.stdout.flush()
        user_input = input("You: ").strip()

        if not user_input:
            continue

        if user_input.lower() in {"quit", "exit", "bye", "goodbye"}:
            print("\nAlex: Thanks for chatting! Feel free to reach out anytime.\n")
            break

        reply, state = chat(user_input, state)
        print(f"\nAlex: {reply}\n")
        sys.stdout.flush()

        if state.get("lead_stage") == "done":
            print("-" * 56)
            print("  Lead successfully captured. Session complete.")
            print("-" * 56 + "\n")
            break


if __name__ == "__main__":
    run_cli()


if __name__ == "__main__":
    run_cli()
