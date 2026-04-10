# AutoStream AI Agent 🎬

> A production-grade Conversational AI Sales Agent built with **LangGraph + Claude 3 Haiku**  
> Handles product Q&A, detects high-intent users, and captures leads automatically.

---

## Table of Contents

1. [Overview](#overview)
2. [Architecture](#architecture)
3. [Project Structure](#project-structure)
4. [How to Run Locally](#how-to-run-locally)
5. [Example Conversation](#example-conversation)
6. [WhatsApp Deployment via Webhooks](#whatsapp-deployment-via-webhooks)
7. [Running Tests](#running-tests)
8. [Design Decisions](#design-decisions)

---

## Overview

This agent acts as **Alex**, an AI sales assistant for **AutoStream** — a fictional SaaS platform providing automated video editing tools for content creators.

### Capabilities

| Capability | Details |
|---|---|
| 🗣️ Intent Detection | Classifies: greeting / product inquiry / high-intent lead |
| 📚 RAG Q&A | Answers pricing, features, and policy questions from local knowledge base |
| 🎯 Lead Qualification | Collects name, email, platform — one field at a time |
| ⚙️ Tool Execution | Calls `mock_lead_capture()` only after all fields are verified |
| 🧠 Memory | Full conversation state retained across all turns via LangGraph |

---

## Architecture

### Why LangGraph?

LangGraph was chosen over a simple chain because this agent requires **conditional branching** and **persistent state** across turns — exactly what a graph-based workflow provides.

Key advantages:
- **Typed state dict** (`AgentState`) flows through every node, giving each node full access to conversation history, lead collection progress, and detected intent
- **Conditional edges** allow routing decisions (e.g., "has the user shown high intent? → qualify_lead; are all fields collected? → capture_lead") without tangled if/else logic
- **Natural extensibility** — adding a new capability (e.g., booking a demo) means adding a node + edge, not refactoring the whole chain

### Graph Flow

```
User Input
    │
    ▼
[router] ──── classify intent ────────────────────────────────┐
    │                                                          │
    ├── greeting      → [greet]                               │
    ├── product_inquiry → [answer]  (RAG retrieval)           │
    ├── high_intent   → [qualify_lead]                        │
    ├── lead_info     → [qualify_lead]                        │
    └── unknown       → [unknown]                             │
                                                              │
[qualify_lead] ─── all fields collected? ──── Yes → [capture_lead]
                           │
                          No → END (ask next field next turn)
```

### State Management

`AgentState` is a `TypedDict` that persists across every conversation turn:

```python
class AgentState(TypedDict):
    messages:       list          # Full chat history (HumanMessage + AIMessage)
    intent:         Optional[str] # Latest classified intent
    lead_stage:     Optional[str] # None | "collecting" | "done"
    lead_name:      Optional[str]
    lead_email:     Optional[str]
    lead_platform:  Optional[str]
    awaiting_field: Optional[str] # "name" | "email" | "platform" | None
```

Because LangGraph passes state as an immutable dict through nodes (using `add_messages` for list merging), there is **no global mutable state** — each turn produces a new updated state snapshot. This makes the agent deterministic and easy to debug.

### RAG Pipeline

The RAG layer uses a **local JSON knowledge base** (`knowledge_base/autostream_kb.json`) with keyword-overlap scoring:

1. KB is flattened into searchable text chunks at startup
2. Each chunk is scored against the user query by word-intersection count
3. Top-3 chunks are injected into the LLM system prompt as context
4. LLM is instructed to answer **only** from provided context

For production, this would be replaced with **ChromaDB + text-embedding-3-small** for semantic similarity search.

---

## Project Structure

```
autostream-agent/
├── main.py                          # CLI entry-point
├── requirements.txt
├── .env.example                     # API key template
├── .gitignore
│
├── knowledge_base/
│   └── autostream_kb.json           # Product info, pricing, policies, FAQs
│
├── agent/
│   ├── __init__.py
│   ├── agent.py                     # LangGraph graph + nodes + state
│   ├── intent.py                    # Intent classification (regex + enum)
│   └── rag.py                       # Knowledge base retrieval
│
├── tools/
│   ├── __init__.py
│   └── tools.py                     # mock_lead_capture + validation helpers
│
└── tests/
    ├── __init__.py
    └── test_agent.py                # pytest test suite
```

---

## How to Run Locally

### Prerequisites

- Python 3.9 or higher
- An [Anthropic API key](https://console.anthropic.com/)

### Step 1 – Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/autostream-agent.git
cd autostream-agent
```

### Step 2 – Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate        # macOS/Linux
# venv\Scripts\activate         # Windows
```

### Step 3 – Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4 – Configure your API key

```bash
cp .env.example .env
# Open .env and set:  ANTHROPIC_API_KEY=sk-ant-your-key-here
```

### Step 5 – Run the agent

```bash
python main.py
```

---

## Example Conversation

```
╔══════════════════════════════════════════════════════╗
║           AutoStream AI Assistant  🎬                ║
╚══════════════════════════════════════════════════════╝

🤖  Alex: Hey there! I'm Alex, your AutoStream assistant. Whether you're
          curious about our plans, features, or just want to get started —
          I'm here to help! What can I do for you today?

👤  You: Hi, tell me about your pricing.

🤖  Alex: Great question! AutoStream has two plans:

          **Basic Plan – $29/month**
          • 10 videos/month, 720p export, auto-cut & trim, email support

          **Pro Plan – $79/month**
          • Unlimited videos, 4K export, AI captions, custom branding,
            24/7 priority support, and team collaboration

          Would you like more detail on either plan?

👤  You: That sounds great, I want to sign up for Pro for my YouTube channel.

🤖  Alex: Awesome choice! The Pro plan is perfect for YouTube creators.
          To get you set up, could I grab your full name first?

👤  You: I'm Sarah Johnson

🤖  Alex: Great to meet you, Sarah! What's your email address?

👤  You: sarah@contentcreator.io

🤖  Alex: Perfect. And you mentioned YouTube — is that your primary platform?

👤  You: Yes, YouTube mainly.

═══════════════════════════════════════════════════════
  ✅  Lead captured successfully!
  Name     : Sarah Johnson
  Email    : sarah@contentcreator.io
  Platform : Youtube
  Time     : 2025-07-10 14:32:07 UTC
═══════════════════════════════════════════════════════

🤖  Alex: You're all set, Sarah! 🎉 Welcome to AutoStream Pro!
          You'll receive a welcome email at sarah@contentcreator.io shortly
          with your login details and how to activate your 7-day free trial.
          Can't wait to see what you create on YouTube!
```

---

## WhatsApp Deployment via Webhooks

To deploy this agent on WhatsApp, you would use the **WhatsApp Business API (Cloud API)** with a webhook integration:

### Architecture

```
WhatsApp User
     │  (sends message)
     ▼
WhatsApp Cloud API
     │  POST /webhook  (JSON payload)
     ▼
Your Server (FastAPI / Flask)
  ├── Verify webhook token (GET /webhook)
  ├── Parse incoming message
  ├── Load session state from Redis (keyed by phone number)
  ├── Call agent.chat(user_input, state)
  ├── Save updated state back to Redis
  └── POST reply to WhatsApp Send Message API
```

### Implementation Steps

**1. Register a Meta App**
- Create an app at [developers.facebook.com](https://developers.facebook.com)
- Enable WhatsApp product, add a phone number, get `WHATSAPP_TOKEN`

**2. Create a Webhook Endpoint**

```python
# webhook.py (FastAPI example)
from fastapi import FastAPI, Request
from agent.agent import chat, initial_state
import redis, json, httpx

app = FastAPI()
r = redis.Redis(host="localhost", port=6379, decode_responses=True)

VERIFY_TOKEN = "your_verify_token"
WA_TOKEN     = "your_whatsapp_token"
WA_PHONE_ID  = "your_phone_number_id"

@app.get("/webhook")
async def verify(request: Request):
    params = request.query_params
    if params.get("hub.verify_token") == VERIFY_TOKEN:
        return int(params["hub.challenge"])
    return {"error": "Forbidden"}, 403

@app.post("/webhook")
async def receive_message(request: Request):
    body = await request.json()
    entry = body["entry"][0]["changes"][0]["value"]
    message = entry.get("messages", [None])[0]
    if not message or message["type"] != "text":
        return {"status": "ignored"}

    phone  = message["from"]
    text   = message["text"]["body"]

    # Load or create session state (persisted in Redis per phone number)
    raw    = r.get(f"session:{phone}")
    state  = json.loads(raw) if raw else initial_state()

    reply, new_state = chat(text, state)

    # Persist updated state
    r.setex(f"session:{phone}", 3600, json.dumps(new_state, default=str))

    # Send reply via WhatsApp Cloud API
    async with httpx.AsyncClient() as client:
        await client.post(
            f"https://graph.facebook.com/v19.0/{WA_PHONE_ID}/messages",
            headers={"Authorization": f"Bearer {WA_TOKEN}"},
            json={
                "messaging_product": "whatsapp",
                "to": phone,
                "type": "text",
                "text": {"body": reply}
            }
        )
    return {"status": "ok"}
```

**3. Session Persistence**  
Each user's `AgentState` is stored in **Redis** keyed by phone number with a 1-hour TTL. This preserves multi-turn memory across WhatsApp sessions exactly as in the CLI.

**4. Deploy**  
Host on Railway / Render / AWS Lambda, expose via HTTPS, and register the URL in the Meta Developer Portal webhook settings.

---

## Running Tests

```bash
pytest tests/ -v
```

All tests run without an API key (they test intent detection, RAG retrieval, and tool validation — not LLM calls).

---

## Design Decisions

| Decision | Rationale |
|---|---|
| **LangGraph over plain LangChain** | Stateful graph enables clean conditional routing between nodes without tangled if/else chains |
| **Claude 3 Haiku** | Fast, cost-efficient, and specified in the assignment; easy to swap for GPT-4o-mini via `langchain_openai` |
| **Local JSON KB** | Zero external dependencies for RAG — production would use ChromaDB + embeddings |
| **Regex intent detection** | Instant, deterministic, no LLM cost for simple greetings/pricing queries; LLM handles nuance |
| **Field-by-field lead collection** | Prevents overwhelming users; each turn validates one field before asking for the next |
| **Email validation before capture** | `mock_lead_capture` is never called with a malformed email — guards data quality |
