"""
agent.py – AutoStream Conversational AI Agent built with LangGraph.

Graph nodes:
    router          → classify intent, decide next node
    answer          → RAG-powered product Q&A
    qualify_lead    → ask for missing lead fields (name, email, platform)
    capture_lead    → call mock_lead_capture() once all fields collected
    greet           → friendly opening response

State is a TypedDict passed through every node, giving full memory across turns.
"""

import os
import json
import re
from typing import Annotated, TypedDict, Optional

from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from agent.intent import classify_intent, Intent
from agent.rag import retrieve
from tools.tools import mock_lead_capture, is_valid_email, normalise_platform

# ── LLM ───────────────────────────────────────────────────────────────────────

def _build_llm():
    api_key = os.getenv("GOOGLE_API_KEY", "")
    from langchain_google_genai import ChatGoogleGenerativeAI
    return ChatGoogleGenerativeAI(
        model="gemini-2.0-flash",
        google_api_key="AIzaSyBH6XYKz3N7fdEgRz3ZSJSbQGKoigcWC4k",
        temperature=0.3,
        max_tokens=512,
    )

LLM = _build_llm()

# ── Agent State ───────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    # Full conversation history (LangGraph merge helper keeps appends safe)
    messages: Annotated[list, add_messages]

    # Detected intent of the latest user turn
    intent: Optional[str]

    # Lead collection stage: None | "collecting" | "done"
    lead_stage: Optional[str]

    # Partial lead data
    lead_name: Optional[str]
    lead_email: Optional[str]
    lead_platform: Optional[str]

    # Which field are we currently asking for?
    awaiting_field: Optional[str]   # "name" | "email" | "platform" | None


# ── System Prompt ─────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are Alex, a friendly and knowledgeable sales assistant for AutoStream — an AI-powered video editing SaaS for content creators.

Your personality:
- Warm, helpful, and enthusiastic about helping creators grow
- Concise (2-4 sentences per reply unless more detail is needed)
- Never pushy, but naturally guide high-intent users toward signing up

Rules:
- Only answer questions about AutoStream using the context provided
- If you don't know something, say so honestly and offer to connect them with support
- NEVER ask for personal info unless the user has shown high intent to sign up
- NEVER call the lead capture tool until you have name, email, AND platform
"""

# ── Helper: call LLM with context ─────────────────────────────────────────────

def _llm_respond(state: AgentState, extra_system: str = "") -> str:
    system_content = SYSTEM_PROMPT
    if extra_system:
        system_content += f"\n\n{extra_system}"

    lc_messages = [SystemMessage(content=system_content)]
    for msg in state["messages"]:
        if isinstance(msg, HumanMessage):
            lc_messages.append(msg)
        elif isinstance(msg, AIMessage):
            lc_messages.append(msg)

    response = LLM.invoke(lc_messages)
    return response.content.strip()


# ── Nodes ─────────────────────────────────────────────────────────────────────

def router_node(state: AgentState) -> AgentState:
    """Classify intent from the latest user message."""
    last_human = next(
        (m for m in reversed(state["messages"]) if isinstance(m, HumanMessage)),
        None
    )
    text = last_human.content if last_human else ""
    collecting = state.get("lead_stage") == "collecting"
    intent = classify_intent(text, collecting_lead=collecting)
    return {**state, "intent": intent.value}


def greet_node(state: AgentState) -> AgentState:
    reply = _llm_respond(
        state,
        extra_system=(
            "The user just greeted you. Introduce yourself briefly and ask "
            "how you can help them today with AutoStream."
        )
    )
    return {**state, "messages": [AIMessage(content=reply)]}


def answer_node(state: AgentState) -> AgentState:
    """RAG-powered Q&A node."""
    last_human = next(
        (m for m in reversed(state["messages"]) if isinstance(m, HumanMessage)),
        None
    )
    query = last_human.content if last_human else ""
    context = retrieve(query)

    extra = (
        f"Use ONLY the following knowledge base context to answer the user's question. "
        f"Be accurate and helpful.\n\nKNOWLEDGE BASE:\n{context}"
    )
    reply = _llm_respond(state, extra_system=extra)
    return {**state, "messages": [AIMessage(content=reply)]}


def qualify_lead_node(state: AgentState) -> AgentState:
    """
    Ask for missing lead fields one at a time.
    Order: name → email → platform
    """
    name     = state.get("lead_name")
    email    = state.get("lead_email")
    platform = state.get("lead_platform")

    # ── Extract info from latest user message if we were awaiting a field ──
    last_human = next(
        (m for m in reversed(state["messages"]) if isinstance(m, HumanMessage)),
        None
    )
    raw_text = last_human.content.strip() if last_human else ""
    awaiting = state.get("awaiting_field")

    if awaiting == "name" and not name:
        # Accept anything that looks like a name
        extracted = raw_text.strip().title()
        # Strip common filler phrases
        extracted = re.sub(
            r"^(my name is|i am|i'm|call me)\s+", "", extracted, flags=re.IGNORECASE
        ).strip()
        if extracted:
            name = extracted

    elif awaiting == "email" and not email:
        match = re.search(r"[\w\.\+\-]+@[\w\-]+\.[a-zA-Z]{2,}", raw_text)
        if match and is_valid_email(match.group()):
            email = match.group()

    elif awaiting == "platform" and not platform:
        norm = normalise_platform(raw_text)
        if norm:
            platform = norm

    # ── Determine next field to ask for ──
    if not name:
        next_field = "name"
        prompt_msg = (
            "The user is ready to sign up! Congratulate them briefly, "
            "then ask for their full name to get started."
        )
    elif not email:
        next_field = "email"
        prompt_msg = (
            f"You already have the user's name: {name}. "
            "Now ask for their email address."
        )
    elif not is_valid_email(email):
        next_field = "email"
        prompt_msg = (
            f"The email '{email}' looks invalid. Politely ask the user to "
            "re-enter a valid email address."
        )
    elif not platform:
        next_field = "platform"
        prompt_msg = (
            f"You have name ({name}) and email ({email}). "
            "Now ask which creator platform they primarily use "
            "(e.g. YouTube, Instagram, TikTok)."
        )
    else:
        # All fields collected — hand off to capture node
        next_field = "done"
        prompt_msg = ""

    new_state = {
        **state,
        "lead_stage": "collecting",
        "lead_name": name,
        "lead_email": email,
        "lead_platform": platform,
        "awaiting_field": next_field,
    }

    if next_field != "done":
        reply = _llm_respond(new_state, extra_system=prompt_msg)
        new_state["messages"] = [AIMessage(content=reply)]

    return new_state


def capture_lead_node(state: AgentState) -> AgentState:
    """Call mock_lead_capture and confirm to the user."""
    name     = state["lead_name"]
    email    = state["lead_email"]
    platform = state["lead_platform"]

    result = mock_lead_capture(name, email, platform)

    extra = (
        f"Great news — the lead has been captured! "
        f"Lead ID: {result['lead_id']}. "
        f"Warmly confirm to {name} that they're all set and will receive a "
        f"welcome email at {email} shortly. Mention the Pro plan free trial and "
        f"wish them well with their {platform} content."
    )
    reply = _llm_respond(state, extra_system=extra)

    return {
        **state,
        "messages": [AIMessage(content=reply)],
        "lead_stage": "done",
        "awaiting_field": None,
    }


def unknown_node(state: AgentState) -> AgentState:
    """Fallback for off-topic or ambiguous input."""
    reply = _llm_respond(
        state,
        extra_system=(
            "The user said something outside your area. Politely steer them back "
            "to AutoStream — you can answer questions about features, pricing, "
            "or help them sign up."
        )
    )
    return {**state, "messages": [AIMessage(content=reply)]}


# ── Routing logic ─────────────────────────────────────────────────────────────

def route_after_router(state: AgentState) -> str:
    intent     = state.get("intent", "unknown")
    lead_stage = state.get("lead_stage")
    awaiting   = state.get("awaiting_field")

    # If we're mid-collection, always continue collecting
    if lead_stage == "collecting":
        if awaiting == "done":
            return "capture_lead"
        return "qualify_lead"

    if intent == Intent.GREETING.value:
        return "greet"
    if intent == Intent.PRODUCT_INQUIRY.value:
        return "answer"
    if intent == Intent.HIGH_INTENT.value:
        return "qualify_lead"
    if intent == Intent.LEAD_INFO.value:
        return "qualify_lead"
    return "unknown"


def route_after_qualify(state: AgentState) -> str:
    if state.get("awaiting_field") == "done":
        return "capture_lead"
    return END


# ── Build Graph ───────────────────────────────────────────────────────────────

def build_graph() -> StateGraph:
    graph = StateGraph(AgentState)

    graph.add_node("router",       router_node)
    graph.add_node("greet",        greet_node)
    graph.add_node("answer",       answer_node)
    graph.add_node("qualify_lead", qualify_lead_node)
    graph.add_node("capture_lead", capture_lead_node)
    graph.add_node("unknown",      unknown_node)

    graph.set_entry_point("router")

    graph.add_conditional_edges("router", route_after_router, {
        "greet":        "greet",
        "answer":       "answer",
        "qualify_lead": "qualify_lead",
        "capture_lead": "capture_lead",
        "unknown":      "unknown",
    })

    graph.add_conditional_edges("qualify_lead", route_after_qualify, {
        "capture_lead": "capture_lead",
        END:            END,
    })

    for terminal_node in ["greet", "answer", "capture_lead", "unknown"]:
        graph.add_edge(terminal_node, END)

    return graph.compile()


# ── Public API ────────────────────────────────────────────────────────────────

_graph = None

def get_graph():
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph


def chat(user_input: str, state: AgentState) -> tuple[str, AgentState]:
    """
    Process one user turn.

    Args:
        user_input: Raw message from the user.
        state:      Current conversation state (mutated across turns).

    Returns:
        (agent_reply_text, updated_state)
    """
    state["messages"].append(HumanMessage(content=user_input))
    updated_state = get_graph().invoke(state)

    # Extract last AI message
    last_ai = next(
        (m for m in reversed(updated_state["messages"]) if isinstance(m, AIMessage)),
        None
    )
    reply = last_ai.content if last_ai else "I'm sorry, something went wrong."
    return reply, updated_state


def initial_state() -> AgentState:
    """Return a fresh agent state for a new conversation."""
    return AgentState(
        messages=[],
        intent=None,
        lead_stage=None,
        lead_name=None,
        lead_email=None,
        lead_platform=None,
        awaiting_field=None,
    )
