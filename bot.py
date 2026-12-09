"""
Vera AI Challenge — Stateful FastAPI Bot Server.

Exposes the 5 required endpoints:
  - GET  /v1/healthz
  - GET  /v1/metadata
  - POST /v1/context
  - POST /v1/tick
  - POST /v1/reply
Plus optional:
  - POST /v1/teardown

Also exports `compose(category, merchant, trigger, customer=None)` for direct module evaluation.
"""

from __future__ import annotations

import asyncio
import os
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from composer import compose, compose_async, respond_async

# =============================================================================
# APP & STATE
# =============================================================================

app = FastAPI(title="Vera AI Challenge Bot", version="1.0.0")
START_TIME = time.time()

VALID_SCOPES = {"category", "merchant", "customer", "trigger"}
MAX_ACTIONS_PER_TICK = 20
TICK_CONCURRENCY = 8
TICK_TIMEOUT_SECONDS = 24.0


class BotState:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        # (scope, context_id) -> {"version": int, "payload": dict, "delivered_at": str}
        self.contexts: dict[tuple[str, str], dict[str, Any]] = {}
        # conversation_id -> {"merchant_id": str, "customer_id": str | None, "history": list, "bot_messages": list, "user_messages": list, "auto_reply_count": int}
        self.conversations: dict[str, dict[str, Any]] = {}
        # suppression_key -> ts
        self.sent_suppression_keys: set[str] = set()
        # merchant_id -> count of auto-replies seen across conversations
        self.merchant_auto_reply_counts: dict[str, int] = {}
        # opted-out merchant_ids / customer_ids
        self.opted_out_merchants: set[str] = set()
        self.opted_out_customers: set[str] = set()


state = BotState()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _parse_iso(ts: Optional[str]) -> Optional[datetime]:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None


# =============================================================================
# SCHEMAS
# =============================================================================

class ContextPushRequest(BaseModel):
    scope: str
    context_id: str
    version: int
    payload: dict[str, Any]
    delivered_at: str = ""


class TickRequest(BaseModel):
    now: str
    available_triggers: list[str] = Field(default_factory=list)


class ReplyRequest(BaseModel):
    conversation_id: str
    merchant_id: Optional[str] = None
    customer_id: Optional[str] = None
    from_role: str = "merchant"
    message: str
    received_at: str = ""
    turn_number: int = 1


# =============================================================================
# ENDPOINTS
# =============================================================================

@app.get("/v1/healthz")
async def healthz() -> dict[str, Any]:
    counts = {"category": 0, "merchant": 0, "customer": 0, "trigger": 0}
    for (scope, _), _ in state.contexts.items():
        if scope in counts:
            counts[scope] += 1
    return {
        "status": "ok",
        "uptime_seconds": int(time.time() - START_TIME),
        "contexts_loaded": counts,
    }


@app.get("/v1/metadata")
async def metadata() -> dict[str, Any]:
    return {
        "team_name": os.getenv("TEAM_NAME", "VeraForge"),
        "team_members": [os.getenv("TEAM_MEMBER", "Solo Candidate")],
        "model": os.getenv("LLM_MODEL") or (os.getenv("LLM_PROVIDER") or "hybrid-grounded-composer"),
        "approach": "4-context grounded composer with category-voice validation, suppression dedup, and deterministic multi-turn intent/auto-reply state machine",
        "contact_email": os.getenv("CONTACT_EMAIL", "candidate@example.com"),
        "version": "1.0.0",
        "submitted_at": "2026-04-29T00:00:00Z",
    }


@app.post("/v1/context")
async def push_context(body: ContextPushRequest) -> JSONResponse:
    if body.scope not in VALID_SCOPES:
        return JSONResponse(
            status_code=400,
            content={"accepted": False, "reason": "invalid_scope", "details": f"Unknown scope '{body.scope}'"},
        )

    key = (body.scope, body.context_id)
    cur = state.contexts.get(key)
    if cur is not None:
        if body.version == cur["version"]:
            # Idempotent re-post of same version -> no-op, accepted=True
            return JSONResponse(
                status_code=200,
                content={
                    "accepted": True,
                    "ack_id": f"ack_{body.context_id}_v{body.version}",
                    "stored_at": _utc_now_iso(),
                },
            )
        if body.version < cur["version"]:
            return JSONResponse(
                status_code=409,
                content={
                    "accepted": False,
                    "reason": "stale_version",
                    "current_version": cur["version"],
                },
            )

    state.contexts[key] = {
        "version": body.version,
        "payload": body.payload,
        "delivered_at": body.delivered_at,
    }
    return JSONResponse(
        status_code=200,
        content={
            "accepted": True,
            "ack_id": f"ack_{body.context_id}_v{body.version}",
            "stored_at": _utc_now_iso(),
        },
    )


@app.post("/v1/tick")
async def tick(body: TickRequest) -> dict[str, Any]:
    now_dt = _parse_iso(body.now)
    candidates: list[tuple[int, str, dict, dict, dict, Optional[dict]]] = []
    seen_merchants_this_tick: set[str] = set()

    for trg_id in body.available_triggers:
        trg = state.contexts.get(("trigger", trg_id), {}).get("payload")
        if not trg:
            continue

        # Skip expired triggers
        exp_dt = _parse_iso(trg.get("expires_at"))
        if now_dt and exp_dt and exp_dt < now_dt:
            continue

        # Skip already-suppressed triggers
        supp_key = trg.get("suppression_key") or f"{trg.get('kind', 'trg')}:{trg_id}"
        if supp_key in state.sent_suppression_keys:
            continue

        merchant_id = trg.get("merchant_id") or trg.get("payload", {}).get("merchant_id")
        if not merchant_id or merchant_id in state.opted_out_merchants:
            continue

        # At most 1 proactive action per merchant per tick
        if merchant_id in seen_merchants_this_tick:
            continue

        merchant = state.contexts.get(("merchant", merchant_id), {}).get("payload")
        if not merchant:
            continue

        cat_slug = merchant.get("category_slug") or trg.get("payload", {}).get("category")
        category = state.contexts.get(("category", cat_slug), {}).get("payload") if cat_slug else None
        if not category:
            continue

        customer_id = trg.get("customer_id")
        customer = None
        if customer_id:
            if customer_id in state.opted_out_customers:
                continue
            customer = state.contexts.get(("customer", customer_id), {}).get("payload")

        urgency = int(trg.get("urgency", 1))
        candidates.append((urgency, trg_id, trg, category, merchant, customer))
        seen_merchants_this_tick.add(merchant_id)

    # Prioritize highest urgency first and cap at MAX_ACTIONS_PER_TICK (20)
    candidates.sort(key=lambda x: x[0], reverse=True)
    candidates = candidates[:MAX_ACTIONS_PER_TICK]

    if not candidates:
        return {"actions": []}

    sem = asyncio.Semaphore(TICK_CONCURRENCY)

    async def _compose_one(item: tuple[int, str, dict, dict, dict, Optional[dict]]) -> Optional[dict[str, Any]]:
        _, trg_id, trg, category, merchant, customer = item
        async with sem:
            composed = await compose_async(category, merchant, trg, customer)
        m_id = merchant.get("merchant_id", "")
        c_id = customer.get("customer_id") if customer else trg.get("customer_id")
        conv_id = f"conv_{m_id}_{trg_id}_{uuid.uuid4().hex[:6]}"
        supp_key = composed.get("suppression_key") or trg.get("suppression_key") or f"{trg_id}:{m_id}"

        state.sent_suppression_keys.add(supp_key)
        state.conversations[conv_id] = {
            "merchant_id": m_id,
            "customer_id": c_id,
            "history": [{"from": "vera", "body": composed["body"]}],
            "bot_messages": [composed["body"]],
            "user_messages": [],
            "auto_reply_count": 0,
        }

        return {
            "conversation_id": conv_id,
            "merchant_id": m_id,
            "customer_id": c_id,
            "send_as": composed["send_as"],
            "trigger_id": trg_id,
            "template_name": composed["template_name"],
            "template_params": composed["template_params"],
            "body": composed["body"],
            "cta": composed["cta"],
            "suppression_key": supp_key,
            "rationale": composed["rationale"],
        }

    try:
        results = await asyncio.wait_for(
            asyncio.gather(*[_compose_one(c) for c in candidates], return_exceptions=True),
            timeout=TICK_TIMEOUT_SECONDS,
        )
        actions = [r for r in results if isinstance(r, dict)]
    except asyncio.TimeoutError:
        actions = []

    return {"actions": actions}


@app.post("/v1/reply")
async def reply(body: ReplyRequest) -> dict[str, Any]:
    conv = state.conversations.setdefault(
        body.conversation_id,
        {
            "merchant_id": body.merchant_id,
            "customer_id": body.customer_id,
            "history": [],
            "bot_messages": [],
            "user_messages": [],
            "auto_reply_count": 0,
        },
    )

    m_id = body.merchant_id or conv.get("merchant_id")
    merchant = state.contexts.get(("merchant", m_id), {}).get("payload") if m_id else None
    cat_slug = merchant.get("category_slug") if merchant else None
    category = state.contexts.get(("category", cat_slug), {}).get("payload") if cat_slug else None

    m_auto_count = state.merchant_auto_reply_counts.get(m_id, 0) if m_id else 0

    result = await respond_async(
        conversation_state=conv,
        merchant_message=body.message,
        turn_number=body.turn_number,
        merchant_auto_reply_count=m_auto_count,
        merchant=merchant,
        category=category,
    )

    # Update state after decision
    conv["user_messages"].append(body.message)
    conv["history"].append({"from": body.from_role, "body": body.message})

    if result.pop("_auto_reply", False):
        conv["auto_reply_count"] += 1
        if m_id:
            state.merchant_auto_reply_counts[m_id] = m_auto_count + 1

    if result.pop("_opt_out", False):
        if m_id:
            state.opted_out_merchants.add(m_id)
        if body.customer_id:
            state.opted_out_customers.add(body.customer_id)

    if result.get("action") == "send" and result.get("body"):
        conv["bot_messages"].append(result["body"])
        conv["history"].append({"from": "vera", "body": result["body"]})

    return result


@app.post("/v1/teardown")
async def teardown() -> dict[str, Any]:
    state.reset()
    return {"status": "ok", "message": "State cleared"}
