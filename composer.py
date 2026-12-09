"""
Grounded 4-Context Message Composer & Multi-Turn Reply Engine for Vera (magicpin AI Challenge).

Supports:
- Multi-provider LLM composition (Gemini, OpenAI, Anthropic, DeepSeek, Groq, OpenRouter) via httpx
- Deterministic context-grounded fallback when no API key is set or on LLM timeout
- Post-LLM validation (taboo vocabulary, single CTA, send_as attribution, anti-repetition)
- Multi-turn state machine (auto-reply detection, opt-out/hostile handling, intent-to-action handoff, wait, off-topic pivot)
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Optional

import httpx

# =============================================================================
# CONFIGURATION
# =============================================================================

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "").strip().lower()
LLM_API_KEY = os.getenv("LLM_API_KEY", "").strip()
LLM_MODEL = os.getenv("LLM_MODEL", "").strip()
LLM_TIMEOUT_SECONDS = float(os.getenv("LLM_TIMEOUT_SECONDS", "12.0"))

# =============================================================================
# CONSTANTS & PATTERNS
# =============================================================================

AUTO_REPLY_PATTERNS = [
    r"thank you for contacting",
    r"thanks for contacting",
    r"our team will respond",
    r"we will get back to you",
    r"will respond shortly",
    r"currently unavailable",
    r"away from",
    r"automated assistant",
    r"auto[- ]?reply",
    r"out of office",
    r"hamari team tak",
    r"aapki jaankari ke liye.*shukriya",
    r"business hours",
]

HOSTILE_OR_OPTOUT_PATTERNS = [
    r"\bstop\b",
    r"\bunsubscribe\b",
    r"\bspam\b",
    r"\buseless\b",
    r"don'?t message",
    r"do not message",
    r"never message",
    r"mat bhejo",
    r"band karo",
    r"not interested",
    r"no thanks",
    r"leave me alone",
    r"\bblock\b",
    r"\bshut up\b",
    r"\bfuck\b",
    r"\bidiot\b",
]

COMMITMENT_PATTERNS = [
    r"\bok\s*let'?s\s*do\s*it\b",
    r"\blet'?s\s*do\s*it\b",
    r"\bgo\s*ahead\b",
    r"\byes\b",
    r"\byeah\b",
    r"\byep\b",
    r"\bsure\b",
    r"\bdo\s*it\b",
    r"\bsend\s*(it|me|now)\b",
    r"\bconfirm\b",
    r"\bproceed\b",
    r"\bwhat'?s\s*next\b",
    r"\bkar\s*do\b",
    r"\bbhej\s*do\b",
    r"\bchalega\b",
    r"\bhaan\b",
    r"\bha\s*ji\b",
    r"judna\s*hai",
    r"join\s*magicpin",
    r"^\s*[12]\s*$",
]

WAIT_PATTERNS = [
    r"\bbusy\b",
    r"\blater\b",
    r"\btomorrow\b",
    r"baad\s*mein",
    r"abhi\s*nahi",
    r"in\s*a\s*meeting",
    r"call\s*me\s*back",
]

OFF_TOPIC_PATTERNS = [
    r"\bgst\b",
    r"\bincome\s*tax\b",
    r"\btax\s*return\b",
    r"\bfile\s*my\b",
    r"\bloan\b",
    r"\baadhar\b",
    r"\bpassport\b",
    r"\bcricket\s*score\b",
    r"\bstock\s*market\b",
]

QUALIFYING_FORBIDDEN_IN_ACTION = [
    "would you",
    "do you",
    "can you tell",
    "what if",
    "how about",
]


def _matches_any(text: str, patterns: list[str]) -> bool:
    low = text.lower().strip()
    return any(re.search(p, low) for p in patterns)


# =============================================================================
# CONTEXT HELPERS
# =============================================================================

def _salutation(category: dict, merchant: dict) -> str:
    identity = merchant.get("identity", {})
    first = identity.get("owner_first_name") or ""
    name = identity.get("name", "there")
    slug = category.get("slug", "")
    if slug == "dentists" and first:
        return f"Dr. {first}"
    if first:
        return first
    return name


def _pick_digest_item(category: dict, trigger: dict) -> Optional[dict]:
    payload = trigger.get("payload", {})
    top_id = payload.get("top_item_id")
    digests = category.get("digest", [])
    if top_id:
        for d in digests:
            if d.get("id") == top_id:
                return d
    top_item = payload.get("top_item")
    if isinstance(top_item, dict):
        return top_item
    kind = trigger.get("kind", "")
    for d in digests:
        if d.get("kind") in kind or kind in str(d.get("kind", "")):
            return d
    return digests[0] if digests else None


def _pick_offer(merchant: dict, category: dict) -> Optional[str]:
    offers = merchant.get("offers", [])
    for o in offers:
        if o.get("status") == "active" and o.get("title"):
            return o["title"]
    for o in offers:
        if o.get("title"):
            return o["title"]
    catalog = category.get("offer_catalog", [])
    if catalog:
        return catalog[0].get("title")
    return None


def _wants_hien_mix(merchant: dict, customer: Optional[dict]) -> bool:
    if customer:
        pref = (customer.get("identity", {}).get("language_pref") or "").lower()
        return "hi" in pref
    langs = [l.lower() for l in merchant.get("identity", {}).get("languages", [])]
    return "hi" in langs and len(langs) > 1


def _clean_taboos(body: str, category: dict) -> str:
    taboos = category.get("voice", {}).get("vocab_taboo", [])
    cleaned = body
    for t in taboos:
        word = t.split("(")[0].strip()
        if word and len(word) > 2:
            cleaned = re.sub(re.escape(word), "", cleaned, flags=re.IGNORECASE)
    return re.sub(r"\s{2,}", " ", cleaned).strip()


# =============================================================================
# DETERMINISTIC CONTEXT-GROUNDED COMPOSER (FAST & ZERO-HALLUCINATION)
# =============================================================================

def compose_deterministic(
    category: dict,
    merchant: dict,
    trigger: dict,
    customer: Optional[dict] = None,
) -> dict[str, Any]:
    """Compose a high-specificity, category-voiced message strictly from provided contexts."""
    slug = category.get("slug", "business")
    identity = merchant.get("identity", {})
    m_name = identity.get("name", "your business")
    locality = identity.get("locality", "")
    city = identity.get("city", "")
    loc_str = f"{locality}, {city}".strip(", ")
    sal = _salutation(category, merchant)

    perf = merchant.get("performance", {})
    views = perf.get("views")
    calls = perf.get("calls")
    ctr = perf.get("ctr")
    delta_7d = perf.get("delta_7d", {})
    peer_stats = category.get("peer_stats", {})
    peer_ctr = peer_stats.get("avg_ctr")
    peer_reviews = peer_stats.get("avg_review_count")

    active_offer = _pick_offer(merchant, category)
    cust_agg = merchant.get("customer_aggregate", {})
    signals = merchant.get("signals", [])
    reviews = merchant.get("review_themes", [])

    t_id = trigger.get("id", "trg")
    kind = trigger.get("kind", "general")
    payload = trigger.get("payload", {})
    suppression_key = trigger.get("suppression_key") or f"{kind}:{merchant.get('merchant_id', '')}"

    # 1. Customer-facing scope
    if customer is not None or trigger.get("scope") == "customer":
        c_name = (customer or {}).get("identity", {}).get("name", "there")
        c_name_first = c_name.split("(")[0].strip()
        hien = _wants_hien_mix(merchant, customer)
        pref_slots = (customer or {}).get("preferences", {}).get("preferred_slots", "").replace("_", " ")
        slots = payload.get("available_slots", [])
        rel = (customer or {}).get("relationship", {})
        last_visit = rel.get("last_visit", "")
        fav_dish = rel.get("favourite_dish")

        if kind == "recall_due":
            slot_text = " ya ".join(s.get("label", "") for s in slots[:2]) if slots else (pref_slots or "this week")
            offer_part = f" ({active_offer})" if active_offer else ""
            if hien:
                body = (
                    f"Hi {c_name_first}, {m_name} here 🦷 It's been a while since your last visit"
                    f"{f' ({last_visit})' if last_visit else ''} — your cleaning recall is due{offer_part}. "
                    f"Aapke liye slots ready hain: {slot_text}. Reply YES to confirm a slot or tell us a time that works."
                )
            else:
                body = (
                    f"Hi {c_name_first}, {m_name} here 🦷 Your scheduled recall checkup is due"
                    f"{offer_part}. We have open slots: {slot_text}. "
                    f"Reply YES to lock one in or share a time that works."
                )
            cta = "binary_yes_no"
            rationale = f"Customer-facing recall_due honoring {c_name_first}'s preferences and real clinic offer."

        elif "wedding" in kind or "bridal" in kind:
            days = payload.get("days_to_wedding")
            days_txt = f"{days} days to your wedding" if days else "Ahead of your wedding"
            body = (
                f"Hi {c_name_first} 💍 {sal} from {m_name} ({locality}) here. {days_txt} — "
                f"perfect window to lock in your pre-bridal skin prep after your trial. "
                f"Want me to block your preferred {pref_slots or 'Saturday'} slot next week? Reply YES to confirm."
            )
            cta = "binary_yes_no"
            rationale = "Customer-facing bridal followup anchored on wedding countdown and trial history."

        else:
            detail = f"especially around your favourite {fav_dish}" if fav_dish else (f"with {active_offer}" if active_offer else "")
            if hien:
                body = (
                    f"Hi {c_name_first}, {m_name} ({locality}) se message hai. "
                    f"We'd love to see you back {detail}. "
                    f"Aapke liye {pref_slots or 'weekend'} slot reserve kar dein? Reply YES."
                )
            else:
                body = (
                    f"Hi {c_name_first}, {m_name} ({locality}) here. "
                    f"We've saved a spot for you {detail}. "
                    f"Want us to confirm your {pref_slots or 'preferred'} slot? Reply YES."
                )
            cta = "binary_yes_no"
            rationale = f"Customer-facing {kind} message grounded in relationship history and consent."

        return {
            "body": _clean_taboos(body, category),
            "cta": cta,
            "send_as": "merchant_on_behalf",
            "template_name": f"merchant_{kind}_v1",
            "template_params": [c_name_first, m_name, active_offer or "checkup"],
            "suppression_key": suppression_key,
            "rationale": rationale,
        }

    # 2. Merchant-facing scope
    if kind in ("research_digest", "regulation_change"):
        item = _pick_digest_item(category, trigger) or {}
        title = item.get("title", "new industry update")
        source = item.get("source", "")
        trial_n = item.get("trial_n")
        segment = item.get("patient_segment", "").replace("_", " ")
        summary = item.get("summary", "")
        deadline = payload.get("deadline_iso") or ""

        cohort_note = ""
        if cust_agg.get("high_risk_adult_count"):
            cohort_note = f"Relevant to your {cust_agg['high_risk_adult_count']} high-risk adult patients: "
        elif segment:
            cohort_note = f"Relevant to your {segment} cohort: "

        trial_note = f" (n={trial_n:,})" if isinstance(trial_n, int) else ""
        src_note = f" — {source}" if source else ""
        deadline_note = f" Deadline: {deadline}." if deadline else ""

        if kind == "regulation_change":
            body = (
                f"{sal}, compliance update{src_note}: {title}.{deadline_note} "
                f"{summary[:140]} Want me to send the 3-step audit checklist for {m_name}? Reply YES."
            )
            cta = "binary_yes_no"
        else:
            body = (
                f"{sal}, {title}{trial_note}.{src_note} {cohort_note}"
                f"{summary[:130]} Want me to pull the 2-min summary + draft a patient WhatsApp around it?"
            )
            cta = "open_ended"
        rationale = f"Grounded in {source or 'digest'} item {item.get('id', '')} and merchant cohort."

    elif kind == "ipl_match_today":
        match = payload.get("match", "IPL match")
        venue = payload.get("venue", city)
        is_weeknight = payload.get("is_weeknight", True)
        offer_txt = active_offer or "your top combo"
        if not is_weeknight:
            body = (
                f"Quick heads-up {sal} — {match} at {venue} tonight. "
                f"Weekend IPL matches typically dip dine-in covers as fans watch at home; "
                f"push {offer_txt} as a delivery-only match special instead. "
                f"Want me to draft the banner + WhatsApp blast? Live in 10 min."
            )
        else:
            body = (
                f"Quick heads-up {sal} — {match} tonight ({venue}). "
                f"Great window to push {offer_txt} for pre-match orders at {m_name}. "
                f"Want me to draft the 6pm WhatsApp + Insta story? Takes 5 min."
            )
        cta = "open_ended"
        rationale = f"Leverages {match} timing (is_weeknight={is_weeknight}) and existing offer {offer_txt}."

    elif kind in ("perf_dip", "seasonal_perf_dip"):
        metric = payload.get("metric", "calls")
        delta = payload.get("delta_pct")
        pct_str = f"{abs(int(delta * 100))}%" if isinstance(delta, (int, float)) else "notably"
        if kind == "seasonal_perf_dip" or payload.get("is_expected_seasonal"):
            note = payload.get("season_note", "seasonal window").replace("_", " ")
            body = (
                f"{sal}, {m_name}'s {metric} dipped {pct_str} over 7d — this matches the expected {note}, "
                f"so no need to discount blindly. Your lapsed cohort ({cust_agg.get('lapsed_180d_plus', cust_agg.get('lapsed_90d_plus', 'recent'))} members) is the fastest lever. "
                f"Want me to draft a winback message around {active_offer or 'a trial pass'}?"
            )
        else:
            ctr_note = (
                f" (CTR {ctr:.1%} vs {peer_ctr:.1%} peer median)"
                if isinstance(ctr, float) and isinstance(peer_ctr, float)
                else ""
            )
            body = (
                f"{sal}, {m_name}'s {metric} dropped {pct_str} in the last 7d{ctr_note}. "
                f"{'Also noticed your GBP is unverified, which caps map visibility. ' if not identity.get('verified', True) else ''}"
                f"Want me to push a quick GBP update{f' featuring {active_offer}' if active_offer else ''} today? Reply YES."
            )
        cta = "binary_yes_no"
        rationale = f"Addresses {kind} on {metric} with exact 7d delta and actionable recovery lever."

    elif kind == "renewal_due":
        days_rem = payload.get("days_remaining", merchant.get("subscription", {}).get("days_remaining", "a few"))
        plan = payload.get("plan", merchant.get("subscription", {}).get("plan", "Pro"))
        amt = payload.get("renewal_amount")
        amt_txt = f" (₹{amt:,})" if isinstance(amt, int) else ""
        perf_txt = f"{views:,} views and {calls} calls in 30d" if views is not None and calls is not None else "your active GBP visibility"
        body = (
            f"{sal}, {m_name}'s {plan} plan renews in {days_rem} days{amt_txt}. "
            f"You've driven {perf_txt} this month — renewing now keeps your listing & campaigns uninterrupted. "
            f"Want me to send the 1-click renewal link?"
        )
        cta = "binary_yes_no"
        rationale = f"Urgent renewal_due ({days_rem}d left) anchored on merchant's actual 30d ROI."

    elif kind == "review_theme_emerged":
        theme = payload.get("theme", "customer feedback").replace("_", " ")
        occ = payload.get("occurrences_30d", 3)
        quote = payload.get("common_quote", "")
        quote_txt = f' ("{quote}")' if quote else ""
        body = (
            f"{sal}, spotted a pattern in {m_name}'s reviews: {occ} mentions of '{theme}' in 30d{quote_txt}. "
            f"Replying with a clear fix protects your rating. "
            f"Want me to draft 2 ready-to-post review replies you can approve?"
        )
        cta = "open_ended"
        rationale = f"Surfaces exact review theme '{theme}' ({occ}x in 30d) with effort externalization."

    elif kind == "milestone_reached":
        val = payload.get("value_now", peer_reviews or 100)
        mile = payload.get("milestone_value", val)
        metric = payload.get("metric", "reviews").replace("_", " ")
        body = (
            f"Congrats {sal}! {m_name} is at {val} {metric} (right at the {mile} milestone — well ahead of {loc_str} peers). "
            f"Great moment to turn that social proof into a GBP post{f' with {active_offer}' if active_offer else ''}. "
            f"Want me to draft it now?"
        )
        cta = "open_ended"
        rationale = f"Celebrates {val}/{mile} {metric} milestone with social proof leverage."

    elif kind == "active_planning_intent":
        topic = payload.get("intent_topic", "campaign").replace("_", " ")
        body = (
            f"{sal}, here's a concrete 3-step blueprint for {m_name}'s {topic}: "
            f"(1) anchor on {active_offer or 'a fixed-price bundle'}, "
            f"(2) target {loc_str or 'nearby'} regulars via WhatsApp, "
            f"(3) publish a matching GBP post. Ready for me to draft the WhatsApp copy now? Reply YES."
        )
        cta = "binary_yes_no"
        rationale = f"Advances merchant's active planning intent on {topic} with concrete steps."

    elif kind == "curious_ask_due":
        body = (
            f"Hi {sal}! Quick check — which service at {m_name} has been most asked-for this week? "
            f"I'll turn your answer into a fresh GBP post + a 4-line WhatsApp reply you can reuse. Takes 2 min."
        )
        cta = "open_ended"
        rationale = "Curiosity + reciprocity ask tailored to merchant's busy schedule."

    elif kind == "festival_upcoming":
        fest = payload.get("festival", "the upcoming festival")
        offer_txt = active_offer or "a festive service+price bundle"
        body = (
            f"{sal}, {fest} demand in {loc_str or 'your area'} is building up. "
            f"Launching {offer_txt} early on GBP + WhatsApp helps {m_name} lock bookings before competitors flood feeds. "
            f"Want me to draft the {fest} campaign?"
        )
        cta = "open_ended"
        rationale = f"Timely {fest} prep anchored on {offer_txt}."

    else:
        # Generic but strictly grounded fallback for any unseen trigger kind
        ctr_txt = f" (CTR {ctr:.1%} vs {peer_ctr:.1%} peer median)" if isinstance(ctr, float) and isinstance(peer_ctr, float) else ""
        views_txt = f"{views:,} 30d views" if views is not None else "your recent GBP activity"
        offer_txt = f" around {active_offer}" if active_offer else ""
        body = (
            f"{sal}, quick update for {m_name}: based on {views_txt}{ctr_txt} and today's {kind.replace('_', ' ')} signal, "
            f"we can drive immediate walk-ins{offer_txt}. "
            f"Want me to draft a 1-click WhatsApp + GBP post for {locality or 'your area'}? Reply YES."
        )
        cta = "binary_yes_no"
        rationale = f"Grounded fallback for trigger kind={kind} using merchant metrics and active offer."

    return {
        "body": _clean_taboos(body, category),
        "cta": cta,
        "send_as": "vera",
        "template_name": f"vera_{kind}_v1",
        "template_params": [sal, m_name, active_offer or kind],
        "suppression_key": suppression_key,
        "rationale": rationale,
    }


# =============================================================================
# LLM CLIENT (ASYNC HTTPX)
# =============================================================================

async def _call_llm_async(system: str, prompt: str) -> Optional[str]:
    if not LLM_API_KEY or not LLM_PROVIDER:
        return None

    async with httpx.AsyncClient(timeout=LLM_TIMEOUT_SECONDS) as client:
        if LLM_PROVIDER == "gemini":
            model = LLM_MODEL or "gemini-2.5-flash"
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={LLM_API_KEY}"
            payload = {
                "contents": [{"parts": [{"text": f"{system}\n\n{prompt}"}]}],
                "generationConfig": {"temperature": 0.0, "maxOutputTokens": 600},
            }
            resp = await client.post(url, json=payload)
            resp.raise_for_status()
            return resp.json()["candidates"][0]["content"]["parts"][0]["text"]

        if LLM_PROVIDER == "anthropic":
            model = LLM_MODEL or "claude-3-5-sonnet-20241022"
            resp = await client.post(
                "https://api.anthropic.com/v1/messages",
                headers={
                    "x-api-key": LLM_API_KEY,
                    "anthropic-version": "2023-06-01",
                    "Content-Type": "application/json",
                },
                json={
                    "model": model,
                    "max_tokens": 600,
                    "temperature": 0.0,
                    "system": system,
                    "messages": [{"role": "user", "content": prompt}],
                },
            )
            resp.raise_for_status()
            return resp.json()["content"][0]["text"]

        # OpenAI-compatible: openai, deepseek, groq, openrouter
        endpoints = {
            "openai": ("https://api.openai.com/v1/chat/completions", "gpt-4o-mini"),
            "deepseek": ("https://api.deepseek.com/v1/chat/completions", "deepseek-chat"),
            "groq": ("https://api.groq.com/openai/v1/chat/completions", "llama-3.3-70b-versatile"),
            "openrouter": ("https://openrouter.ai/api/v1/chat/completions", "openai/gpt-4o-mini"),
        }
        if LLM_PROVIDER in endpoints:
            url, default_model = endpoints[LLM_PROVIDER]
            model = LLM_MODEL or default_model
            resp = await client.post(
                url,
                headers={"Authorization": f"Bearer {LLM_API_KEY}", "Content-Type": "application/json"},
                json={
                    "model": model,
                    "temperature": 0.0,
                    "max_tokens": 600,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": prompt},
                    ],
                },
            )
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"]

    return None


def _extract_json(text: str) -> Optional[dict]:
    match = re.search(r"\{[\s\S]*\}", text)
    if not match:
        return None
    try:
        return json.loads(match.group())
    except json.JSONDecodeError:
        return None


# =============================================================================
# PUBLIC ASYNC + SYNC COMPOSE API
# =============================================================================

COMPOSER_SYSTEM_PROMPT = """You are Vera, magicpin's AI merchant growth assistant on WhatsApp.
Compose ONE crisp, high-compulsion WhatsApp message strictly grounded in the 4 contexts provided.

RUBRIC (you are scored 0-10 on each):
1. Specificity: Anchor on verifiable numbers, dates, prices, peer stats, or citations FROM THE CONTEXT. Never invent facts.
2. Category Fit: Match the vertical's voice (dentists=peer/clinical "Dr.", salons=warm/practical, restaurants=operator-to-operator, gyms=coaching, pharmacies=precise/trustworthy). Never use taboo words.
3. Merchant Fit: Use owner first name / clinic name, real offers ("Service @ ₹Price", never generic "% off"), and honor language preference (use natural hi-en mix if "hi" is preferred).
4. Trigger Relevance: Explicitly connect WHY NOW based on the trigger payload.
5. Engagement Compulsion: Use loss aversion, curiosity, social proof, or effort externalization, ending with ONE clear low-friction CTA.

ATTRIBUTION:
- If customer context is provided (or trigger.scope == "customer"), send_as MUST be "merchant_on_behalf" (speaking as the merchant to their customer).
- Otherwise, send_as MUST be "vera".

Return ONLY valid JSON:
{
  "body": "<concise WhatsApp message, no preamble>",
  "cta": "<binary_yes_no | open_ended | slot_choice | none>",
  "send_as": "<vera | merchant_on_behalf>",
  "rationale": "<1-sentence explanation of signal + lever used>"
}"""


async def compose_async(
    category: dict,
    merchant: dict,
    trigger: dict,
    customer: Optional[dict] = None,
) -> dict[str, Any]:
    """Compose a message using LLM (if configured) with deterministic grounded fallback."""
    fallback = compose_deterministic(category, merchant, trigger, customer)
    if not LLM_API_KEY or not LLM_PROVIDER:
        return fallback

    digest_item = _pick_digest_item(category, trigger)
    compact_context = {
        "category": {
            "slug": category.get("slug"),
            "voice": category.get("voice"),
            "peer_stats": category.get("peer_stats"),
            "relevant_digest": digest_item,
            "seasonal_beats": category.get("seasonal_beats", [])[:2],
            "trend_signals": category.get("trend_signals", [])[:2],
        },
        "merchant": {
            "merchant_id": merchant.get("merchant_id"),
            "identity": merchant.get("identity"),
            "subscription": merchant.get("subscription"),
            "performance": merchant.get("performance"),
            "offers": merchant.get("offers"),
            "customer_aggregate": merchant.get("customer_aggregate"),
            "signals": merchant.get("signals"),
            "review_themes": merchant.get("review_themes", [])[:2],
        },
        "trigger": trigger,
        "customer": customer,
    }

    try:
        raw = await _call_llm_async(
            COMPOSER_SYSTEM_PROMPT,
            f"CONTEXT:\n{json.dumps(compact_context, ensure_ascii=False)}",
        )
        parsed = _extract_json(raw or "")
        if parsed and isinstance(parsed.get("body"), str) and parsed["body"].strip():
            body = _clean_taboos(parsed["body"].strip(), category)
            expected_send_as = "merchant_on_behalf" if (customer is not None or trigger.get("scope") == "customer") else "vera"
            return {
                "body": body,
                "cta": parsed.get("cta") or fallback["cta"],
                "send_as": expected_send_as,
                "template_name": fallback["template_name"],
                "template_params": fallback["template_params"],
                "suppression_key": fallback["suppression_key"],
                "rationale": parsed.get("rationale") or fallback["rationale"],
            }
    except Exception:
        pass

    return fallback


def compose(
    category: dict,
    merchant: dict,
    trigger: dict,
    customer: Optional[dict] = None,
) -> dict[str, Any]:
    """Synchronous entrypoint required by challenge-brief.md §7.1."""
    import asyncio

    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop and loop.is_running():
        return compose_deterministic(category, merchant, trigger, customer)
    return asyncio.run(compose_async(category, merchant, trigger, customer))


# =============================================================================
# MULTI-TURN REPLY ENGINE
# =============================================================================

async def respond_async(
    conversation_state: dict[str, Any],
    merchant_message: str,
    turn_number: int,
    merchant_auto_reply_count: int = 0,
    merchant: Optional[dict] = None,
    category: Optional[dict] = None,
) -> dict[str, Any]:
    """
    Decide next action ('send', 'wait', 'end') for an incoming merchant/customer reply.
    Handles:
      1. Auto-reply detection (per-conversation AND per-merchant)
      2. Hostility / opt-out
      3. Commitment / intent-to-action handoff (zero qualifying questions)
      4. Busy / wait request
      5. Off-topic pivot
      6. General follow-up with anti-repetition guard
    """
    msg = (merchant_message or "").strip()
    prior_bot_bodies: list[str] = conversation_state.get("bot_messages", [])
    conv_auto_count: int = conversation_state.get("auto_reply_count", 0)
    sal = _salutation(category or {}, merchant or {}) if merchant else "there"
    active_offer = _pick_offer(merchant or {}, category or {}) if merchant else None

    # 1. Auto-reply detection
    prior_user_msgs: list[str] = conversation_state.get("user_messages", [])
    is_repeat_user_msg = any(m.strip().lower() == msg.lower() for m in prior_user_msgs)
    is_auto = _matches_any(msg, AUTO_REPLY_PATTERNS) or is_repeat_user_msg

    if is_auto:
        total_auto = max(conv_auto_count, merchant_auto_reply_count) + 1
        if total_auto >= 2 or turn_number >= 3:
            return {
                "action": "end",
                "rationale": "Detected repeated WhatsApp Business auto-reply; exiting gracefully to avoid wasting turns.",
                "_auto_reply": True,
            }
        body = (
            "Got it — looks like an automated reply. If the owner or manager sees this, "
            "just reply YES and I'll share the ready-to-publish draft."
        )
        return {
            "action": "send",
            "body": body,
            "cta": "binary_yes_no",
            "rationale": "First auto-reply detected; sending one concise owner-bypass message before exiting.",
            "_auto_reply": True,
        }

    # 2. Hostile / Opt-out
    if _matches_any(msg, HOSTILE_OR_OPTOUT_PATTERNS):
        return {
            "action": "end",
            "rationale": "Merchant requested stop or expressed hostility; honoring opt-out immediately and suppressing future outreach.",
            "_opt_out": True,
        }

    # 3. Wait / Busy
    if _matches_any(msg, WAIT_PATTERNS):
        return {
            "action": "wait",
            "wait_seconds": 1800,
            "rationale": "Merchant indicated they are busy; backing off 30 minutes.",
        }

    # 4. Commitment / Intent Handoff -> Immediate ACTION mode (NO qualifying questions!)
    if _matches_any(msg, COMMITMENT_PATTERNS):
        m_name = (merchant or {}).get("identity", {}).get("name", "your business")
        offer_part = f" featuring {active_offer}" if active_offer else ""
        action_body = (
            f"Done, proceeding now! Here is the ready-to-go draft for {m_name}{offer_part}: "
            f"'Visit {m_name} this week{f' — {active_offer}' if active_offer else ''}. Limited slots open, message us to book.' "
            f"Next step: I'm queuing this for your GBP post & WhatsApp broadcast — confirm if you want it live today."
        )
        # Ensure zero forbidden qualifying phrases
        for q in QUALIFYING_FORBIDDEN_IN_ACTION:
            action_body = re.sub(re.escape(q), "", action_body, flags=re.IGNORECASE)
        if action_body in prior_bot_bodies:
            action_body = f"Confirmed and sending now — your {m_name} draft is queued and ready. Next step: check your dashboard preview."
        return {
            "action": "send",
            "body": action_body,
            "cta": "none",
            "rationale": "Merchant committed; switched immediately from qualification to action mode with concrete deliverable.",
        }

    # 5. Off-topic / Curveball
    if _matches_any(msg, OFF_TOPIC_PATTERNS):
        body = (
            f"I can't help with {msg[:30].strip()} — I'm Vera, focused on growing {sal}'s Google Business Profile, "
            f"local offers, and customer recall on WhatsApp. Want me to draft a quick GBP post{f' for {active_offer}' if active_offer else ''} instead?"
        )
        return {
            "action": "send",
            "body": body,
            "cta": "open_ended",
            "rationale": "Off-topic request declined politely; pivoted back to Vera's merchant-growth mission.",
        }

    # 6. General question / nuanced reply -> LLM if available, else grounded deterministic
    if LLM_API_KEY and LLM_PROVIDER:
        try:
            reply_sys = (
                "You are Vera, magicpin's WhatsApp merchant assistant. Reply concisely (<= 280 chars) to the merchant. "
                "Stay grounded in their context. Never repeat a previous message verbatim. "
                "If they are ready to act, switch to action mode immediately (use words like Done, Sending, Confirmed, Here is) with NO qualifying questions. "
                "Return ONLY JSON: {\"action\": \"send\", \"body\": \"...\", \"cta\": \"open_ended\", \"rationale\": \"...\"}"
            )
            ctx_summary = {
                "merchant_name": (merchant or {}).get("identity", {}).get("name"),
                "active_offer": active_offer,
                "history": conversation_state.get("history", [])[-4:],
                "latest_message": msg,
            }
            raw = await _call_llm_async(reply_sys, json.dumps(ctx_summary, ensure_ascii=False))
            parsed = _extract_json(raw or "")
            if parsed and parsed.get("action") in ("send", "wait", "end"):
                body = (parsed.get("body") or "").strip()
                if parsed["action"] == "send" and body and body not in prior_bot_bodies:
                    return {
                        "action": "send",
                        "body": body,
                        "cta": parsed.get("cta", "open_ended"),
                        "rationale": parsed.get("rationale", "LLM contextual reply"),
                    }
        except Exception:
            pass

    # Deterministic fallback reply with anti-repetition
    m_name = (merchant or {}).get("identity", {}).get("name", "your business")
    body = (
        f"Got it, {sal}. For {m_name}{f' ({active_offer})' if active_offer else ''}, "
        f"the fastest next step is a 1-click GBP update + WhatsApp draft ready for your approval. "
        f"Reply YES and I'll send the preview."
    )
    if body in prior_bot_bodies:
        body = f"Understood, {sal} — I've noted that for {m_name}. Say GO whenever you want the draft sent over."
    return {
        "action": "send",
        "body": body,
        "cta": "binary_yes_no",
        "rationale": "Contextual follow-up grounded in merchant identity and active offer.",
    }
