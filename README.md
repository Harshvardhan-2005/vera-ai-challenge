# Vera AI Challenge — Grounded 4-Context Engine

## Approach
This bot implements a **hybrid 4-context composition and multi-turn state engine** for magicpin's Vera AI Challenge:
1. **Strict 4-Context Grounding (`composer.py`)**: Every outbound message is anchored on verifiable numbers, dates, peer benchmarks, active `service @ ₹price` offers, and digest citations from the pushed `CategoryContext`, `MerchantContext`, `TriggerContext`, and optional `CustomerContext`. When `LLM_PROVIDER` + `LLM_API_KEY` are configured, it composes with `temperature=0.0` and validates output against `vocab_taboo` and attribution rules (`vera` vs `merchant_on_behalf`); if an LLM call times out or no key is set, a deterministic context-grounded fallback guarantees sub-second responses with zero hallucination.
2. **Stateful HTTP Server (`bot.py`)**: Exposes `/v1/healthz`, `/v1/metadata`, `/v1/context` (idempotent on `(scope, context_id, version)` with `409` on stale versions), `/v1/tick` (concurrency-capped via `asyncio.Semaphore(8)`, `<24s` timeout guard, `<=20` actions/tick, `suppression_key` dedup, urgency ranking), `/v1/reply`, and `/v1/teardown`.
3. **Multi-Turn Reply State Machine**:
   - **Auto-reply detection** (both per-conversation and per-merchant): 1 concise owner-bypass attempt, then immediate `end` on repeated canned replies.
   - **Intent-to-action handoff**: Detects commitment signals (`"Ok lets do it"`, `"yes"`, `"go ahead"`, `"mujhe judna hai"`) and immediately delivers a concrete draft/next step with zero qualifying questions.
   - **Hostile / opt-out**: Immediately returns `end` and suppresses future outreach to that merchant/customer.
   - **Off-topic / busy**: Politely pivots back to Vera's scope or backs off with `action: "wait"`.

## Local Run & Test
```bash
# 1. Run unit & integration tests
.venv/bin/python -m pytest -v

# 2. Generate 30-pair submission.jsonl
.venv/bin/python generate_submission.py

# 3. Start the server (optionally set LLM_PROVIDER=gemini|openai|anthropic and LLM_API_KEY=...)
.venv/bin/uvicorn bot:app --host 0.0.0.0 --port 8080

# 4. Run magicpin's judge_simulator.py (after setting BOT_URL & LLM_API_KEY in judge_simulator.py)
.venv/bin/python judge_simulator.py
```

## Public Deployment
Deploy the `Dockerfile` to **Render**, **Railway**, **Fly.io**, or expose locally with `ngrok http 8080`, then submit the `https://<host>` base URL on `https://vera-ai.app/vera/ai-challenge`.
