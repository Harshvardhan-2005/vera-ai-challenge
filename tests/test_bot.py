"""Comprehensive tests for Vera AI Challenge bot & composer."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import bot
from composer import QUALIFYING_FORBIDDEN_IN_ACTION, compose

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "dataset"


@pytest.fixture(autouse=True)
def clean_state():
    bot.state.reset()
    yield
    bot.state.reset()


@pytest.fixture
def client():
    return TestClient(bot.app)


def _load_sample_data():
    dentists = json.loads((DATASET / "categories" / "dentists.json").read_text())
    salons = json.loads((DATASET / "categories" / "salons.json").read_text())
    merchants = json.loads((DATASET / "merchants_seed.json").read_text())["merchants"]
    customers = json.loads((DATASET / "customers_seed.json").read_text())["customers"]
    triggers = json.loads((DATASET / "triggers_seed.json").read_text())["triggers"]
    return {
        "categories": {"dentists": dentists, "salons": salons},
        "merchants": {m["merchant_id"]: m for m in merchants},
        "customers": {c["customer_id"]: c for c in customers},
        "triggers": {t["id"]: t for t in triggers},
    }


def test_healthz_and_metadata(client: TestClient):
    r = client.get("/v1/healthz")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert set(data["contexts_loaded"].keys()) == {"category", "merchant", "customer", "trigger"}

    m = client.get("/v1/metadata")
    assert m.status_code == 200
    meta = m.json()
    assert "team_name" in meta and "version" in meta


def test_context_idempotency_and_versioning(client: TestClient):
    payload = {"slug": "dentists", "voice": {"tone": "peer_clinical"}}
    r1 = client.post("/v1/context", json={"scope": "category", "context_id": "dentists", "version": 2, "payload": payload})
    assert r1.status_code == 200
    assert r1.json()["accepted"] is True

    # Same version -> idempotent no-op
    r2 = client.post("/v1/context", json={"scope": "category", "context_id": "dentists", "version": 2, "payload": payload})
    assert r2.status_code == 200
    assert r2.json()["accepted"] is True

    # Stale version -> 409
    r3 = client.post("/v1/context", json={"scope": "category", "context_id": "dentists", "version": 1, "payload": payload})
    assert r3.status_code == 409
    assert r3.json()["reason"] == "stale_version"

    # Invalid scope -> 400
    r4 = client.post("/v1/context", json={"scope": "invalid", "context_id": "x", "version": 1, "payload": {}})
    assert r4.status_code == 400


def test_tick_merchant_and_customer_composition(client: TestClient):
    data = _load_sample_data()
    client.post("/v1/context", json={"scope": "category", "context_id": "dentists", "version": 1, "payload": data["categories"]["dentists"]})
    m1 = data["merchants"]["m_001_drmeera_dentist_delhi"]
    c1 = data["customers"]["c_001_priya_for_m001"]
    t_res = data["triggers"]["trg_001_research_digest_dentists"]
    t_rec = data["triggers"]["trg_003_recall_due_priya"]

    client.post("/v1/context", json={"scope": "merchant", "context_id": m1["merchant_id"], "version": 1, "payload": m1})
    client.post("/v1/context", json={"scope": "customer", "context_id": c1["customer_id"], "version": 1, "payload": c1})
    client.post("/v1/context", json={"scope": "trigger", "context_id": t_res["id"], "version": 1, "payload": t_res})
    client.post("/v1/context", json={"scope": "trigger", "context_id": t_rec["id"], "version": 1, "payload": t_rec})

    # Tick with research digest
    r = client.post("/v1/tick", json={"now": "2026-04-26T10:30:00Z", "available_triggers": [t_res["id"]]})
    assert r.status_code == 200
    actions = r.json()["actions"]
    assert len(actions) == 1
    act = actions[0]
    assert act["send_as"] == "vera"
    assert "JIDA" in act["body"] or "fluoride" in act["body"].lower()
    assert "Dr. Meera" in act["body"]

    # Re-ticking same trigger is suppressed
    r_dup = client.post("/v1/tick", json={"now": "2026-04-26T10:35:00Z", "available_triggers": [t_res["id"]]})
    assert r_dup.json()["actions"] == []

    # Tick with customer recall_due
    r_cust = client.post("/v1/tick", json={"now": "2026-04-26T10:35:00Z", "available_triggers": [t_rec["id"]]})
    c_actions = r_cust.json()["actions"]
    assert len(c_actions) == 1
    assert c_actions[0]["send_as"] == "merchant_on_behalf"
    assert "Priya" in c_actions[0]["body"]


def test_auto_reply_detection_across_conversations(client: TestClient):
    auto_msg = "Thank you for contacting us! Our team will respond shortly."
    # Mimic judge_simulator.py which sends conv_auto_1, conv_auto_2, ...
    r1 = client.post("/v1/reply", json={"conversation_id": "conv_auto_1", "merchant_id": "m_001", "from_role": "merchant", "message": auto_msg, "turn_number": 2})
    assert r1.status_code == 200
    assert r1.json()["action"] == "send"

    r2 = client.post("/v1/reply", json={"conversation_id": "conv_auto_2", "merchant_id": "m_001", "from_role": "merchant", "message": auto_msg, "turn_number": 3})
    assert r2.status_code == 200
    assert r2.json()["action"] == "end"


def test_intent_transition_switches_to_action_mode(client: TestClient):
    r = client.post("/v1/reply", json={
        "conversation_id": "conv_intent_1",
        "merchant_id": "m_001",
        "from_role": "merchant",
        "message": "Ok lets do it. Whats next?",
        "turn_number": 2,
    })
    assert r.status_code == 200
    data = r.json()
    assert data["action"] == "send"
    body_low = data["body"].lower()
    assert any(w in body_low for w in ["done", "sending", "draft", "here", "confirm", "proceed", "next"])
    assert not any(w in body_low for w in QUALIFYING_FORBIDDEN_IN_ACTION)


def test_hostile_and_offtopic_handling(client: TestClient):
    r_hostile = client.post("/v1/reply", json={
        "conversation_id": "conv_hostile",
        "merchant_id": "m_002",
        "from_role": "merchant",
        "message": "Stop messaging me. This is useless spam.",
        "turn_number": 2,
    })
    assert r_hostile.status_code == 200
    assert r_hostile.json()["action"] == "end"

    r_offtopic = client.post("/v1/reply", json={
        "conversation_id": "conv_offtopic",
        "merchant_id": "m_003",
        "from_role": "merchant",
        "message": "Can you also help me file my GST?",
        "turn_number": 2,
    })
    assert r_offtopic.status_code == 200
    assert r_offtopic.json()["action"] == "send"
    assert "vera" in r_offtopic.json()["body"].lower() or "google" in r_offtopic.json()["body"].lower()


def test_direct_compose_function():
    data = _load_sample_data()
    res = compose(
        data["categories"]["dentists"],
        data["merchants"]["m_001_drmeera_dentist_delhi"],
        data["triggers"]["trg_001_research_digest_dentists"],
        None,
    )
    assert set(["body", "cta", "send_as", "suppression_key", "rationale"]).issubset(res.keys())
    assert res["send_as"] == "vera"
    assert len(res["body"]) > 20
