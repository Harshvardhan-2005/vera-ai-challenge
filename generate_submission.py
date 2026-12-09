"""Generate submission.jsonl for the 30 canonical test pairs in expanded/test_pairs.json."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from composer import compose_async

ROOT = Path(__file__).resolve().parent
EXPANDED = ROOT / "expanded"
OUT = ROOT / "submission.jsonl"


async def main() -> None:
    pairs = json.loads((EXPANDED / "test_pairs.json").read_text())["pairs"]

    categories = {
        p.stem: json.loads(p.read_text())
        for p in (EXPANDED / "categories").glob("*.json")
    }
    merchants = {
        p.stem: json.loads(p.read_text())
        for p in (EXPANDED / "merchants").glob("*.json")
    }
    customers = {
        p.stem: json.loads(p.read_text())
        for p in (EXPANDED / "customers").glob("*.json")
    }
    triggers = {
        p.stem: json.loads(p.read_text())
        for p in (EXPANDED / "triggers").glob("*.json")
    }

    lines: list[str] = []
    for pair in pairs:
        tid = pair["trigger_id"]
        mid = pair["merchant_id"]
        cid = pair.get("customer_id")

        trigger = triggers[tid]
        merchant = merchants[mid]
        category = categories[merchant["category_slug"]]
        customer = customers[cid] if cid else None

        res = await compose_async(category, merchant, trigger, customer)
        record = {
            "test_id": pair["test_id"],
            "body": res["body"],
            "cta": res["cta"],
            "send_as": res["send_as"],
            "suppression_key": res["suppression_key"],
            "rationale": res["rationale"],
        }
        lines.append(json.dumps(record, ensure_ascii=False))

    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {len(lines)} lines to {OUT}")


if __name__ == "__main__":
    asyncio.run(main())
