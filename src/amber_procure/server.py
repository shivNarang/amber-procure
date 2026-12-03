"""Amber Procure MCP server: a suite of procurement specialists Amber can call.

Run:  uv run amber-procure            (stdio, for Claude Desktop / Claude Code / any MCP client)
      uv run amber-procure --http     (streamable HTTP on :8765/mcp)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Optional

from mcp.server.mcpserver import MCPServer

from .agents.bid_leveling import level_bids as _level_bids
from .agents.delivery_risk import assess_delivery_risk as _assess
from .agents.spec_compliance import check_compliance as _check
from .llm import LLM, ROOT
from .schemas import SCHEMA_VERSION, AgentResult

RUNS = ROOT / "runs"

mcp = MCPServer(
    name="amber-procure",
    title="Amber Procure - procurement specialist agents",
    version="0.1.0",
    instructions=(
        "Specialist agents for construction procurement. Every result is an AgentResult envelope with "
        "source citations (doc, page/line or row, verbatim quote verified by code), a confidence score and "
        "needs_human_review. Never act on a result with needs_human_review=true without a person's sign-off. "
        "Typical chain: level_bids -> check_submittal_compliance (for the recommended vendor) -> assess_delivery_risk."
    ),
)


def _resolve(p: str) -> str:
    path = Path(p).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    return str(path)


def _log(tool: str, args: dict[str, Any], res: Optional[AgentResult], err: Optional[str], ms: int) -> dict[str, Any]:
    RUNS.mkdir(exist_ok=True)
    entry = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "tool": tool, "args": args, "ms": ms,
             "run_id": res.run_id if res else None, "ok": err is None, "error": err}
    with (RUNS / "log.jsonl").open("a") as f:
        f.write(json.dumps(entry) + "\n")
    if res:
        (RUNS / f"{res.run_id}.json").write_text(res.model_dump_json(indent=2))
    return entry


def _run(tool: str, args: dict[str, Any], fn) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        res: AgentResult = fn()
    except Exception as e:  # report errors as structured output, never crash the host agent
        ms = int((time.perf_counter() - t0) * 1000)
        _log(tool, args, None, f"{type(e).__name__}: {e}", ms)
        return {"schema_version": SCHEMA_VERSION, "agent": tool, "error": f"{type(e).__name__}: {e}",
                "needs_human_review": True, "confidence": 0.0}
    ms = int((time.perf_counter() - t0) * 1000)
    if res.stats:
        res.stats.latency_ms = ms
    _log(tool, args, res, None, ms)
    return res.model_dump()


@mcp.tool(title="Level vendor bids")
def level_bids(scope_csv: str, bid_files: list[str], weeks_available: Optional[float] = None,
               budget_usd: Optional[float] = None) -> dict[str, Any]:
    """Level competing bids for one package onto a common scope and recommend an award.

    scope_csv: CSV with columns scope_id, description[, notes] - the common scope basis.
    bid_files: bid documents (.pdf, .md, .txt), one per vendor.
    weeks_available: weeks from award until the equipment must ship/arrive; bids that can't make it are not recommended.
    budget_usd: optional budget to check the recommended award against.
    Returns leveled totals (gaps priced with the bidder's adder or a cited plug from other bids), a scope
    matrix, qualifications/exclusions with quotes, an award recommendation with reasons and confidence.
    """
    args = {"scope_csv": scope_csv, "bid_files": bid_files, "weeks_available": weeks_available, "budget_usd": budget_usd}
    return _run("level_bids", args, lambda: _level_bids(_resolve(scope_csv), [_resolve(b) for b in bid_files],
                                                         weeks_available, budget_usd))


@mcp.tool(title="Check submittal against spec")
def check_submittal_compliance(spec_file: str, submittal_files: list[str]) -> dict[str, Any]:
    """Check a supplier submittal (product data / cut sheets / drawings) line by line against a spec section.

    Returns each requirement as complies / deviates / missing / unclear, citing the spec paragraph AND the
    submittal page/line, with code-verified numeric comparisons (unit-aware), draft reviewer comments and a
    recommended submittal action (Approved / Approved as Noted / Revise and Resubmit).
    """
    args = {"spec_file": spec_file, "submittal_files": submittal_files}
    return _run("check_submittal_compliance", args,
                lambda: _check(_resolve(spec_file), [_resolve(s) for s in submittal_files]))


@mcp.tool(title="Rank schedule & delivery risk")
def assess_delivery_risk(schedule_csv: str, purchase_orders_csv: str, as_of: Optional[str] = None,
                         receiving_buffer_days: int = 7) -> dict[str, Any]:
    """Find the equipment deliveries that will really hold up the project, ranked, with actions.

    schedule_csv columns: activity_id, activity_name, equipment_tag, start_date, finish_date, total_float_days, critical
    purchase_orders_csv columns: po_number, equipment_tag, item_description, vendor, order_date, submittal_status,
      submittal_approved_date, quoted_lead_time_weeks, promised_ship_date, transit_days, last_vendor_update, po_status
    as_of: YYYY-MM-DD (default today). Deterministic; no LLM needed; every item cites its PO and schedule rows.
    """
    args = {"schedule_csv": schedule_csv, "purchase_orders_csv": purchase_orders_csv, "as_of": as_of}
    return _run("assess_delivery_risk", args,
                lambda: _assess(_resolve(schedule_csv), _resolve(purchase_orders_csv), as_of, receiving_buffer_days))


@mcp.tool(title="Describe suite and data formats")
def describe_suite() -> dict[str, Any]:
    """What each specialist does, its inputs/outputs, the model it uses and typical cost/latency."""
    llm = LLM()
    return {
        "schema_version": SCHEMA_VERSION,
        "llm": {"provider": llm.provider, "model": llm.model},
        "specialists": {
            "level_bids": {"uses_llm": True, "llm_calls": "1 per bid", "typical_latency_s": "10-30 per bid (gemini flash)"},
            "check_submittal_compliance": {"uses_llm": True, "llm_calls": "1 per 14k chars of spec + 1 per 25 requirements"},
            "assess_delivery_risk": {"uses_llm": False, "typical_latency_s": "<1", "cost_usd": 0},
        },
        "handoffs": [
            "level_bids.result.recommendation.vendor -> pick that vendor's submittal -> check_submittal_compliance",
            "check_submittal_compliance.result.recommended_action == 'Revise and Resubmit' -> set PO submittal_status "
            "to 'rejected' -> assess_delivery_risk shows the schedule impact",
        ],
        "envelope_fields": list(AgentResult.model_fields.keys()),
    }


def main() -> None:
    if "--http" in sys.argv:
        mcp.run("streamable-http", host="127.0.0.1", port=8765)
    else:
        mcp.run()


if __name__ == "__main__":
    main()
