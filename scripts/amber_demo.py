"""Mock 'Amber' orchestrator: connects to the Amber Procure MCP server exactly like an
outside agent would (stdio), and chains the specialists for one package:

  1. level_bids                  -> who should we award the 480 V switchgear to?
  2. check_submittal_compliance  -> does the winner's submittal actually meet the spec?
  3. assess_delivery_risk        -> what does the submittal outcome do to the schedule?
                                    (run twice: if the submittal were approved vs. as reviewed)

Run:  uv run python scripts/amber_demo.py            (needs GEMINI_API_KEY, or AMBER_LLM_PROVIDER=replay)
"""

from __future__ import annotations

import asyncio
import csv
import json
import os
import sys
from pathlib import Path

from mcp import Client
from mcp.client.stdio import StdioServerParameters

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "project_alpha"
AS_OF = "2026-12-03"
B, R, Y, G, DIM, X = "\033[1m", "\033[31m", "\033[33m", "\033[32m", "\033[2m", "\033[0m"


def h(title: str) -> None:
    print(f"\n{B}{'=' * 78}\n{title}\n{'=' * 78}{X}")


async def call(client: Client, tool: str, args: dict) -> dict:
    print(f"{DIM}Amber -> {tool}({json.dumps(args)[:150]}...){X}")
    res = await client.call_tool(tool, args)
    data = res.structured_content
    if data is None:
        data = json.loads(res.content[0].text)
    data = data.get("result", data) if "schema_version" not in data else data
    if data.get("error"):
        print(f"{R}ERROR: {data['error']}{X}")
        sys.exit(1)
    st = data.get("stats") or {}
    print(f"{DIM}   run_id={data['run_id']} confidence={data['confidence']} needs_human_review={data['needs_human_review']} "
          f"llm_calls={st.get('llm_calls', 0)} cache_hits={st.get('cache_hits', 0)} latency={st.get('latency_ms', 0)}ms "
          f"cost~${st.get('est_cost_usd', 0)}{X}")
    return data


def show_bids(r: dict) -> None:
    res = r["result"]
    print(f"\n{'Vendor':30} {'Base':>13} {'Leveled':>13}  {'Lead (wk)':10} Complete")
    for b in res["bids"]:
        lt = f"{b['lead_time_weeks_min'] or '?'}-{b['lead_time_weeks_max'] or '?'}"
        late = f" {R}(too slow){X}" if b["meets_schedule"] is False else ""
        print(f"{b['vendor'][:30]:30} {b['base_price'] or 0:>13,.0f} {b['leveled_total'] or 0:>13,.0f}  {lt:10} {b['leveling_complete']}{late}")
    print(f"\n{B}Scope gaps leveled:{X}")
    for b in res["bids"]:
        for c in b["scope"]:
            if c["status"] != "included":
                q = next((rf for rf in c["refs"] if rf["doc_id"] == b["doc_id"]), None)
                cite = f'  {DIM}[{q["doc_id"]} {q["locator"]}]{X}' if q else ""
                basis = c["adjustment_basis"]
                if basis.startswith("PLUG"):
                    n = basis.split("median of ")[1].split(" ")[0]
                    basis = f"plug: median of {n} other bid price{'s' if n != '1' else ''}"
                elif basis.startswith("UNKNOWN"):
                    basis = "UNKNOWN: needs a price from the bidder"
                print(f"  {b['vendor'][:22]:22} {c['scope_id']} {c['status']:15} +{c['adjustment'] or 0:>9,.0f}  {basis:34}{cite}")
    rec = res["recommendation"]
    print(f"\n{G}{B}Recommend: {rec['vendor']}  ({rec['leveled_total']:,.0f} leveled, confidence {rec['confidence']}){X}")
    for reason in rec["reasons"]:
        print(f"  - {reason}")
    for f in r["flags"]:
        print(f"  {Y}! {f['code']}: {f['message']}{X}")


def show_compliance(r: dict) -> None:
    res = r["result"]
    colors = {"complies": G, "deviates": R, "missing": Y, "unclear": Y}
    for i in res["items"]:
        if i["status"] == "complies":
            continue
        s = (i["submittal_refs"] or [{}])[0]
        sp = (i["spec_refs"] or [{}])[0]
        print(f"  {colors[i['status']]}{i['status'].upper():9}{X} [{i['criticality']}] {i['section']} {i['parameter']}: "
              f"submitted {i['submitted_value'] or '-'}")
        print(f"     {DIM}spec {sp.get('doc_id')} {sp.get('locator')} | submittal {s.get('doc_id', '-')} {s.get('locator', '-')}"
              f"{' | ' + i['numeric_check'] if i['numeric_check'] else ''}{X}")
    sm = res["summary"]
    print(f"\n  checked {sm['requirements_checked']}: {G}{sm['complies']} comply{X}, {R}{sm['deviates']} deviate{X}, "
          f"{Y}{sm['missing']} missing, {sm['unclear']} unclear{X}")
    print(f"  {B}Recommended action: {res['recommended_action']}{X}")


def show_risk(r: dict, only: str | None = None) -> None:
    for i in r["result"]["items"]:
        if only and i["equipment_tag"] != only:
            continue
        c = {"critical": R, "high": Y, "medium": Y, "low": G}[i["risk_level"]]
        rng = " to ".join(i["arrival_range"]) if i["arrival_range"] else "unknown"
        print(f"  #{i['rank']} {c}{i['risk_level'].upper():8}{X} {i['equipment_tag']:8} need {i['need_on_site'] or '?':10} "
              f"arrive {rng:24} slack {i['slack_days'] if i['slack_days'] is not None else '?':>4}d  conf {i['confidence']}")
        print(f"     {DIM}{i['drivers'][0] if i['drivers'] else ''} -> {i['recommended_actions'][0]}{X}")


def write_po_with_switchgear(vendor: str, lead_weeks: float, submittal_status: str, name: str) -> str:
    src = (D / "purchase_orders.csv").read_text().splitlines()
    rows = list(csv.DictReader(src))
    rows.append({
        "po_number": "PO-1010 (pending award)", "equipment_tag": "SWGR-1A", "item_description": "480 V switchboards SWGR-1A/1B",
        "vendor": vendor, "order_date": AS_OF, "submittal_status": submittal_status, "submittal_approved_date": "",
        "quoted_lead_time_weeks": f"{lead_weeks:g}", "promised_ship_date": "", "transit_days": "7",
        "last_vendor_update": AS_OF, "po_status": "award pending",
    })
    out = ROOT / "runs" / name
    out.parent.mkdir(exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return str(out.relative_to(ROOT))


async def main() -> None:
    server = StdioServerParameters(command=sys.executable, args=["-m", "amber_procure.server"], cwd=str(ROOT),
                                   env={k: v for k, v in os.environ.items() if k.startswith(("AMBER_", "GEMINI", "GOOGLE", "OLLAMA", "OPENAI"))})
    async with Client(server, read_timeout_seconds=900) as client:
        tools = await client.list_tools()
        h("Amber connected to MCP server 'amber-procure'")
        for t in tools.tools:
            print(f"  tool: {t.name:28} {(t.description or '').splitlines()[0][:70]}")

        h("JOB: Award the 480 V switchgear package for Project Alpha (40 weeks available, budget $1.75M)")
        bids = await call(client, "level_bids", {
            "scope_csv": "data/project_alpha/scope_switchgear.csv",
            "bid_files": [f"data/project_alpha/bids/{p.name}" for p in sorted((D / "bids").iterdir())],
            "weeks_available": 40, "budget_usd": 1_750_000})
        show_bids(bids)
        rec = bids["result"]["recommendation"]
        winner = next(b for b in bids["result"]["bids"] if b["vendor"] == rec["vendor"])

        h(f"HAND-OFF: check {rec['vendor']}'s submittal against spec 26 24 13")
        comp = await call(client, "check_submittal_compliance", {
            "spec_file": "data/project_alpha/spec_26_24_13_switchboards.md",
            "submittal_files": ["data/project_alpha/submittals/crestpoint_swgr_product_data.md"]})
        show_compliance(comp)

        h("PORTFOLIO: delivery risk across all open POs today")
        base = await call(client, "assess_delivery_risk", {"schedule_csv": "data/project_alpha/schedule.csv",
                                                           "purchase_orders_csv": "data/project_alpha/purchase_orders.csv",
                                                           "as_of": AS_OF})
        show_risk(base)

        h("HAND-OFF: what the submittal result does to the switchgear delivery")
        lead = winner["lead_time_weeks_max"] or 36
        ok_csv = write_po_with_switchgear(rec["vendor"], lead, "pending", "po_if_approved.csv")
        status = "rejected" if comp["result"]["recommended_action"] == "Revise and Resubmit" else "pending"
        rr_csv = write_po_with_switchgear(rec["vendor"], lead, status, "po_as_reviewed.csv")
        for label, path in (("If the submittal is approved on first review", ok_csv),
                            (f"As reviewed ({comp['result']['recommended_action']})", rr_csv)):
            r = await call(client, "assess_delivery_risk", {"schedule_csv": "data/project_alpha/schedule.csv",
                                                            "purchase_orders_csv": path, "as_of": AS_OF})
            print(f"  {B}{label}:{X}")
            show_risk(r, only="SWGR-1A")

        h("FOR THE PROJECT MANAGER (needs sign-off)")
        for r in (bids, comp, base):
            for reason in r["review_reasons"]:
                print(f"  - [{r['agent']}] {reason}")
        from amber_procure.report import render

        out = ROOT / "runs" / "report.html"
        out.write_text(render([bids, comp, base], "Project Alpha · 480 V switchgear package review"))
        print(f"\n{DIM}Every call is logged in runs/log.jsonl; full JSON results in runs/<run_id>.json{X}")
        print(f"{B}Report for the project manager: {out.relative_to(ROOT)}{X}")


if __name__ == "__main__":
    asyncio.run(main())
