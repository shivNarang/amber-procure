"""Offline tests: scripted LLM answers (including deliberate hallucinations) to prove the
code-side verification, leveling math and unit checks behave correctly. No API key needed.

Run: uv run python -m pytest -q   (or: uv run python tests/test_offline.py)
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from amber_procure.agents.bid_leveling import level_bids  # noqa: E402
from amber_procure.agents.delivery_risk import assess_delivery_risk  # noqa: E402
from amber_procure.agents.spec_compliance import check_compliance  # noqa: E402
from amber_procure.docs import load_document  # noqa: E402
from amber_procure.schemas import RunStats  # noqa: E402
from amber_procure.units import compare  # noqa: E402

D = ROOT / "data" / "project_alpha"


class FakeLLM:
    def __init__(self, router):
        self.router = router
        self.stats = RunStats(provider="fake", model="scripted")

    def json(self, system, user, **_):
        self.stats.llm_calls += 1
        return self.router(system, user)


def _scope(**kw):
    return [{"scope_id": k, **v} for k, v in kw.items()]


BIDS = {
    "bid_northwind_power.md": {
        "vendor_name": "Northwind Power Systems", "vendor_name_quote": "NORTHWIND POWER SYSTEMS",
        "base_price": 1642000, "base_price_quote": "Total Base Bid (Items 1-5): $1,642,000",
        "valid_until": "30 days", "valid_until_quote": "This proposal is valid for 30 days.",
        "lead_time_weeks_min": 30, "lead_time_weeks_max": 34, "lead_time_quote": "Lead time: 30 to 34 weeks after approved submittals.",
        "scope": _scope(
            S01={"status": "included", "price": None, "quote": "SWGR-1A switchboard lineup, 4000 A tin-plated copper bus"},
            S02={"status": "included", "price": None, "quote": "SWGR-1B switchboard lineup, identical to SWGR-1A"},
            S03={"status": "included", "price": 96000, "quote": "Power metering package (24 meters), Modbus TCP gateway | $96,000"},
            S04={"status": "included", "price": None, "quote": "draw-out LSIG mains with ERMS"},
            S05={"status": "excluded", "price": None, "quote": "Factory witness testing is excluded"},
            S06={"status": "included", "price": None, "quote": "FOB jobsite, freight included"},
            S07={"status": "optional_adder", "price": 38500, "quote": "including NETA acceptance testing support: add $38,500"},
            S08={"status": "included", "price": 11200, "quote": "Spare breakers, one per frame size | $11,200"},
            S09={"status": "included", "price": None, "quote": "Owner training, 8 hours on site | Included"},
            S10={"status": "optional_adder", "price": 46000, "quote": "Extended warranty to 5 years parts and labor: add $46,000"},
        ),
        "qualifications": [
            {"text": "Copper/steel price escalation", "quote": "Copper and steel prices are subject to escalation", "category": "price_escalation", "risk": "high"},
            # deliberate hallucination: not in the bid -> must be dropped
            {"text": "Price includes 10% contingency", "quote": "All prices include a 10% contingency allowance", "category": "commercial", "risk": "low"},
        ],
    },
    "bid_ridgeline_electric.md": {
        "vendor_name": "Ridgeline Electric Supply", "vendor_name_quote": "RIDGELINE ELECTRIC SUPPLY PVT LTD",
        "base_price": 1585000, "base_price_quote": "TOTAL QUOTED PRICE ........................................ $1,585,000",
        "lead_time_weeks_min": 44, "lead_time_weeks_max": 48, "lead_time_quote": "Delivery: 44-48 weeks from receipt of approved drawings.",
        "scope": _scope(
            S01={"status": "included", "price": 781000, "quote": "Switchboard SWGR-1A ...................................... $781,000"},
            S02={"status": "included", "price": 781000, "quote": "Switchboard SWGR-1B ...................................... $781,000"},
            S03={"status": "excluded", "price": None, "quote": "Metering and power monitoring (by EPMS contractor)"},
            S04={"status": "included", "price": None, "quote": "arc energy reducing maintenance switches"},
            S05={"status": "included", "price": 18000, "quote": "Witnessed factory acceptance test (2 days) ............... $18,000"},
            S06={"status": "excluded", "price": None, "quote": "Freight and unloading by buyer."},
            S07={"status": "not_mentioned"},
            S08={"status": "excluded", "price": None, "quote": "Spare parts"},
            S09={"status": "included", "price": 5000, "quote": "Owner training (one day, 8 hours) ......................... $5,000"},
            # deliberate hallucination: wrong price inside a real-looking quote -> must become unverified
            S10={"status": "optional_adder", "price": 30000, "quote": "Warranty: 12 months from commissioning."},
        ),
        "qualifications": [],
    },
    "bid_crestpoint_switchgear.md": {
        "vendor_name": "Crestpoint Switchgear Co.", "vendor_name_quote": "CRESTPOINT SWITCHGEAR CO.",
        "base_price": 1689000, "base_price_quote": "BASE PRICE: $1,689,000 (USD)",
        "lead_time_weeks_min": 34, "lead_time_weeks_max": 36, "lead_time_quote": "Shipment 34-36 weeks after approval.",
        "scope": _scope(
            S01={"status": "included", "price": None, "quote": "Switchboards SWGR-1A and SWGR-1B, 4000 A, 480Y/277 V, 100 kA"},
            S02={"status": "included", "price": None, "quote": "Switchboards SWGR-1A and SWGR-1B, 4000 A, 480Y/277 V, 100 kA"},
            S03={"status": "included", "price": 88000, "quote": "Modbus TCP, priced at $88,000 within base"},
            S04={"status": "included", "price": None, "quote": "ERMS on all mains"},
            S05={"status": "included", "price": None, "quote": "Witnessed factory acceptance test at our Vadodara plant"},
            S06={"status": "included", "price": 14500, "quote": "Freight to jobsite, priced at $14,500 within base"},
            S07={"status": "included", "price": 41000, "quote": "NETA acceptance testing support, priced at $41,000 within base"},
            S08={"status": "optional_adder", "price": 12800, "quote": "Spare parts kit (one spare breaker per frame size): add $12,800"},
            S09={"status": "included", "price": None, "quote": "Owner training: 8 hours on site"},
            S10={"status": "included", "price": None, "quote": "Warranty: 5 years parts and labor"},
        ),
        "qualifications": [
            {"text": "Delay liability capped at 0.5%; no LDs", "quote": "liquidated damages are excluded", "category": "legal", "risk": "high"},
        ],
    },
}


def bid_router(system, user):
    for name, ext in BIDS.items():
        if f'"{name}"' in user:
            return ext
    raise AssertionError("unknown bid")


def test_bid_leveling_math_and_verification():
    res = level_bids(str(D / "scope_switchgear.csv"), [str(D / "bids" / n) for n in BIDS], weeks_available=40,
                     budget=1_750_000, llm=FakeLLM(bid_router))
    bids = {b["vendor"]: b for b in res.result["bids"]}
    assert bids["Northwind Power Systems"]["leveled_total"] == 1_744_500
    # Ridgeline S10 hallucinated price 30000 -> unverified -> plugged with Northwind's $46,000 adder
    rl = bids["Ridgeline Electric Supply"]
    s10 = next(c for c in rl["scope"] if c["scope_id"] == "S10")
    assert s10["status"] == "unverified" and s10["adjustment"] == 46000
    assert rl["leveled_total"] == 1_585_000 + 92_000 + 14_500 + 39_750 + 12_000 + 46_000
    assert rl["meets_schedule"] is False
    assert bids["Crestpoint Switchgear Co."]["leveled_total"] == 1_701_800
    rec = res.result["recommendation"]
    assert rec["vendor"] == "Crestpoint Switchgear Co." and rec["runner_up"] == "Northwind Power Systems"
    # hallucinated qualification must be dropped, the real one kept
    nq = [q["text"] for q in bids["Northwind Power Systems"]["qualifications"]]
    assert nq == ["Copper/steel price escalation"]
    assert any(f.code == "unverified_claim" for f in res.flags)
    # every kept ref is verified
    for b in res.result["bids"]:
        for c in b["scope"]:
            if c["status"] in ("included", "excluded", "optional_adder"):
                assert all(r["verified"] for r in c["refs"])


REQS = {"requirements": [
    {"section": "2.2.C", "parameter": "Short-circuit current rating", "text": "Fully rated >= 100 kA", "quote": "not less than 100 kA RMS symmetrical at 480 V", "operator": ">=", "value": 100, "unit": "kA", "criticality": "critical"},
    {"section": "2.3.A", "parameter": "Bus material", "text": "Tin-plated copper", "quote": "Phase and neutral bus material: tin-plated copper.", "operator": "present", "criticality": "major"},
    {"section": "2.6.B", "parameter": "Overall height", "text": "<= 90 in", "quote": "Overall height shall not exceed 90 inches", "operator": "<=", "value": 90, "unit": "in", "criticality": "major"},
    {"section": "1.7.A", "parameter": "Warranty", "text": "5 years", "quote": "Manufacturer's warranty: 5 years parts and labor", "operator": ">=", "value": 5, "unit": "years", "criticality": "major"},
    {"section": "2.8.A", "parameter": "Seismic certification", "text": "IBC 2021 Ip 1.5", "quote": "seismically certified to IBC 2021 with an importance factor Ip of 1.5", "operator": "present", "criticality": "critical"},
    {"section": "2.9.Z", "parameter": "Invented requirement", "text": "IP54", "quote": "Enclosure shall be IP54 rated", "operator": "present", "criticality": "minor"},
]}

CHECKS = {"results": [
    # model WRONGLY says complies; code must override (65 < 100)
    {"req_id": "R01", "status": "complies", "submittal_doc_id": "crestpoint_swgr_product_data.md", "submittal_quote": "65 kA RMS symmetrical at 480 V (fully rated)", "submitted_value": 65, "submitted_unit": "kA", "explanation": "fully rated"},
    {"req_id": "R02", "status": "deviates", "submittal_doc_id": "crestpoint_swgr_product_data.md", "submittal_quote": "tin-plated aluminum is offered in lieu of tin-plated copper", "explanation": "aluminum"},
    # model says complies on 2311 mm; code converts: 90.98 in > 90 in -> deviates
    {"req_id": "R03", "status": "complies", "submittal_doc_id": "crestpoint_swgr_product_data.md", "submittal_quote": "Overall height ............................ 2311 mm", "submitted_value": 2311, "submitted_unit": "mm", "explanation": "fits"},
    {"req_id": "R04", "status": "complies", "submittal_doc_id": "crestpoint_swgr_product_data.md", "submittal_quote": "60 months parts and labor from substantial completion", "submitted_value": 60, "submitted_unit": "months", "explanation": "60 months = 5 years"},
    # model invents evidence -> must become unclear
    {"req_id": "R05", "status": "complies", "submittal_doc_id": "crestpoint_swgr_product_data.md", "submittal_quote": "Seismic certificate IBC 2021 Ip=1.5 attached", "explanation": "certified"},
]}


def compliance_router(system, user):
    return REQS if "Extract every requirement" in system else CHECKS


def test_compliance_code_overrides_and_verification():
    res = check_compliance(str(D / "spec_26_24_13_switchboards.md"),
                           [str(D / "submittals" / "crestpoint_swgr_product_data.md")], llm=FakeLLM(compliance_router))
    items = {i["parameter"]: i for i in res.result["items"]}
    assert "Invented requirement" not in items  # unverifiable spec quote dropped
    assert items["Short-circuit current rating"]["status"] == "deviates"
    assert items["Overall height"]["status"] == "deviates"
    assert items["Warranty"]["status"] == "complies"
    assert items["Seismic certification"]["status"] == "unclear"
    assert items["Bus material"]["status"] == "deviates"
    assert res.result["recommended_action"] == "Revise and Resubmit"
    assert sum(f.code == "model_code_disagreement" for f in res.flags) == 2
    assert items["Short-circuit current rating"]["spec_refs"][0]["locator"].startswith("line")


def test_delivery_risk_ranking():
    res = assess_delivery_risk(str(D / "schedule.csv"), str(D / "purchase_orders.csv"), "2026-12-03")
    order = [i["equipment_tag"] for i in res.result["items"]]
    assert set(order[:3]) == {"UPS-1A", "CH-1", "TX-1"}
    assert "CRAH-1" not in order  # delivered
    facp = next(i for i in res.result["items"] if i["equipment_tag"] == "FACP-1")
    assert facp["need_on_site"] is None and any(f.code == "unlinked_po" for f in res.flags)


def test_units_and_locate():
    assert compare(">=", 100, "kA", 65000, "A")[0] is False
    assert compare("<=", 90, "in", 2311, "mm")[0] is False
    assert compare("<=", 0.2, None, 0.5, None)[0] is False
    doc = load_document(D / "purchase_orders.csv")
    ref = doc.locate("PO-1005,ATS-1")
    assert ref and ref.row == 5


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)


def test_section_numbers_from_spec_position():
    from amber_procure.agents.spec_compliance import section_of
    spec = load_document(D / "spec_26_24_13_switchboards.md")
    assert section_of(spec, spec.locate("not less than 100 kA RMS symmetrical")) == "2.2.C"
    assert section_of(spec, spec.locate("Manufacturer's warranty: 5 years")) == "1.7.A"
    assert section_of(spec, spec.locate("importance factor Ip of 1.5")) == "2.8.A"


def test_criticality_and_submittal_list_filter():
    from amber_procure.agents.spec_compliance import _criticality, article_title
    assert _criticality("major", "Short-circuit current rating", "100 kA") == "critical"
    assert _criticality("minor", "Finish", "ANSI 61 gray") == "minor"
    spec = load_document(D / "spec_26_24_13_switchboards.md")
    assert "SUBMITTALS" in article_title(spec, spec.locate("Shop drawings: front elevations"))
    assert article_title(spec, spec.locate("not less than 100 kA")).startswith("2.2")
