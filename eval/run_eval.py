"""Score every specialist against hand-labelled answer keys (eval/*.truth.json).

Run:  uv run python eval/run_eval.py                 (all cases)
      uv run python eval/run_eval.py project_alpha   (one case)
Writes eval/results/<case>.json and prints a scorecard.
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from amber_procure.agents.bid_leveling import level_bids  # noqa: E402
from amber_procure.agents.delivery_risk import assess_delivery_risk  # noqa: E402
from amber_procure.agents.spec_compliance import check_compliance  # noqa: E402
from amber_procure.llm import LLM  # noqa: E402

SEVERITY = {"deviates": 3, "missing": 2, "unclear": 1, "complies": 0}


def _sec(s: str) -> str:
    return re.sub(r"[^0-9A-Z]", "", (s or "").upper())


def _save(t: dict, agent: str, res) -> None:
    out = ROOT / "eval" / "results"
    out.mkdir(exist_ok=True)
    (out / f"{CURRENT_CASE}.{agent}.full.json").write_text(res.model_dump_json(indent=2))


CURRENT_CASE = "case"


def p(path: str) -> str:
    return str(ROOT / path)


def eval_bids(t: dict) -> dict:
    llm = LLM()
    t0 = time.perf_counter()
    res = level_bids(p(t["scope_csv"]), [p(b) for b in t["bids"]], t.get("weeks_available"), t.get("budget"), llm=llm)
    secs = time.perf_counter() - t0
    _save(t, "bid_leveling", res)
    bids = {b["doc_id"]: b for b in res.result["bids"]}
    cells = correct = 0
    errors = []
    for doc, exp in t["expected_scope"].items():
        got = {c["scope_id"]: c["status"] for c in bids[doc]["scope"]}
        for sid, e in exp.items():
            g = got.get(sid)
            g_norm = "gap" if g in ("excluded", "not_mentioned") else g
            cells += 1
            if g_norm == e:
                correct += 1
            else:
                errors.append(f"{doc} {sid}: expected {e}, got {g}")
    base_ok = sum(bids[d]["base_price"] == v for d, v in t["expected_base"].items())
    lev_ok = sum(bids[d]["leveled_total"] == v for d, v in t["expected_leveled"].items())
    sched_ok = sum(bids[d]["meets_schedule"] == v for d, v in t["expected_meets_schedule"].items())
    q_ok = q_n = 0
    for d, kws in t.get("expected_high_risk_qualifications", {}).items():
        texts = " ".join((q["text"] + " " + " ".join(r["quote"] for r in q["refs"])).lower()
                         for q in bids[d]["qualifications"] if q["risk"] == "high")
        for kw in kws:
            q_n += 1
            q_ok += kw.lower() in texts
    rec = res.result["recommendation"]
    refs = [r for b in res.result["bids"] for c in b["scope"] for r in c["refs"]]
    return {
        "scope_status_accuracy": round(correct / cells, 3),
        "base_price_exact": f"{base_ok}/{len(t['expected_base'])}",
        "leveled_total_exact": f"{lev_ok}/{len(t['expected_leveled'])}",
        "schedule_check": f"{sched_ok}/{len(t['expected_meets_schedule'])}",
        "high_risk_qualifications_found": f"{q_ok}/{q_n}",
        "correct_award": t["expected_winner_contains"].lower() in (rec["vendor"] or "").lower(),
        "recommendation_confidence": rec["confidence"],
        "citations_verified": f"{sum(r['verified'] for r in refs)}/{len(refs)}",
        "unverified_claims_dropped": sum(f.code == "unverified_claim" for f in res.flags),
        "errors": errors,
        "seconds": round(secs, 1), "llm_calls": llm.stats.llm_calls, "cache_hits": llm.stats.cache_hits,
        "tokens_in": llm.stats.input_tokens, "tokens_out": llm.stats.output_tokens, "est_cost_usd_paid_tier": llm.stats.est_cost_usd,
    }


def eval_compliance(t: dict) -> dict:
    llm = LLM()
    t0 = time.perf_counter()
    res = check_compliance(p(t["spec"]), [p(s) for s in t["submittals"]], llm=llm)
    secs = time.perf_counter() - t0
    _save(t, "spec_compliance", res)
    worst: dict[str, str] = {}
    for i in res.result.get("items", []):
        k = _sec(i["section"])
        if k not in worst or SEVERITY[i["status"]] > SEVERITY[worst[k]]:
            worst[k] = i["status"]
    exp = t["expected_by_section"]
    found = correct = 0
    errors = []
    tp = fp = fn = 0  # for "problem" detection (anything not complies)
    for sec, e in exp.items():
        g = worst.get(_sec(sec))
        if g is None:
            errors.append(f"{sec}: not extracted (expected {e})")
            fn += e != "complies"
            continue
        found += 1
        correct += g == e
        if g != e:
            errors.append(f"{sec}: expected {e}, got {g}")
        if e != "complies" and g != "complies":
            tp += 1
        elif e == "complies" and g != "complies":
            fp += 1
        elif e != "complies" and g == "complies":
            fn += 1
    refs = [r for i in res.result.get("items", []) for r in i["spec_refs"] + i["submittal_refs"]]
    return {
        "requirement_recall": round(found / len(exp), 3),
        "status_accuracy_on_found": round(correct / found, 3) if found else 0,
        "status_accuracy_overall": round(correct / len(exp), 3),
        "problem_precision": round(tp / (tp + fp), 3) if tp + fp else None,
        "problem_recall": round(tp / (tp + fn), 3) if tp + fn else None,
        "correct_action": res.result.get("recommended_action") == t["expected_action"],
        "model_vs_code_overrides": sum(f.code == "model_code_disagreement" for f in res.flags),
        "citations_verified": f"{sum(r['verified'] for r in refs)}/{len(refs)}",
        "requirements_extracted": len(res.result.get("items", [])),
        "errors": errors,
        "seconds": round(secs, 1), "llm_calls": llm.stats.llm_calls, "cache_hits": llm.stats.cache_hits,
        "tokens_in": llm.stats.input_tokens, "tokens_out": llm.stats.output_tokens, "est_cost_usd_paid_tier": llm.stats.est_cost_usd,
    }


def eval_risk(t: dict) -> dict:
    t0 = time.perf_counter()
    res = assess_delivery_risk(p(t["schedule"]), p(t["pos"]), t["as_of"])
    items = res.result["items"]
    top3 = {i["equipment_tag"] for i in items[:3]}
    high = {i["equipment_tag"] for i in items if i["risk_level"] in ("critical", "high")}
    unl = {f.message.split("tag '")[1].split("'")[0] for f in res.flags if f.code == "unlinked_po"}
    exp_high = set(t["expected_high_or_worse"])
    return {
        "top3_match": top3 == set(t["expected_top3"]),
        "high_risk_precision": round(len(high & exp_high) / len(high), 3) if high else None,
        "high_risk_recall": round(len(high & exp_high) / len(exp_high), 3),
        "unlinked_flagged": unl == set(t["expected_unlinked"]),
        "seconds": round(time.perf_counter() - t0, 3), "llm_calls": 0,
    }


def main() -> None:
    cases = sorted((ROOT / "eval").glob("*.truth.json"))
    if len(sys.argv) > 1:
        cases = [c for c in cases if c.name.startswith(sys.argv[1])]
    out_dir = ROOT / "eval" / "results"
    out_dir.mkdir(exist_ok=True)
    llm = LLM()
    print(f"provider={llm.provider} model={llm.model}")
    for c in cases:
        t = json.loads(c.read_text())
        global CURRENT_CASE
        CURRENT_CASE = t["case"]
        results = {"case": t["case"], "provider": llm.provider, "model": llm.model}
        if "bid_leveling" in t:
            results["bid_leveling"] = eval_bids(t["bid_leveling"])
        if "spec_compliance" in t:
            results["spec_compliance"] = eval_compliance(t["spec_compliance"])
        if "delivery_risk" in t:
            results["delivery_risk"] = eval_risk(t["delivery_risk"])
        (out_dir / f"{t['case']}.json").write_text(json.dumps(results, indent=2))
        print(f"\n=== {t['case']} ===")
        for agent in ("bid_leveling", "spec_compliance", "delivery_risk"):
            if agent in results:
                print(f"[{agent}]")
                for k, v in results[agent].items():
                    if k == "errors":
                        for e in v:
                            print(f"    x {e}")
                    else:
                        print(f"  {k:34} {v}")


if __name__ == "__main__":
    main()
