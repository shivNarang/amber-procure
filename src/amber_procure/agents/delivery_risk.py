"""Schedule & Delivery Risk specialist (deterministic, works fully offline).

Links each PO line to the schedule activity that needs it (by equipment tag), projects
an arrival RANGE (not a single guess) from the best evidence available, compares it to
the need-on-site date and the activity's float, and ranks what will really hold the job up.

Evidence ladder for arrival, best first:
  1. vendor-promised ship date + transit
  2. submittal approval date + quoted lead time + transit
  3. estimated approval (pending/rejected submittal) + quoted lead time + transit
Uncertainty widens as evidence weakens or goes stale.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Optional

from ..common import as_float, run_id
from ..docs import Document, load_document
from ..schemas import AgentResult, ReviewFlag, RiskItem, SourceRef


def _d(s: Optional[str]) -> Optional[date]:
    if not s:
        return None
    for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%d-%b-%Y", "%d/%m/%Y"):
        try:
            return datetime.strptime(s.strip(), fmt).date()
        except ValueError:
            pass
    return None


def _tag(s: Optional[str]) -> str:
    return "".join(ch for ch in (s or "").upper() if ch.isalnum())


def _yes(s: Optional[str]) -> bool:
    return (s or "").strip().lower() in ("y", "yes", "true", "1", "x")


def assess_delivery_risk(schedule_path: str, po_path: str, as_of: Optional[str] = None,
                         receiving_buffer_days: int = 7, submittal_review_days: int = 14,
                         stale_after_days: int = 21) -> AgentResult:
    sched: Document = load_document(schedule_path)
    pos: Document = load_document(po_path)
    today = _d(as_of) or date.today()
    flags: list[ReviewFlag] = []

    acts_by_tag: dict[str, list[tuple[int, dict[str, str]]]] = {}
    for i, a in enumerate(sched.rows, 1):
        t = _tag(a.get("equipment_tag"))
        if t:
            acts_by_tag.setdefault(t, []).append((i, a))

    items: list[RiskItem] = []
    delivered = 0
    for i, po in enumerate(pos.rows, 1):
        tag = po.get("equipment_tag", "")
        refs: list[SourceRef] = [pos.row_ref(i)]
        status = (po.get("po_status") or "").lower()
        if status in ("delivered", "received", "closed"):
            delivered += 1
            continue
        drivers: list[str] = []
        actions: list[str] = []
        conf = 0.9

        # --- need date from schedule
        acts = acts_by_tag.get(_tag(tag), [])
        need: Optional[date] = None
        tf: Optional[int] = None
        critical = False
        if acts:
            row_n, act = min(acts, key=lambda x: _d(x[1].get("start_date")) or date.max)
            start = _d(act.get("start_date"))
            refs.append(sched.row_ref(row_n, ["activity_id", "activity_name", "equipment_tag", "start_date", "total_float_days", "critical"]))
            if start:
                need = start - timedelta(days=receiving_buffer_days)
            tf_f = as_float(act.get("total_float_days"))
            tf = int(tf_f) if tf_f is not None else None
            critical = _yes(act.get("critical")) or (tf is not None and tf <= 0)
        else:
            flags.append(ReviewFlag(code="unlinked_po", severity="warning", refs=[refs[0]],
                                    message=f"PO {po.get('po_number')} tag '{tag}' matches no schedule activity; need date unknown (not guessed)"))
            drivers.append(f"Equipment tag '{tag}' not found in the schedule: cannot tell when it is needed")
            actions.append("Confirm the equipment tag with the scheduler so this PO can be tracked against the schedule")
            conf -= 0.3

        # --- projected arrival
        lead_w = as_float(po.get("quoted_lead_time_weeks"))
        transit = int(as_float(po.get("transit_days")) or 0)
        ship = _d(po.get("promised_ship_date"))
        approved = _d(po.get("submittal_approved_date"))
        sub_status = (po.get("submittal_status") or "").lower()
        last_upd = _d(po.get("last_vendor_update"))
        expected: Optional[date] = None
        spread_lo, spread_hi = 0, 7
        if ship:
            expected = ship + timedelta(days=transit)
            basis = "vendor-promised ship date"
            if ship < today and status not in ("shipped", "in transit"):
                drivers.append(f"Promised ship date {ship} has passed and the PO is not marked shipped")
                expected = today + timedelta(days=7 + transit)
                spread_hi += 14
                conf -= 0.2
                actions.append("Call the vendor today for a firm ship date and proof of production status")
        elif lead_w is not None and (approved or sub_status):
            if approved:
                release = approved
                basis = "submittal approval + quoted lead time"
                conf -= 0.1
            else:
                extra = submittal_review_days + (21 if sub_status in ("rejected", "revise and resubmit") else 0)
                release = today + timedelta(days=extra)
                basis = "estimated approval + quoted lead time"
                conf -= 0.25
                if sub_status in ("rejected", "revise and resubmit"):
                    drivers.append("Submittal rejected: fabrication cannot be released until a compliant resubmittal is approved")
                    actions.append("Escalate the resubmittal with the vendor; run spec_compliance on the new submittal the day it arrives")
                else:
                    drivers.append(f"Submittal not yet approved ({sub_status or 'status unknown'}): fabrication clock has not started")
                    actions.append("Expedite submittal review with the engineer of record")
            expected = release + timedelta(days=int(lead_w * 7) + transit)
            remaining = (expected - today).days
            spread_lo, spread_hi = 7, 7 + int(max(0, remaining) * 0.15)
            drivers.append(f"No promised ship date; projection based on {basis} ({lead_w:g} weeks)")
            actions.append("Request a firm ship date in writing")
        else:
            basis = "none"
            conf = 0.3
            drivers.append("No ship date and no lead time on record: arrival cannot be projected")
            actions.append("Get lead time and ship date from the vendor")

        if last_upd and (today - last_upd).days > stale_after_days:
            drivers.append(f"Vendor has not updated status in {(today - last_upd).days} days")
            spread_hi += 14
            conf -= 0.1
            actions.append("Ask for an updated production schedule (shop status, test date)")

        # --- slack & score
        slack = (need - expected).days if (need and expected) else None
        worst_slack = (need - (expected + timedelta(days=spread_hi))).days if (need and expected) else None
        if slack is None:
            score = 45 if expected is None else 35
        elif slack < 0:
            score = 70 + min(25, -slack // 2)
            drivers.insert(0, f"Projected to arrive {-slack} days after the need-on-site date")
        elif worst_slack is not None and worst_slack < 0:
            score = 50 + min(15, -worst_slack // 3)
            drivers.insert(0, f"On time on the expected date ({slack} days margin) but late in the pessimistic case")
            actions.append("Ask the vendor to confirm the ship date and factory test date in writing")
            if critical:
                actions.append("Agree a fallback sequence with the superintendent in case the date slips")
        elif slack < 14:
            score = 35
            drivers.insert(0, f"Only {slack} days of margin")
            actions.insert(0, "Confirm the ship date with the vendor every two weeks")
        else:
            score = 10
            drivers.insert(0, f"On track: {slack} days of margin before the need-on-site date")
        if slack is not None and slack < 0 and tf is not None and not critical and -slack <= tf:
            score -= 20
            drivers.append(f"Delay would consume {-slack} of {tf} days of float (not yet on the critical path)")
        if critical and (slack is None or slack < 14):
            score += 10
            drivers.append("Activity is on the critical path: any slip moves the project end date")
        if slack is not None and slack < 0:
            actions.insert(0, "Ask for expedite options: overtime, partial shipment, air freight; price the premium")
            if -slack > 28:
                actions.append("Ask the product discovery agent for equivalent products with shorter lead times")
                actions.append("Review resequencing with the superintendent to protect the critical path")
        score = max(0, min(100, score))
        level = "critical" if score >= 75 else "high" if score >= 55 else "medium" if score >= 35 else "low"
        if expected:
            lo, hi = expected - timedelta(days=spread_lo), expected + timedelta(days=spread_hi)
            rng = (lo.isoformat(), hi.isoformat())
        else:
            rng = None
        items.append(RiskItem(
            rank=0, equipment_tag=tag, item=po.get("item_description", ""), vendor=po.get("vendor", ""),
            po_number=po.get("po_number", ""), need_on_site=need.isoformat() if need else None,
            projected_arrival=expected.isoformat() if expected else None, arrival_range=rng, slack_days=slack,
            total_float_days=tf, on_critical_path=critical, risk_score=score, risk_level=level,
            drivers=drivers, recommended_actions=list(dict.fromkeys(actions)) or ["Keep monitoring"],
            confidence=round(max(0.1, min(0.95, conf)), 2), refs=refs,
        ))

    items.sort(key=lambda r: (-r.risk_score, r.slack_days if r.slack_days is not None else 0))
    for n, it in enumerate(items, 1):
        it.rank = n
    top = [it for it in items if it.risk_level in ("critical", "high")]
    review = [f"{it.equipment_tag}: {it.risk_level} risk, decide on recovery action" for it in top]
    conf = round(sum(i.confidence for i in items) / len(items), 2) if items else 0.0
    return AgentResult(
        agent="delivery_risk", run_id=run_id("dr"), confidence=conf,
        needs_human_review=bool(top) or any(f.severity != "info" for f in flags), review_reasons=review, flags=flags,
        inputs={"schedule_path": schedule_path, "po_path": po_path, "as_of": today.isoformat(),
                "receiving_buffer_days": receiving_buffer_days},
        result={
            "summary": {"open_po_lines": len(items), "delivered_skipped": delivered,
                        **{lvl: sum(1 for i in items if i.risk_level == lvl) for lvl in ("critical", "high", "medium", "low")}},
            "method": "Rule-based projection from PO + schedule rows (no LLM). Arrival range widens with weaker or stale evidence.",
            "items": [i.model_dump() for i in items],
        },
    )
