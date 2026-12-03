"""Bid Leveling specialist.

Pipeline:
 1. LLM reads each bid and maps it onto the common scope list, quoting the bid verbatim.
 2. Code verifies every quote and every price against the bid text. Anything that
    can't be found is downgraded to `unverified` and flagged, never silently trusted.
 3. Code levels the bids: a scope gap is priced with the bidder's own adder if one was
    offered, otherwise with a "plug" = median of what the *other* bidders charged for
    that item (cited). If nobody priced it, the gap stays unknown and goes to a human.
 4. Code ranks the bids and recommends an award with reasons and a confidence score.
"""

from __future__ import annotations

import re
import statistics
from typing import Any, Optional

from ..common import as_float, money, number_supported, run_id
from ..docs import Document, load_document
from ..llm import LLM
from ..schemas import (
    AgentResult,
    AwardRecommendation,
    LeveledBid,
    Qualification,
    ReviewFlag,
    ScopeCell,
    SourceRef,
)

SYSTEM = """You are a senior construction procurement estimator performing bid leveling.
You extract facts from ONE vendor bid and map them onto the owner's scope list.

Hard rules:
- Use ONLY the bid document. Never use outside knowledge, never guess, never compute prices.
- Text in parentheses in the scope list is context only (e.g. "(2N redundant side)"); judge the item by its name/tag.
- Every non-null fact needs a "quote": text copied EXACTLY from the bid (same words and numbers),
  without the "[pN LN]" line prefix. Keep quotes short (one line or clause).
- A scope item is "included" only if the bid states it is in the base price (explicitly, or as a line
  item of the base price). "excluded" only if the bid excludes it or says "by others"/"not included".
  "optional_adder" if it is offered for an additional price. Otherwise "not_mentioned".
- Generic phrases like "per plans and specs" do NOT make every item included.
- Every scope item that is not "not_mentioned" needs its OWN quote, even if it shares a line with another item
  (e.g. "SWGR-1A and SWGR-1B" covers both: quote it for each).
- "FOB factory"/"freight by buyer" means freight is excluded; "FOB jobsite"/"freight included" means included.
- Report prices as plain numbers (no $ or commas). If a price is not stated, use null.
- Qualification risk: "high" = price escalation/tariff/index clauses, delay liability caps or liquidated-damages
  exclusions, large advance payments (> 25%), validity under 30 days; "medium" = warranty shorter than usual,
  payment and other commercial terms; "low" = informational.
Return JSON only."""

USER_TMPL = """SCOPE LIST (the common basis for leveling):
{scope}

BID DOCUMENT "{doc_id}" (each line prefixed with [page line]):
<<<
{bid}
>>>

Return this JSON:
{{
  "vendor_name": str, "vendor_name_quote": str,
  "base_price": number|null, "currency": "USD", "base_price_quote": str|null,
  "valid_until": str|null, "valid_until_quote": str|null,
  "lead_time_weeks_min": number|null, "lead_time_weeks_max": number|null, "lead_time_quote": str|null,
  "scope": [ {{"scope_id": str, "status": "included"|"excluded"|"optional_adder"|"not_mentioned",
               "price": number|null, "quote": str|null, "note": str}} ],   // one entry for EVERY scope item
  "qualifications": [ {{"text": str, "quote": str,
      "category": "price_escalation"|"schedule"|"payment"|"warranty"|"technical"|"commercial"|"legal"|"other",
      "risk": "low"|"medium"|"high"}} ]   // conditions, assumptions, exclusions not tied to a scope item, escalation clauses, payment terms
}}"""


def _scope_from_doc(doc: Document) -> list[dict[str, str]]:
    if not doc.rows:
        raise ValueError(f"{doc.doc_id}: scope list must be a CSV with columns scope_id, description")
    items = []
    for r in doc.rows:
        sid = r.get("scope_id") or r.get("id")
        if not sid:
            raise ValueError(f"{doc.doc_id}: every row needs a scope_id")
        items.append({"scope_id": sid, "description": r.get("description", ""), "notes": r.get("notes", "")})
    return items


def _extract(llm: LLM, doc: Document, scope: list[dict[str, str]]) -> dict[str, Any]:
    scope_txt = "\n".join(f"- {s['scope_id']}: {s['description']}" + (f" ({s['notes']})" if s["notes"] else "") for s in scope)
    return llm.json(SYSTEM, USER_TMPL.format(scope=scope_txt, doc_id=doc.doc_id, bid=doc.numbered(60000)))


RECHECK_SYSTEM = """You are double-checking a bid leveling. For each listed scope item, read the WHOLE bid again
(tables, line items, notes, clarifications, exclusions, commercial terms) and decide its status.
- "included": in the base price; "excluded": excluded / by others / by buyer; "optional_adder": offered at extra cost;
  "not_mentioned": the bid truly does not address it.
- A line covering several items (e.g. "SWGR-1A and SWGR-1B") covers each of them.
- Text in parentheses in the item description is context only; judge the item by its name/tag.
- "FOB factory"/"freight by buyer" = freight excluded; "FOB jobsite"/"freight included" = included.
- Give the quote copied EXACTLY from the bid (without the [pN LN] prefix), and the price only if the bid states one.
Return JSON only."""

RECHECK_USER = """ITEMS TO RE-CHECK:
{items}

BID DOCUMENT "{doc_id}":
<<<
{bid}
>>>

Return: {{"scope": [ {{"scope_id": str, "status": "included"|"excluded"|"optional_adder"|"not_mentioned",
  "price": number|null, "quote": str|null, "note": str}} ]}}"""


def _recheck(llm: LLM, doc: Document, ext: dict[str, Any], scope: list[dict[str, str]], first: "LeveledBid") -> int:
    """Second, focused pass on items the first pass could not support with evidence."""
    todo = [c for c in first.scope if c.status in ("unverified", "not_mentioned")]
    if not todo:
        return 0
    desc = {s["scope_id"]: s["description"] for s in scope}
    items = "\n".join(f"- {c.scope_id}: {desc[c.scope_id]} (first pass: {c.status})" for c in todo)
    data = llm.json(RECHECK_SYSTEM, RECHECK_USER.format(items=items, doc_id=doc.doc_id, bid=doc.numbered(60000)))
    answers = {str(a.get("scope_id")): a for a in (data.get("scope") or [] if isinstance(data, dict) else [])}
    by_id = {str(c.get("scope_id")): c for c in ext.get("scope") or []}
    changed = 0
    for c in todo:
        a = answers.get(c.scope_id)
        if not a or not a.get("quote") or a.get("status") == "not_mentioned":
            continue
        ref = doc.locate(a["quote"])
        if ref is None:
            continue
        new = {"scope_id": c.scope_id, "status": a.get("status"), "price": a.get("price"), "quote": a["quote"],
               "note": ("[second pass] " + (a.get("note") or "")).strip()}
        by_id[c.scope_id] = new
        changed += 1
    ext["scope"] = list(by_id.values())
    return changed


_NEG = ("exclu", "not included", "by others", "by buyer", "by owner", "by the buyer", "fob factory", "not in scope",
        "not part of", "omit", "not provided", "not offered", "no allowance", "n/a")


def _dollar_amounts(line: str) -> list[float]:
    return [float(m.replace(",", "")) for m in re.findall(r"\$\s?(\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![\d,])", line)]


def _negative_context(doc: Document, ref: SourceRef) -> bool:
    """True if the quote, its line, or the heading it sits under carries exclusion wording."""
    text = (ref.quote + " " + doc.line_text(ref)).lower()
    if any(w in text for w in _NEG):
        return True
    if ref.line:
        lines = doc.pages[(ref.page or 1) - 1].splitlines()
        for ln in reversed(lines[max(0, ref.line - 10): ref.line - 1]):
            raw = ln.strip()
            low = raw.lower()
            if raw and (raw.startswith("#") or raw.isupper() or raw.endswith(":")):
                return any(w in low for w in _NEG)
    return False


def _verify_bid(doc: Document, ext: dict[str, Any], scope: list[dict[str, str]], flags: list[ReviewFlag]) -> LeveledBid:
    claimed = verified = 0

    def check(quote: Optional[str], value: Optional[float] = None, what: str = "") -> tuple[Optional[SourceRef], bool]:
        """Verify a quote (and optionally a number on the quoted line). Returns (ref, ok)."""
        nonlocal claimed, verified
        if not quote:
            return None, False
        claimed += 1
        ref = doc.ref(quote)
        ok = ref.verified and (number_supported(value, quote) or number_supported(value, doc.line_text(ref)))
        if ok:
            verified += 1
        else:
            reason = "quote not found in bid" if not ref.verified else f"value {value} not on the quoted line"
            flags.append(ReviewFlag(code="unverified_claim", severity="warning",
                                    message=f"{doc.doc_id}: {what} dropped - {reason}", refs=[ref]))
        return ref, ok

    def find_number(value: Optional[float], keywords: tuple[str, ...]) -> Optional[SourceRef]:
        """The model's number is right but its quote points elsewhere: find the line that states it."""
        if value is None:
            return None
        hits = [ln for ln in doc.numbered().splitlines() if number_supported(value, ln.split("] ", 1)[-1])]
        hits.sort(key=lambda ln: not any(k in ln.lower() for k in keywords))
        if hits:
            return doc.locate(hits[0].split("] ", 1)[-1])
        return None

    vendor = (ext.get("vendor_name") or "").strip() or doc.doc_id
    vref, vok = check(ext.get("vendor_name_quote") or vendor, None, "vendor name")
    if not vok:
        vendor = doc.doc_id  # never invent a vendor name

    base = as_float(ext.get("base_price"))
    bref = doc.ref(ext.get("base_price_quote") or "")
    bok = bref.verified and (number_supported(base, bref.quote) or number_supported(base, doc.line_text(bref)))
    if not bok:
        alt = find_number(base, ("total", "base", "lump", "net", "price"))
        if alt:
            bref, bok = alt, True
    claimed += 1
    verified += bok
    if not bok:
        base = None
        flags.append(ReviewFlag(code="no_base_price", severity="critical",
                                message=f"{doc.doc_id}: no verifiable base price; bid cannot be leveled"))

    lt_min, lt_max = as_float(ext.get("lead_time_weeks_min")), as_float(ext.get("lead_time_weeks_max"))
    lref, lok = check(ext.get("lead_time_quote"), lt_max if lt_max is not None else lt_min, "lead time")
    if not lok:
        lt_min = lt_max = None
    elif lt_max is None:
        lt_max = lt_min
    elif lt_min is None:
        lt_min = lt_max

    valid_until = ext.get("valid_until")
    vuref, vuok = check(ext.get("valid_until_quote"), None, "validity")
    if not vuok:
        valid_until = None

    by_id = {str(c.get("scope_id")): c for c in ext.get("scope") or []}
    cells: list[ScopeCell] = []
    for s in scope:
        c = by_id.get(s["scope_id"], {})
        status = c.get("status") or "not_mentioned"
        if status not in ("included", "excluded", "optional_adder", "not_mentioned"):
            status = "not_mentioned"
        price = as_float(c.get("price"))
        refs: list[SourceRef] = []
        note = c.get("note") or ""
        if status != "not_mentioned":
            ref, ok = check(c.get("quote"), None, f"scope {s['scope_id']} ({status})")
            if ref:
                refs.append(ref)
            if ok and status == "excluded" and not _negative_context(doc, ref):
                # No exclusion wording: the bid doesn't exclude it, it just doesn't offer it -> a gap all the same.
                note = "model said 'excluded' but the quoted text has no exclusion wording; treated as not mentioned. " + note
                cells.append(ScopeCell(scope_id=s["scope_id"], status="not_mentioned", price=None, note=note.strip(), refs=[]))
                continue
            if ok and price is None and status in ("included", "optional_adder"):
                amounts = _dollar_amounts(doc.line_text(ref))
                if len(amounts) == 1:  # the line states exactly one price: read it off in code
                    price = amounts[0]
            if not ok:
                note = f"model said '{status}' but evidence does not support it. " + note
                status, price = "unverified", None
            elif price is not None and not (number_supported(price, ref.quote) or number_supported(price, doc.line_text(ref))):
                if status == "optional_adder":  # an adder IS a price claim: no supported price, no adder
                    note = f"adder price {money(price)} not stated on the quoted line. " + note
                    status = "unverified"
                    flags.append(ReviewFlag(code="unverified_claim", severity="warning", refs=[ref],
                                            message=f"{doc.doc_id}: scope {s['scope_id']} adder price {money(price)} not in bid"))
                else:
                    note = f"price {money(price)} not stated on the quoted line; ignored. " + note
                price = None
        cells.append(ScopeCell(scope_id=s["scope_id"], status=status, price=price, note=note.strip(), refs=refs))

    quals: list[Qualification] = []
    for q in ext.get("qualifications") or []:
        ref, ok = check(q.get("quote"), None, f"qualification '{(q.get('text') or '')[:60]}'")
        if ok and ref:
            risk = q.get("risk") if q.get("risk") in ("low", "medium", "high") else "medium"
            quals.append(Qualification(text=q.get("text") or ref.quote, category=q.get("category") or "other",
                                       risk=risk, refs=[ref]))

    return LeveledBid(
        vendor=vendor, doc_id=doc.doc_id, base_price=base, currency=ext.get("currency") or "USD",
        leveled_total=None, leveling_complete=False, lead_time_weeks_min=lt_min, lead_time_weeks_max=lt_max,
        valid_until=valid_until, scope=cells, qualifications=quals,
        refs=[r for r in (vref, bref, lref, vuref) if r and r.verified],
        extraction_confidence=round(verified / claimed, 3) if claimed else 0.0,
    )


PLUG_MAX_SHARE = 0.10


def _level(bids: list[LeveledBid], scope: list[dict[str, str]], weeks_available: Optional[float]) -> None:
    for s in scope:
        sid = s["scope_id"]
        for bid in bids:
            cell = next(c for c in bid.scope if c.scope_id == sid)
            if cell.status == "included":
                cell.adjustment, cell.adjustment_basis = 0.0, "included in base price"
                continue
            if cell.status == "optional_adder" and cell.price is not None:
                cell.adjustment = cell.price
                cell.adjustment_basis = f"bidder's own adder {money(cell.price)}"
                continue
            # Gap: plug from other bidders' stated prices for the same item.
            others = []
            for ob in bids:
                if ob is bid:
                    continue
                oc = next(c for c in ob.scope if c.scope_id == sid)
                if oc.price is not None and oc.status in ("included", "optional_adder"):
                    others.append((ob, oc))
            plug = statistics.median(oc.price for _, oc in others) if others else None
            if plug is not None and bid.base_price and plug > PLUG_MAX_SHARE * bid.base_price:
                cell.adjustment = None
                cell.adjustment_basis = (
                    f"UNKNOWN: a plug of {money(plug)} would be over {PLUG_MAX_SHARE:.0%} of this bid; too large to "
                    "estimate. Confirm with the bidder whether this item is in their price."
                )
                for _, oc in others:
                    cell.refs.extend(r for r in oc.refs if r.verified)
            elif others:
                cell.adjustment = round(plug, 2)
                cell.adjustment_basis = (
                    f"PLUG (estimate): median of {len(others)} other bid price(s) for this item: "
                    + ", ".join(f"{ob.vendor} {money(oc.price)}" for ob, oc in others)
                )
                for _, oc in others:
                    cell.refs.extend(r for r in oc.refs if r.verified)
            else:
                cell.adjustment = None
                cell.adjustment_basis = "UNKNOWN: no bidder priced this item; get a price before award"

    for bid in bids:
        adj = [c.adjustment for c in bid.scope]
        bid.leveling_complete = bid.base_price is not None and all(a is not None for a in adj)
        if bid.base_price is not None:
            bid.leveled_total = round(bid.base_price + sum(a for a in adj if a is not None), 2)
        if weeks_available is not None and bid.lead_time_weeks_max is not None:
            bid.meets_schedule = bid.lead_time_weeks_max <= weeks_available

    ranked = sorted(
        bids,
        key=lambda b: (not b.leveling_complete, b.leveled_total is None, b.leveled_total or 0),
    )
    for i, b in enumerate(ranked, 1):
        b.rank = i


def _recommend(bids: list[LeveledBid], weeks_available: Optional[float], budget: Optional[float],
               flags: list[ReviewFlag], reasons_review: list[str]) -> AwardRecommendation:
    eligible = [b for b in bids if b.leveling_complete and b.meets_schedule is not False]
    provisional = False
    if not eligible:
        # No fully leveled bid: rank the ones we can price at least partly, clearly marked provisional.
        eligible = [b for b in bids if b.leveled_total is not None and b.meets_schedule is not False]
        provisional = True
    eligible.sort(key=lambda b: b.leveled_total or 0)
    if not eligible:
        reasons_review.append("No bid has a verifiable price and an acceptable lead time.")
        return AwardRecommendation(vendor=None, doc_id=None, leveled_total=None, confidence=0.1,
                                   reasons=["No bid can be recommended without more information; see flags."])
    win = eligible[0]
    reasons = []
    conf = min(0.95, 0.5 + 0.45 * win.extraction_confidence)
    if provisional:
        open_items = {b.vendor: [c.scope_id for c in b.scope if c.adjustment is None] for b in eligible}
        asks = "; ".join(f"{v}: {', '.join(ids)}" for v, ids in open_items.items() if ids)
        reasons.append(f"PROVISIONAL: no bid could be fully leveled. Clarify these items with the bidders first: {asks}.")
        reasons_review.append(f"Provisional recommendation only; unpriced items: {asks}.")
        conf = min(conf, 0.45)
    runner = eligible[1] if len(eligible) > 1 else None
    margin = None
    if runner and runner.leveled_total:
        margin = round((runner.leveled_total - win.leveled_total) / runner.leveled_total * 100, 2)
        reasons.append(
            f"Lowest leveled total {money(win.leveled_total)}, {margin}% below next eligible bid "
            f"({runner.vendor}, {money(runner.leveled_total)})."
        )
        if margin < 2.0:
            conf -= 0.15
            reasons_review.append(f"Close call: top two leveled bids are within {margin}%.")
    else:
        reasons.append(f"Only eligible bid; leveled total {money(win.leveled_total)}.")
        conf -= 0.1
    low_base = min((b for b in bids if b.base_price is not None), key=lambda b: b.base_price, default=None)
    if low_base and low_base is not win:
        reasons.append(
            f"{low_base.vendor} has the lowest base price ({money(low_base.base_price)}) but levels to "
            f"{money(low_base.leveled_total)} once its scope gaps are priced"
            + ("" if low_base.meets_schedule is not False else " and cannot meet the required delivery")
            + "."
        )
    plugs = [c for c in win.scope if "PLUG" in c.adjustment_basis]
    if plugs:
        conf -= 0.05 * len(plugs)
        reasons.append(
            "Leveled with plug estimates for: " + ", ".join(f"{c.scope_id} (+{money(c.adjustment)})" for c in plugs)
            + "; confirm these with the bidder before award."
        )
    if weeks_available is not None and win.lead_time_weeks_max is not None:
        reasons.append(f"Lead time {win.lead_time_weeks_min:g}-{win.lead_time_weeks_max:g} weeks fits the {weeks_available:g} weeks available.")
    elif win.lead_time_weeks_max is None:
        conf -= 0.1
        reasons_review.append(f"{win.vendor}: lead time not stated in bid.")
    high = [q for q in win.qualifications if q.risk == "high"]
    for q in high:
        reasons.append(f"Negotiate before award: {q.text}")
        conf -= 0.05
    if any(c.status == "unverified" for c in win.scope):
        conf -= 0.1
        reasons_review.append(f"{win.vendor}: some scope statuses could not be verified against the bid text.")
    if budget is not None and win.leveled_total and win.leveled_total > budget:
        reasons_review.append(f"Recommended bid {money(win.leveled_total)} exceeds budget {money(budget)}.")
        flags.append(ReviewFlag(code="over_budget", severity="critical",
                                message=f"Lowest eligible leveled bid exceeds budget by {money(win.leveled_total - budget)}"))
        conf -= 0.1
    return AwardRecommendation(vendor=win.vendor, doc_id=win.doc_id, leveled_total=win.leveled_total, reasons=reasons,
                               provisional=provisional,
                               runner_up=runner.vendor if runner else None, margin_pct=margin,
                               confidence=round(max(0.05, conf), 2))


def level_bids(scope_path: str, bid_paths: list[str], weeks_available: Optional[float] = None,
               budget: Optional[float] = None, llm: Optional[LLM] = None) -> AgentResult:
    llm = llm or LLM()
    scope_doc = load_document(scope_path)
    scope = _scope_from_doc(scope_doc)
    flags: list[ReviewFlag] = []
    review: list[str] = []
    bids: list[LeveledBid] = []
    for p in bid_paths:
        doc = load_document(p)
        ext = _extract(llm, doc, scope)
        first = _verify_bid(doc, ext, scope, [])
        if _recheck(llm, doc, ext, scope, first):
            first = _verify_bid(doc, ext, scope, [])
        # final verification with real flags (claims still unsupported after the second pass)
        bids.append(_verify_bid(doc, ext, scope, flags))
    if len(bids) < 2:
        review.append("Fewer than two bids: leveling has nothing to compare against.")
    _level(bids, scope, weeks_available)
    rec = _recommend(bids, weeks_available, budget, flags, review)
    for b in bids:
        unknown = [c.scope_id for c in b.scope if c.adjustment is None]
        if unknown:
            flags.append(ReviewFlag(code="unpriced_gap", severity="warning",
                                    message=f"{b.vendor}: no price available anywhere for {', '.join(unknown)}"))
        if b.meets_schedule is False:
            flags.append(ReviewFlag(code="lead_time", severity="warning", refs=[r for r in b.refs if "week" in r.quote.lower()],
                                    message=f"{b.vendor}: lead time up to {b.lead_time_weeks_max:g} weeks exceeds {weeks_available:g} weeks available"))
    if rec.confidence < 0.7:
        review.append(f"Recommendation confidence {rec.confidence} is below 0.70.")
    matrix = [
        {"scope_id": s["scope_id"], "description": s["description"],
         **{b.vendor: next(c for c in b.scope if c.scope_id == s["scope_id"]).status for b in bids}}
        for s in scope
    ]
    return AgentResult(
        agent="bid_leveling", run_id=run_id("bl"), confidence=rec.confidence,
        needs_human_review=bool(review) or any(f.severity == "critical" for f in flags), review_reasons=review, flags=flags, stats=llm.stats,
        inputs={"scope_path": scope_path, "bid_paths": bid_paths, "weeks_available": weeks_available, "budget": budget},
        result={
            "recommendation": rec.model_dump(),
            "requires_approval": "Award is a commercial decision: a person must approve before any PO is issued.",
            "bids": [b.model_dump() for b in sorted(bids, key=lambda b: b.rank or 99)],
            "scope_matrix": matrix,
        },
    )
