"""Spec & Submittal Compliance specialist.

Pipeline:
 1. LLM extracts verifiable product requirements from the spec section, each with a
    verbatim quote + paragraph number. Code verifies every quote; unverifiable
    requirements are dropped and flagged.
 2. LLM finds the matching evidence in the submittal (product data, drawings, cut sheets),
    quoting it verbatim and extracting the submitted value + unit.
 3. Code verifies the submittal quote, then re-does every numeric comparison itself with
    unit conversion (kA vs A, tons vs kW, F vs C...). If the model and the code disagree,
    the code wins and the item is flagged.
 4. Output: line-by-line compliance matrix citing BOTH documents, draft reviewer comments,
    and a standard submittal action (Approved / Approved as Noted / Revise & Resubmit).
"""

from __future__ import annotations

import re
from typing import Any, Optional

from ..common import as_float, number_supported, run_id
from ..docs import Document, load_document
from ..llm import LLM
from ..schemas import AgentResult, ComplianceItem, Requirement, ReviewFlag, SourceRef
from ..units import compare

EXTRACT_SYSTEM = """You are a senior MEP/electrical engineer reviewing a construction specification.
Extract every requirement that a supplier's submittal (product data, drawings, test reports, warranty)
could be checked against: ratings, capacities, dimensions limits, materials, features, listings/standards,
efficiency, sound levels, warranty, testing, finishes, spare parts.
Cover ALL parts of the section: PART 1 (e.g. warranty), PART 2 (products) and PART 3 (e.g. factory tests, training).
Skip pure administrative/procedural items (meetings, schedules, insurance, and the list of documents to submit
in the "SUBMITTALS" article). Split a paragraph that states several separately checkable values into one
requirement per value.

Rules:
- Use ONLY the specification text. Do not add requirements from outside knowledge.
- "quote" must be copied EXACTLY from the spec (same words and numbers), without the "[pN LN]" prefix.
- "section" = the paragraph number as written in the spec (e.g. "2.3.B"); null if none.
- Numeric requirements: set operator (">=" for minimums, "<=" for maximums, "=" for exact), value, unit.
  Non-numeric requirements: operator "present" (feature/material/listing must be provided) or "in" (one of a list).
- criticality: "critical" (safety, ratings, code listing, capacity), "major" (performance, materials, warranty),
  "minor" (finish, labels, convenience).
Return JSON only."""

EXTRACT_USER = """SPECIFICATION "{doc_id}":
<<<
{text}
>>>

Return: {{"requirements": [ {{"section": str|null, "parameter": str, "text": str, "quote": str,
  "operator": ">="|"<="|"="|"in"|"present", "value": number|null, "unit": str|null, "value_text": str|null,
  "criticality": "critical"|"major"|"minor"}} ]}}"""

CHECK_SYSTEM = """You are a senior engineer reviewing a supplier SUBMITTAL against specification requirements.
For each requirement, find the evidence in the submittal documents.

Rules:
- Use ONLY the submittal documents. Never assume a feature is provided because it is common.
- "submittal_quote" must be copied EXACTLY from the submittal (same words and numbers), without the "[pN LN]" prefix.
- status: "complies" (evidence shows it meets the requirement), "deviates" (evidence shows a different/lesser value,
  different material, or an explicit exception/deviation), "missing" (submittal does not address it),
  "unclear" (evidence is ambiguous or conflicting).
- For numeric requirements extract submitted_value (number) and submitted_unit exactly as shown.
- If the submittal lists an exception or deviation to the spec, that item "deviates".
- If a requirement has several parts (e.g. "front AND rear accessible") and the submittal shows only some of them,
  it "deviates".
- A requirement is "missing" only if nothing in the submittal addresses it; do not mark "complies" without evidence.
Return JSON only."""

RECHECK_SYSTEM = CHECK_SYSTEM + """
This is a second check of requirements whose evidence was not found the first time. Read every line of the
submittal again. If you find evidence, copy that exact line as "submittal_quote". If nothing addresses the
requirement, answer "missing". Never quote the specification."""

CHECK_USER = """REQUIREMENTS:
{reqs}

SUBMITTAL DOCUMENTS:
{docs}

Return: {{"results": [ {{"req_id": str, "status": "complies"|"deviates"|"missing"|"unclear",
  "submittal_doc_id": str|null, "submittal_quote": str|null,
  "submitted_value": number|null, "submitted_unit": str|null, "submitted_text": str|null,
  "explanation": str}} ]}}   // one entry for EVERY requirement"""


_ARTICLE = re.compile(r"^\s*(?:PART\s+\d+\s*-\s*)?(\d+\.\d+)\b")
_PARA = re.compile(r"^\s*([A-Z])\.\s")


def section_of(spec: Document, ref: SourceRef) -> Optional[str]:
    """Paragraph number (e.g. '2.2.C') computed from where the quote sits in the spec, not from the model."""
    if not ref.verified or not ref.line:
        return None
    lines = spec.pages[(ref.page or 1) - 1].splitlines()
    i = ref.line - 1
    letter = None
    for j in range(i, -1, -1):
        line = lines[j]
        if letter is None and (m := _PARA.match(line)):
            letter = m.group(1)
            if j != i and j < i - 3:
                letter = None  # too far above: quote is not inside a lettered paragraph
        if m := _ARTICLE.match(line):
            return f"{m.group(1)}.{letter}" if letter else m.group(1)
    return None


def article_title(spec: Document, ref: SourceRef) -> str:
    """Heading line of the article (e.g. '1.4 ACTION SUBMITTALS') the quote sits under."""
    if not ref.verified or not ref.line:
        return ""
    lines = spec.pages[(ref.page or 1) - 1].splitlines()
    for j in range(ref.line - 1, -1, -1):
        if _ARTICLE.match(lines[j]):
            return lines[j].strip()
    return ""


# Safety and code-compliance items are always critical, whatever the model labelled them.
_CRITICAL = ("short-circuit", "short circuit", "sccr", "interrupting", "withstand", "kaic", "ul 891", "ul listed",
             "listing", "listed", "seismic", "capacity", "ground fault")


def _criticality(model_label: Optional[str], parameter: str, text: str) -> str:
    blob = f"{parameter} {text}".lower()
    if any(k in blob for k in _CRITICAL):
        return "critical"
    return model_label if model_label in ("critical", "major", "minor") else "major"


def _extract_requirements(llm: LLM, spec: Document, flags: list[ReviewFlag]) -> list[Requirement]:
    reqs: list[Requirement] = []
    seen: set[str] = set()
    for chunk in spec.chunks(14000):
        data = llm.json(EXTRACT_SYSTEM, EXTRACT_USER.format(doc_id=spec.doc_id, text=chunk))
        for r in data.get("requirements", []) if isinstance(data, dict) else []:
            quote = r.get("quote") or ""
            ref = spec.ref(quote)
            value = as_float(r.get("value"))
            if not ref.verified or not number_supported(value, quote):
                flags.append(ReviewFlag(code="unverified_requirement", severity="info", refs=[ref],
                                        message=f"Dropped requirement not found verbatim in spec: {r.get('parameter')}"))
                continue
            if "SUBMITTAL" in article_title(spec, ref).upper():
                continue  # list of documents to send, not a product requirement
            key = (ref.locator, (r.get("parameter") or "").lower())
            if str(key) in seen:
                continue
            seen.add(str(key))
            op = r.get("operator") if r.get("operator") in (">=", "<=", "=", "in", "present") else "present"
            if op in (">=", "<=", "=") and value is None:
                op = "present"
            reqs.append(Requirement(
                req_id=f"R{len(reqs) + 1:02d}", section=section_of(spec, ref) or r.get("section") or ref.locator,
                parameter=r.get("parameter") or "requirement", text=r.get("text") or quote, operator=op,
                value=value, unit=r.get("unit"), value_text=r.get("value_text"),
                criticality=_criticality(r.get("criticality"), r.get("parameter") or "", r.get("text") or quote),
                refs=[ref],
            ))
    return reqs


def _req_line(r: Requirement) -> str:
    target = f"{r.operator} {r.value:g} {r.unit or ''}".strip() if r.value is not None else (r.value_text or "")
    return f"- {r.req_id} [{r.section}] {r.parameter}: {r.text} | target: {target}"


def _comment(item: ComplianceItem, ref: Optional[SourceRef]) -> Optional[str]:
    where = f" ({ref.doc_id}, {ref.locator})" if ref else ""
    if item.status == "deviates":
        return (f"Spec {item.section} - {item.parameter}: specification requires \"{item.requirement}\"; "
                f"submittal shows {item.submitted_value or 'a different value'}{where}. Revise to comply or submit a "
                f"formal substitution request with justification.")
    if item.status == "missing":
        return f"Spec {item.section} - {item.parameter}: submittal does not demonstrate compliance with \"{item.requirement}\". Provide data."
    if item.status == "unclear":
        return f"Spec {item.section} - {item.parameter}: evidence is unclear{where}. Clarify and confirm compliance."
    return None


def _check(llm: LLM, reqs: list[Requirement], subs: list[Document], flags: list[ReviewFlag],
           spec: Optional[Document] = None) -> list[ComplianceItem]:
    docs_txt = "\n\n".join(f'DOCUMENT "{d.doc_id}":\n<<<\n{d.numbered(50000)}\n>>>' for d in subs)
    by_doc = {d.doc_id: d for d in subs}
    answers: dict[str, dict[str, Any]] = {}
    for i in range(0, len(reqs), 25):
        batch = reqs[i : i + 25]
        data = llm.json(CHECK_SYSTEM, CHECK_USER.format(reqs="\n".join(map(_req_line, batch)), docs=docs_txt))
        for a in data.get("results", []) if isinstance(data, dict) else []:
            answers[str(a.get("req_id"))] = a

    # Second, focused pass: claims of complies/deviates whose evidence is not in the submittal.
    def _supported(a: dict[str, Any]) -> bool:
        q = a.get("submittal_quote") or ""
        return bool(q) and any(d.locate(q) for d in subs)

    todo = [r for r in reqs if answers.get(r.req_id, {}).get("status") in ("complies", "deviates", None)
            and not _supported(answers.get(r.req_id, {}))]
    if todo:
        data = llm.json(RECHECK_SYSTEM, CHECK_USER.format(reqs="\n".join(map(_req_line, todo)), docs=docs_txt))
        for a in data.get("results", []) if isinstance(data, dict) else []:
            rid = str(a.get("req_id"))
            if a.get("status") == "missing" or _supported(a):
                answers[rid] = {**a, "explanation": "[second pass] " + (a.get("explanation") or "")}

    items: list[ComplianceItem] = []
    for r in reqs:
        a = answers.get(r.req_id, {})
        status = a.get("status") if a.get("status") in ("complies", "deviates", "missing", "unclear") else "unclear"
        expl = a.get("explanation") or ("no answer from model" if not a else "")
        quote = a.get("submittal_quote") or ""
        sub_val = as_float(a.get("submitted_value"))
        sub_unit = a.get("submitted_unit")
        sref: Optional[SourceRef] = None
        conf = 0.85
        numeric_note = None
        if quote:
            doc = by_doc.get(a.get("submittal_doc_id") or "")
            candidates = [doc] if doc else subs
            for d in candidates + [d for d in subs if d not in candidates]:
                found = d.locate(quote)
                if found:
                    sref = found
                    break
            if sref is None:
                sref = SourceRef(doc_id=a.get("submittal_doc_id") or "?", locator="NOT FOUND IN SOURCE", quote=quote)
        if quote and (sref is None or not sref.verified) and spec is not None and spec.locate(quote):
            # The model "evidence" is the spec's own wording: the submittal doesn't address this requirement.
            flags.append(ReviewFlag(code="model_cited_spec", severity="info",
                                    message=f"{r.req_id}: model quoted the spec as evidence; nothing in the submittal addresses it"))
            status, conf, sref, sub_val = "missing", 0.7, None, None
            expl = "No evidence in the submittal (the model's cited text is from the specification itself)."
            a = {**a, "submitted_text": None}
        if status in ("complies", "deviates") and (sref is None or not sref.verified):
            flags.append(ReviewFlag(code="unverified_evidence", severity="warning", refs=[sref] if sref else [],
                                    message=f"{r.req_id}: model said '{status}' but its evidence is not in the submittal"))
            status, conf = "unclear", 0.4
            expl = "Model's cited evidence could not be found in the submittal. " + expl
        if sub_val is not None and sref is not None and sref.verified and not number_supported(sub_val, quote):
            sub_val = None  # model reported a number that isn't in its own quote
        if r.operator in (">=", "<=", "=") and r.value is not None and sub_val is not None and status != "unclear":
            passes, numeric_note = compare(r.operator, r.value, r.unit, sub_val, sub_unit)
            if passes is not None:
                code_status = "complies" if passes else "deviates"
                if code_status != status:
                    flags.append(ReviewFlag(code="model_code_disagreement", severity="warning",
                                            message=f"{r.req_id}: model said '{status}', unit-aware check says '{code_status}' ({numeric_note})"))
                    status, conf = code_status, 0.8
                else:
                    conf = 0.95
        elif status == "missing":
            conf = 0.75
        elif status == "unclear":
            conf = min(conf, 0.5)
        sub_txt = a.get("submitted_text") or (f"{sub_val:g} {sub_unit or ''}".strip() if sub_val is not None else None)
        item = ComplianceItem(
            req_id=r.req_id, section=r.section, parameter=r.parameter, requirement=r.text, status=status,
            criticality=r.criticality, submitted_value=sub_txt, explanation=expl.strip(), numeric_check=numeric_note,
            confidence=conf, spec_refs=r.refs, submittal_refs=[sref] if sref else [],
        )
        item.reviewer_comment = _comment(item, sref if sref and sref.verified else None)
        items.append(item)
    return items


def check_compliance(spec_path: str, submittal_paths: list[str], llm: Optional[LLM] = None) -> AgentResult:
    llm = llm or LLM()
    spec = load_document(spec_path)
    subs = [load_document(p) for p in submittal_paths]
    flags: list[ReviewFlag] = []
    reqs = _extract_requirements(llm, spec, flags)
    if not reqs:
        return AgentResult(agent="spec_compliance", run_id=run_id("sc"), confidence=0.0, needs_human_review=True,
                           review_reasons=["No verifiable requirements could be extracted from the spec."],
                           flags=flags, stats=llm.stats, inputs={"spec_path": spec_path, "submittal_paths": submittal_paths})
    items = _check(llm, reqs, subs, flags, spec)

    counts = {s: sum(1 for i in items if i.status == s) for s in ("complies", "deviates", "missing", "unclear")}
    crit_dev = [i for i in items if i.status == "deviates" and i.criticality in ("critical", "major")]
    crit_missing = [i for i in items if i.status == "missing" and i.criticality == "critical"]
    if crit_dev or crit_missing:
        action = "Revise and Resubmit"
    elif counts["deviates"] or counts["missing"] or counts["unclear"]:
        action = "Approved as Noted"
    else:
        action = "Approved"
    review: list[str] = []
    unclear = [i.req_id for i in items if i.status == "unclear"]
    if unclear:
        review.append(f"Engineer must resolve unclear items: {', '.join(unclear)}")
    if any(f.code == "model_code_disagreement" for f in flags):
        review.append("Model and unit-aware check disagreed on at least one item (code result used).")
    conf = round(sum(i.confidence for i in items) / len(items), 2)
    return AgentResult(
        agent="spec_compliance", run_id=run_id("sc"), confidence=conf,
        needs_human_review=bool(review) or conf < 0.7, review_reasons=review, flags=flags, stats=llm.stats,
        inputs={"spec_path": spec_path, "submittal_paths": submittal_paths},
        result={
            "recommended_action": action,
            "requires_approval": "Submittal action must be stamped by the engineer of record / reviewer.",
            "summary": {"requirements_checked": len(items), **counts,
                        "critical_or_major_deviations": [i.req_id for i in crit_dev],
                        "critical_missing": [i.req_id for i in crit_missing]},
            "items": [i.model_dump() for i in items],
            "reviewer_comments": [i.reviewer_comment for i in items if i.reviewer_comment],
        },
    )
