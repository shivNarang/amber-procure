"""Render AgentResult JSON into one self-contained HTML page a procurement manager can read.

Usage: uv run python -m amber_procure.report runs/bl-xxx.json runs/sc-xxx.json runs/dr-xxx.json -o runs/report.html
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
from typing import Any

CSS = """
:root{--ink:#1d2330;--mute:#6b7280;--line:#e5e7eb;--bg:#f7f7f5;--ok:#1f7a4d;--bad:#b42318;--warn:#b54708;--card:#fff}
*{box-sizing:border-box}body{margin:0;font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;color:var(--ink);background:var(--bg)}
main{max-width:1100px;margin:0 auto;padding:32px 20px 80px}h1{font-size:26px;margin:0 0 4px}h2{font-size:19px;margin:36px 0 10px}
.sub{color:var(--mute);margin-bottom:18px}.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:18px 20px;margin:12px 0}
table{width:100%;border-collapse:collapse;font-size:14px}th,td{text-align:left;padding:7px 8px;border-bottom:1px solid var(--line);vertical-align:top}
th{font-weight:600;color:var(--mute);font-size:12px;text-transform:uppercase;letter-spacing:.03em}td.num{text-align:right;font-variant-numeric:tabular-nums}
.pill{display:inline-block;padding:1px 8px;border-radius:99px;font-size:12px;font-weight:600}
.complies,.included,.low{background:#e7f5ee;color:var(--ok)}.deviates,.excluded,.critical,.unverified{background:#fdecea;color:var(--bad)}
.missing,.unclear,.not_mentioned,.high,.medium,.optional_adder{background:#fff4e5;color:var(--warn)}
.cite{color:var(--mute);font-size:12px}.cite q{font-style:italic}.rec{border-left:4px solid var(--ok)}.review{border-left:4px solid var(--warn)}
.kpis{display:flex;gap:12px;flex-wrap:wrap}.kpi{flex:1;min-width:150px}.kpi b{display:block;font-size:22px}.kpi span{color:var(--mute);font-size:13px}
ul{margin:6px 0;padding-left:20px}td.nw{white-space:nowrap}.meta{color:var(--mute);font-size:12px}
"""


def e(x: Any) -> str:
    return html.escape("" if x is None else str(x))


def clip(text: Any, n: int) -> str:
    """Shorten at a word boundary, with an ellipsis, never mid-word."""
    t = "" if text is None else str(text)
    if len(t) <= n:
        return t
    cut = t[:n].rsplit(" ", 1)[0].rstrip(",;:·-")
    return cut + "…"


def money(v: Any) -> str:
    return "unknown" if v is None else f"${v:,.0f}"


def cite(refs: list[dict]) -> str:
    out = []
    for r in refs[:2]:
        mark = "" if r.get("verified") else " ⚠ unverified"
        out.append(f'<div class="cite">{e(r["doc_id"])} · {e(r["locator"])}{mark}: <q>{e(clip(r["quote"], 160))}</q></div>')
    return "".join(out)


def meta(r: dict) -> str:
    st = r.get("stats") or {}
    model = f'{st.get("provider")}/{st.get("model")}' if st else "rule-based (no LLM)"
    return (f'<div class="meta">run {e(r["run_id"])} · {e(model)} · confidence {r["confidence"]} · '
            f'{st.get("llm_calls", 0)} LLM calls · {st.get("latency_ms", 0) / 1000:.1f}s · ~${st.get("est_cost_usd", 0)}</div>')


def review_box(r: dict) -> str:
    items = r.get("review_reasons", []) + [f'{f["code"]}: {f["message"]}' for f in r.get("flags", []) if f["severity"] != "info"]
    if not items:
        return ""
    return '<div class="card review"><b>Needs a person</b><ul>' + "".join(f"<li>{e(i)}</li>" for i in items[:12]) + "</ul></div>"


def bids_section(r: dict) -> str:
    res = r["result"]
    rec = res["recommendation"]
    h = ["<h2>1 · Bid leveling</h2>", meta(r)]
    h.append(f'<div class="card rec"><b>Recommend award to {e(rec["vendor"])}</b> at {money(rec["leveled_total"])} leveled '
             f'(confidence {rec["confidence"]})<ul>' + "".join(f"<li>{e(x)}</li>" for x in rec["reasons"]) + "</ul>"
             f'<div class="meta">{e(res.get("requires_approval", ""))}</div></div>')
    bids = res["bids"]
    h.append('<div class="card"><table><tr><th>Scope item</th>' + "".join(f"<th>{e(b['vendor'])}</th>" for b in bids) + "</tr>")
    for row in res["scope_matrix"]:
        h.append(f"<tr><td>{e(row['scope_id'])} {e(row['description'])}</td>")
        for b in bids:
            c = next(c for c in b["scope"] if c["scope_id"] == row["scope_id"])
            adj = "" if c["status"] == "included" else f'<div class="cite">+{money(c["adjustment"])} {e(c["adjustment_basis"])}</div>'
            own = [x for x in c["refs"] if x["doc_id"] == b["doc_id"]]
            h.append(f'<td><span class="pill {e(c["status"])}">{e(c["status"].replace("_", " "))}</span>{adj}{cite(own[:1])}</td>')
        h.append("</tr>")
    for label, key, fmt in (("Base price", "base_price", money), ("Leveled total", "leveled_total", money)):
        h.append(f"<tr><th>{label}</th>" + "".join(f'<td class="num"><b>{fmt(b[key])}</b></td>' for b in bids) + "</tr>")
    h.append("<tr><th>Lead time</th>" + "".join(
        f'<td>{e(b["lead_time_weeks_min"])}–{e(b["lead_time_weeks_max"])} wk'
        + (' <span class="pill critical">too slow</span>' if b["meets_schedule"] is False else "") + "</td>" for b in bids) + "</tr>")
    h.append("</table></div>")
    q = [(b["vendor"], x) for b in bids for x in b["qualifications"] if x["risk"] in ("high", "medium")]
    if q:
        h.append('<div class="card"><b>Commercial qualifications to negotiate</b><table>')
        for v, x in q:
            h.append(f'<tr><td>{e(v)}</td><td><span class="pill {e(x["risk"])}">{e(x["risk"])}</span></td><td>{e(x["text"])}{cite(x["refs"])}</td></tr>')
        h.append("</table></div>")
    return "".join(h) + review_box(r)


def compliance_section(r: dict) -> str:
    res = r["result"]
    sm = res["summary"]
    h = ["<h2>2 · Submittal compliance</h2>", meta(r)]
    h.append(f'<div class="card kpis"><div class="kpi"><b>{e(res["recommended_action"])}</b><span>recommended action</span></div>'
             f'<div class="kpi"><b>{sm["requirements_checked"]}</b><span>requirements checked</span></div>'
             f'<div class="kpi"><b style="color:var(--bad)">{sm["deviates"]}</b><span>deviate</span></div>'
             f'<div class="kpi"><b style="color:var(--warn)">{sm["missing"] + sm["unclear"]}</b><span>missing / unclear</span></div></div>')
    h.append('<div class="card"><table><tr><th>Spec</th><th>Requirement</th><th>Status</th><th>Submitted</th><th>Evidence</th></tr>')
    order = {"deviates": 0, "missing": 1, "unclear": 2, "complies": 3}
    for i in sorted(res["items"], key=lambda i: (order[i["status"]], i["section"])):
        chk = f'<div class="cite">code check: {e(i["numeric_check"])}</div>' if i.get("numeric_check") else ""
        h.append(f'<tr><td>{e(i["section"])}</td><td><b>{e(i["parameter"])}</b><div class="cite">{e(clip(i["requirement"], 160))}</div></td>'
                 f'<td><span class="pill {e(i["status"])}">{e(i["status"])}</span><div class="cite">{e(i["criticality"])} · conf {i["confidence"]}</div></td>'
                 f'<td>{e(i["submitted_value"] or "—")}{chk}</td><td>{cite(i["spec_refs"][:1])}{cite(i["submittal_refs"][:1])}</td></tr>')
    h.append("</table></div>")
    if res.get("reviewer_comments"):
        h.append('<div class="card"><b>Draft reviewer comments</b><ol>' + "".join(f"<li>{e(c)}</li>" for c in res["reviewer_comments"]) + "</ol></div>")
    return "".join(h) + review_box(r)


def risk_section(r: dict) -> str:
    res = r["result"]
    h = ["<h2>3 · Delivery risk</h2>", meta(r), f'<div class="meta">{e(res.get("method", ""))}</div>']
    h.append('<div class="card"><table><tr><th>#</th><th>Item</th><th>Risk</th><th>Need on site</th><th>Arrival range</th><th class="num">Slack</th><th>Why · what to do</th></tr>')
    for i in res["items"]:
        rng_html = " →<br>".join(e(x) for x in i["arrival_range"]) if i["arrival_range"] else "unknown"
        slack = "?" if i["slack_days"] is None else f'{i["slack_days"]} d'
        h.append(f'<tr><td>{i["rank"]}</td><td><b>{e(i["equipment_tag"])}</b><div class="cite">{e(i["item"])} · {e(i["vendor"])} · {e(i["po_number"])}</div></td>'
                 f'<td><span class="pill {e(i["risk_level"])}">{e(i["risk_level"])}</span><div class="cite">score {i["risk_score"]} · conf {i["confidence"]}</div></td>'
                 f'<td class="nw">{e(i["need_on_site"] or "?")}</td><td class="nw">{rng_html}</td><td class="num nw">{slack}</td>'
                 f'<td>{e(i["drivers"][0] if i["drivers"] else "")}<div class="cite">→ {e(i["recommended_actions"][0])}</div>{cite(i["refs"][:2])}</td></tr>')
    h.append("</table></div>")
    return "".join(h) + review_box(r)


def render(results: list[dict], title: str = "Amber Procure · package review") -> str:
    body = [f"<h1>{e(title)}</h1><div class='sub'>Every finding links to the document, line or row it came from. "
            "Quotes are verified against the source by code; anything unverified is marked ⚠ and sent for review.</div>"]
    for r in results:
        body.append({"bid_leveling": bids_section, "spec_compliance": compliance_section,
                     "delivery_risk": risk_section}.get(r.get("agent"), lambda _: "")(r))
    return f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{e(title)}</title><style>{CSS}</style></head><body><main>{''.join(body)}</main></body></html>"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="+")
    ap.add_argument("-o", "--out", default="runs/report.html")
    ap.add_argument("--title", default="Amber Procure · package review")
    a = ap.parse_args()
    res = [json.loads(Path(p).read_text()) for p in a.results]
    Path(a.out).write_text(render(res, a.title))
    print(a.out)


if __name__ == "__main__":
    main()
