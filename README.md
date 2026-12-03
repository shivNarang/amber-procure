# Amber Procure: procurement specialists Amber can trust

**Kaya AI Grand Challenge, Track 03: Vertical Agents · Team LLM Wrapper (Shiv Narang, Tanishq Mandhane, IIT Bombay) · Students division.** This is a suite of procurement specialist agents served over **MCP**.
Each one does a single job deeply, returns structured JSON with **verified citations and confidence scores**, and hands its
output to the next agent.

| Specialist (MCP tool) | Job | Uses LLM |
|---|---|---|
| `level_bids` | Puts competing bids on one common scope, catches exclusions and buried qualifications, prices the gaps, and recommends an award | yes |
| `check_submittal_compliance` | Checks a supplier submittal against the spec line by line: complies / deviates / missing / unclear, citing **both** documents | yes |
| `assess_delivery_risk` | Links POs to the schedule, projects an arrival **range**, and ranks the items that will really delay the job, with actions | no (deterministic) |
| `describe_suite` | Self-description: formats, models, cost and latency, hand-offs | no |

Runs **fully private by default**: a local open-weight model (Qwen3-8B via Ollama), so no document, prompt or output
leaves the machine. Gemini or any OpenAI-compatible endpoint is one environment variable away.

```
level_bids ──recommended vendor──▶ check_submittal_compliance ──"Revise and Resubmit"──▶ assess_delivery_risk
 (who to award)                     (does what they sent meet spec?)                     (what that does to the schedule)
```

## Why you can trust it

LLMs are good at reading messy documents but can't be trusted on their own. So **the model reads, and the code checks**:

1. **Every quote is verified in code.** The model must copy a verbatim quote for every fact. `docs.locate()` finds that
   quote in the real document (tolerating whitespace and markdown differences) and returns the page and line, or the CSV row.
   If the quote isn't there, the claim is **dropped or downgraded to `unverified`/`unclear` and flagged**. It is never passed on.
2. **Every number is verified in code.** A price, lead time or rating must appear inside its own quote (`number_supported`).
3. **Every numeric comparison is done in code.** Comparisons are unit-aware: kA vs A, mm vs in, months vs years, tons vs kW, °F vs °C.
   If the model says "complies" for 65 kA against a 100 kA requirement, the code overrides it and records the disagreement.
4. **No invented numbers.** A scope gap is priced with the bidder's own adder, or with a *plug* equal to the median of the
   **other bidders' stated prices**, citing each one. If nobody priced the item, the gap stays `UNKNOWN` and goes to a person.
5. **Confidence and hand-off to people.** Every result carries `confidence`, `needs_human_review` and `review_reasons`.
   Awards and submittal actions always say `requires_approval`. Close calls, unpriced gaps, over-budget awards, stale
   vendor data and unlinked PO tags are flagged. The agent does not guess.
6. **Everything is logged.** Every tool call is logged to `runs/log.jsonl` and each full result is saved to `runs/<run_id>.json`.

## Quick start (about 2 minutes)

```bash
# 1. install uv (https://docs.astral.sh/uv/): brew install uv  or  curl -LsSf https://astral.sh/uv/install.sh | sh
git clone <this repo> && cd amber-procure
uv sync                                    # installs Python 3.12 and the dependencies
cp .env.example .env                       # default: local model via Ollama (see below); or a free Gemini key
brew install ollama && brew services start ollama && ollama pull qwen3:8b   # ~5 GB, one time

uv run pytest -q                           # offline tests (no key needed)
uv run python scripts/amber_demo.py        # mock Amber chains all specialists over MCP
uv run python eval/run_eval.py             # accuracy scorecard against the answer key
```

**No model installed?** `AMBER_LLM_PROVIDER=replay uv run python scripts/amber_demo.py` replays the recorded model
responses in `.cache/llm/`, so the full demo and eval run instantly and offline on the sample data.
`assess_delivery_risk` never needs a model. The demo also writes `runs/report.html`, a one-page review for the project manager.

### Connect it to an agent (Amber, Claude Desktop, Claude Code, any MCP client)

```jsonc
// stdio
{ "mcpServers": { "amber-procure": {
    "command": "uv", "args": ["--directory", "/path/to/amber-procure", "run", "amber-procure"] } } }
```
For HTTP, run `uv run amber-procure --http`, which serves Streamable HTTP at `http://127.0.0.1:8765/mcp`.
Claude Code: `claude mcp add amber-procure -- uv --directory /path/to/amber-procure run amber-procure`

### Private / offline deployment

```bash
ollama pull qwen3:8b
AMBER_LLM_PROVIDER=ollama AMBER_LLM_MODEL=qwen3:8b uv run amber-procure
```
Any OpenAI-compatible server (vLLM, LM Studio) also works: set `AMBER_LLM_PROVIDER=openai` and `OPENAI_BASE_URL`.

## Output format (shared by all specialists)

Every tool returns an `AgentResult` envelope (`src/amber_procure/schemas.py`):

```jsonc
{ "schema_version": "amber-procure/1.0", "agent": "spec_compliance", "run_id": "sc-…",
  "confidence": 0.86, "needs_human_review": true, "review_reasons": ["…"],
  "flags": [{"code": "model_code_disagreement", "severity": "warning", "message": "…", "refs": [...]}],
  "stats": {"provider": "ollama", "model": "qwen3:8b", "llm_calls": 2, "input_tokens": …, "latency_ms": …, "est_cost_usd": …},
  "result": { … agent-specific … } }
```
Every finding carries `SourceRef`s: `{doc_id, locator: "line 14" | "page 2, line 7" | "row 5", quote, verified}`.

## Accuracy

`eval/run_eval.py` scores each specialist against hand-labelled answer keys (`eval/*.truth.json`).

Two hand-labelled cases. **Project Beta (chillers) was written after the prompts were built for Project Alpha (switchgear)**,
to check that nothing is tuned to one example. The model is `qwen3:8b`, running locally.

| Metric | Project Alpha (switchgear) | Project Beta (chillers) |
|---|---|---|
| **Bid leveling:** scope-status accuracy (30 / 14 cells) | **100%** | **100%** |
| Base prices / leveled totals exact | 3/3 · 3/3 | 2/2 · 2/2 |
| Correct award · high-risk clauses found | ✅ · 2/2 | ✅ · 1/1 |
| **Compliance:** requirements found (recall) | 100% (19/19) | 100% (11/11) |
| Status accuracy (complies / deviates / missing) | **94.7%** | **90.9%** |
| Problems caught (deviation + missing recall) · precision | 83% · 100% | 100% · 83% |
| Correct submittal action | ✅ Revise & Resubmit | ✅ Revise & Resubmit |
| **Delivery risk:** top-3 risks · high-risk precision / recall | ✅ · 100% / 100% | n/a |
| **Citations verified against source** | 100% (78/78) | 100% (39/39) |

Remaining misses are judgment calls the answer key resolves strictly: "front accessible, rear against wall" against
"front and rear accessible"; and a factory-installed low-ambient kit against "no field-installed equipment".

What the verifier caught during development (all visible in `flags`):
- the model quoted the **spec's own text as submittal evidence** for e-coat and factory testing. The verifier
  re-classified both as `missing` instead of `complies`.
- the model said a 65 kA board "complies" with a 100 kA requirement. The unit-aware check overrode it.
- a switchboard line-up was nearly "plugged" with another bidder's $781,000 price. The plug guard (no plug larger than
  10% of a bid) stopped it, and a second focused pass then found the real quote.

## Models, cost and speed

| Specialist | Default model | LLM calls per run | Cold latency (M5 laptop, 16 GB) | Cost |
|---|---|---|---|---|
| `level_bids` | qwen3:8b (Ollama, local) | 1 per bid, plus 1 focused re-check per bid if needed | about 25–60 s per bid | $0 (local) |
| `check_submittal_compliance` | qwen3:8b (Ollama, local) | 1 per 14k characters of spec, plus 1 per 25 requirements | 2.5–6 min per spec section | $0 (local) |
| `assess_delivery_risk` | none (rule-based) | 0 | < 0.01 s | $0 |
| any, repeated input | response cache | 0 | milliseconds | $0 |

Using Gemini (`AMBER_LLM_PROVIDER=gemini`, free tier) is expected to be much faster, because these prompts are about
2–6k tokens in and 1–5k out. At paid Gemini 3.8 Flash rates ($0.75 / $3.75 per 1M tokens), a full package review costs
about **$0.05**. Every result reports its own `stats` (calls, tokens, latency, estimated cost). Gemini was overloaded (HTTP 503) on
the free tier while we built this, so the measured numbers above are from the local model. That is also the configuration
a data center owner who can't send documents to a public cloud would use.

## Data

All sample data is **synthetic and was written by the team**: Project Alpha (a data center), a 480 V switchboard package,
three bids, a spec section, a vendor submittal, a schedule and a PO log. Every company and product name is **fictional**
and labelled as such. The planted issues are in the answer key. No client data was used.

## Layout

```
src/amber_procure/
  server.py            MCP server (stdio / streamable HTTP) + call logging
  schemas.py           shared envelope and finding types
  docs.py              loaders (pdf/md/txt/csv) + quote locator (anti-hallucination core)
  llm.py               Gemini / Ollama / OpenAI-compatible / replay, with response cache and cost tracking
  units.py             unit-aware numeric comparison
  agents/bid_leveling.py, agents/spec_compliance.py, agents/delivery_risk.py
scripts/amber_demo.py  mock Amber orchestrator (MCP client) chaining the specialists
eval/                  answer keys + scorer
tests/                 offline tests with scripted LLM answers, including deliberate hallucinations
data/                  synthetic sample projects
```

## Limits

- Scanned PDFs need OCR first. Text PDFs, markdown, text and CSV are supported.
- Plugs are estimates from the other bids in the same set. With one bid there is nothing to compare, and the agent says so.
- Delivery risk uses rule-based projections, not a learned lead-time model. Its rules are listed in `agents/delivery_risk.py`.
