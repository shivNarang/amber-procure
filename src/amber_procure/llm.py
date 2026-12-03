"""Provider-agnostic JSON LLM client with a response cache.

Providers (env AMBER_LLM_PROVIDER):
  gemini  - Google Gemini API (free tier works). Needs GEMINI_API_KEY.
  ollama  - local open-weight models (fully offline / private deployment).
  openai  - any OpenAI-compatible endpoint (vLLM, LM Studio, OpenRouter, Groq...).
  replay  - only answer from the cache (no network, no key). Used for the demo/eval.

Every response is cached under .cache/llm keyed by (model, prompt), so reruns are
free and deterministic, and a recorded run can be replayed by anyone without a key.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Optional

import httpx

from .schemas import RunStats

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = Path(os.environ.get("AMBER_CACHE_DIR", ROOT / ".cache" / "llm"))

# USD per 1M tokens (input, output), paid tier. Free tier is $0.
PRICES = {
    "gemini-3.8-flash": (0.75, 3.75),
    "gemini-3.6-flash": (0.75, 3.75),
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.1-flash-lite": (0.25, 1.50),
}

FALLBACKS = {"gemini": "gemini-3.5-flash"}

DEFAULT_MODELS = {
    "gemini": "gemini-3.8-flash",
    "ollama": "qwen3:8b",
    "openai": "gpt-4o-mini",
    "replay": "qwen3:8b",  # the model whose responses are recorded in .cache/llm
}


class LLMError(RuntimeError):
    pass


def _load_dotenv() -> None:
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def parse_json(text: str) -> Any:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = min((i for i in (text.find("{"), text.find("[")) if i >= 0), default=-1)
        end = max(text.rfind("}"), text.rfind("]"))
        if start >= 0 and end > start:
            return json.loads(text[start : end + 1])
        raise


class LLM:
    def __init__(self, provider: Optional[str] = None, model: Optional[str] = None):
        _load_dotenv()
        self.provider = (provider or os.environ.get("AMBER_LLM_PROVIDER") or "ollama").lower()
        if self.provider not in DEFAULT_MODELS:
            raise LLMError(f"Unknown AMBER_LLM_PROVIDER '{self.provider}'")
        self.model = model or os.environ.get("AMBER_LLM_MODEL") or DEFAULT_MODELS[self.provider]
        self.stats = RunStats(provider=self.provider, model=self.model)
        self.timeout = float(os.environ.get("AMBER_LLM_TIMEOUT", "180"))

    # ------------------------------------------------------------------ public
    def json(self, system: str, user: str, *, temperature: float = 0.0) -> Any:
        key = hashlib.sha256(json.dumps([self.model, system, user, temperature]).encode()).hexdigest()[:32]
        cache_file = CACHE_DIR / f"{key}.json"
        if cache_file.exists() and os.environ.get("AMBER_LLM_CACHE", "on") != "off":
            self.stats.cache_hits += 1
            return json.loads(cache_file.read_text())["response"]
        if self.provider == "replay":
            raise LLMError(
                "replay mode: no cached response for this input. Set AMBER_LLM_PROVIDER=gemini "
                "(free key from https://aistudio.google.com/apikey) or ollama to run on new documents."
            )
        t0 = time.perf_counter()
        text, tin, tout, used = self._call_with_retry(system, user, temperature)
        self.stats.latency_ms += int((time.perf_counter() - t0) * 1000)
        self.stats.llm_calls += 1
        self.stats.input_tokens += tin
        self.stats.output_tokens += tout
        pin, pout = PRICES.get(used, (0.0, 0.0))
        self.stats.est_cost_usd = round(self.stats.est_cost_usd + tin / 1e6 * pin + tout / 1e6 * pout, 5)
        if used != self.model and used not in self.stats.model:
            self.stats.model += f" (+fallback {used})"
        try:
            data = parse_json(text)
        except json.JSONDecodeError as e:
            raise LLMError(f"Model returned invalid JSON: {text[:300]}") from e
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps({"model": used, "response": data}, indent=1))
        return data

    # ------------------------------------------------------------------ providers
    def _call_with_retry(self, system: str, user: str, temperature: float) -> tuple[str, int, int, str]:
        """Retry transient errors, then fall back to other models, then (optionally) to a local Ollama model.
        Returns (text, input_tokens, output_tokens, model_actually_used)."""
        fallbacks = [m.strip() for m in os.environ.get("AMBER_LLM_FALLBACK_MODELS", FALLBACKS.get(self.provider, "")).split(",") if m.strip()]
        chain = [(self.provider, m) for m in [self.model] + [m for m in fallbacks if m != self.model]]
        local = os.environ.get("AMBER_LOCAL_FALLBACK", "qwen3:8b")
        if self.provider != "ollama" and local and local.lower() != "off":
            chain.append(("ollama", local))
        last: Exception | None = None
        for provider, model in chain:
            delay = 3.0
            for attempt in range(3):
                try:
                    text, tin, tout = getattr(self, f"_{provider}")(system, user, temperature, model)
                    return text, tin, tout, model
                except httpx.HTTPStatusError as e:
                    code = e.response.status_code
                    transient = code in (429, 500, 502, 503, 504) or (code == 404 and not e.response.text.strip())
                    last = LLMError(f"{provider}/{model} HTTP {code}: {e.response.text[:300]}")
                    if not transient:
                        if provider == self.provider and model == self.model:
                            raise last from e
                        break
                    time.sleep(delay)
                    delay = min(delay * 2, 20)
                except httpx.TransportError as e:
                    last = LLMError(f"{provider} unreachable: {e}")
                    break
        raise last or LLMError("retries exhausted")

    def _gemini(self, system: str, user: str, temperature: float, model: str) -> tuple[str, int, int]:
        key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise LLMError("GEMINI_API_KEY is not set (free key: https://aistudio.google.com/apikey)")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        body = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {"temperature": temperature, "responseMimeType": "application/json"},
        }
        r = httpx.post(url, json=body, headers={"x-goog-api-key": key}, timeout=self.timeout)
        r.raise_for_status()
        data = r.json()
        cands = data.get("candidates") or []
        if not cands:
            raise LLMError(f"Gemini returned no candidates: {json.dumps(data)[:400]}")
        parts = cands[0].get("content", {}).get("parts", [])
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        usage = data.get("usageMetadata", {})
        out_tokens = usage.get("candidatesTokenCount", 0) + usage.get("thoughtsTokenCount", 0)
        return text, usage.get("promptTokenCount", 0), out_tokens

    def _ollama(self, system: str, user: str, temperature: float, model: str) -> tuple[str, int, int]:
        base = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
        body = {
            "model": model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "format": "json",
            "think": False,
            "stream": False,
            "options": {"temperature": temperature, "num_ctx": int(os.environ.get("OLLAMA_NUM_CTX", "16384"))},
        }
        r = httpx.post(f"{base}/api/chat", json=body, timeout=self.timeout)
        r.raise_for_status()
        d = r.json()
        return d["message"]["content"], d.get("prompt_eval_count", 0), d.get("eval_count", 0)

    def _openai(self, system: str, user: str, temperature: float, model: str) -> tuple[str, int, int]:
        base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        key = os.environ.get("OPENAI_API_KEY", "")
        body = {
            "model": model,
            "temperature": temperature,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        r = httpx.post(
            f"{base}/chat/completions", json=body, headers={"Authorization": f"Bearer {key}"}, timeout=self.timeout
        )
        r.raise_for_status()
        d = r.json()
        u = d.get("usage", {})
        return d["choices"][0]["message"]["content"], u.get("prompt_tokens", 0), u.get("completion_tokens", 0)
