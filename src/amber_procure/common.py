from __future__ import annotations

import re
import uuid
from typing import Any, Optional

_NUM = re.compile(r"(?<![\w.])\$?\s?(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?\s*(k|m|mm|million|thousand)?\b", re.I)


def run_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:10]}"


def numbers_in(text: str) -> list[float]:
    """All numbers mentioned in text, including $1.2M / 450k style shorthands."""
    out: list[float] = []
    for m in _NUM.finditer(text or ""):
        whole = m.group(1).replace(",", "")
        val = float(f"{whole}.{m.group(2)}" if m.group(2) else whole)
        mult = (m.group(3) or "").lower()
        out.append(val)
        if mult in ("k", "thousand"):
            out.append(val * 1e3)
        elif mult in ("m", "mm", "million"):
            out.append(val * 1e6)
    return out


def number_supported(value: Optional[float], quote: str) -> bool:
    if value is None:
        return True
    return any(abs(n - value) <= max(0.5, abs(value) * 1e-6) for n in numbers_in(quote))


def as_float(v: Any) -> Optional[float]:
    if v is None or v == "":
        return None
    if isinstance(v, (int, float)):
        return float(v)
    nums = numbers_in(str(v))
    return nums[0] if nums else None


def money(v: Optional[float]) -> str:
    return "unknown" if v is None else f"${v:,.0f}"
