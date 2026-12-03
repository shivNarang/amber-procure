"""Unit-aware numeric comparison used to double-check LLM compliance verdicts.

The LLM extracts (value, unit) pairs; the comparison itself is done here in code so a
model can't talk itself into "65 kA complies with >= 100 kA".
"""

from __future__ import annotations

import re
from typing import Optional

# unit -> (dimension, factor to base unit)
_UNITS: dict[str, tuple[str, float]] = {
    "a": ("current", 1), "amp": ("current", 1), "amps": ("current", 1), "ka": ("current", 1e3),
    "kaic": ("current", 1e3), "ka rms": ("current", 1e3), "ka sym": ("current", 1e3),
    "v": ("voltage", 1), "vac": ("voltage", 1), "kv": ("voltage", 1e3),
    "w": ("power", 1), "kw": ("power", 1e3), "mw": ("power", 1e6), "hp": ("power", 745.7),
    "va": ("apparent", 1), "kva": ("apparent", 1e3), "mva": ("apparent", 1e6),
    "ton": ("cooling", 3516.85), "tons": ("cooling", 3516.85), "tr": ("cooling", 3516.85),
    "btu/h": ("cooling", 0.29307), "btuh": ("cooling", 0.29307), "mbh": ("cooling", 293.07),
    "kwr": ("cooling", 1e3),
    "mm": ("length", 1e-3), "cm": ("length", 1e-2), "m": ("length", 1), "in": ("length", 0.0254),
    "inch": ("length", 0.0254), "inches": ("length", 0.0254), "ft": ("length", 0.3048),
    "kg": ("mass", 1), "lb": ("mass", 0.453592), "lbs": ("mass", 0.453592),
    "db": ("sound", 1), "dba": ("sound", 1), "db(a)": ("sound", 1),
    "%": ("ratio", 1), "percent": ("ratio", 1),
    "hz": ("frequency", 1),
    "gpm": ("flow", 1), "l/s": ("flow", 15.8503),
    "kw/ton": ("efficiency", 1),
    "years": ("time", 1), "year": ("time", 1), "yr": ("time", 1), "months": ("time", 1 / 12),
    "weeks": ("time", 1 / 52), "days": ("time", 1 / 365),
    "psi": ("pressure", 1), "kpa": ("pressure", 0.145038),
    "ip": ("ingress", 1),
}


def _norm_unit(unit: Optional[str]) -> Optional[str]:
    if unit is None:
        return None
    u = unit.strip().lower().replace("°", "").replace(" ", " ")
    u = re.sub(r"\s+", " ", u)
    return u or None


def to_base(value: float, unit: Optional[str]) -> Optional[tuple[str, float]]:
    u = _norm_unit(unit)
    if u is None:
        return ("dimensionless", value)
    if u in ("c", "degc"):
        return ("temperature", value)
    if u in ("f", "degf"):
        return ("temperature", (value - 32) * 5 / 9)
    if u in _UNITS:
        dim, f = _UNITS[u]
        return dim, value * f
    return None


def compare(op: str, required: float, req_unit: Optional[str], actual: float, act_unit: Optional[str]) -> tuple[Optional[bool], str]:
    """Returns (passes, explanation). passes=None when units can't be reconciled."""
    r = to_base(required, req_unit)
    a = to_base(actual, act_unit)
    if (r is None or a is None) and _norm_unit(req_unit) == _norm_unit(act_unit):
        r, a = ("same", required), ("same", actual)  # identical (unlisted) units compare directly
    if r and a and {r[0], a[0]} == {"power", "cooling"}:
        r, a = ("cooling", r[1]), ("cooling", a[1])  # kW of refrigeration vs tons
    if r is None or a is None:
        return None, f"cannot compare units '{req_unit}' and '{act_unit}'"
    if r[0] != a[0] and "dimensionless" not in (r[0], a[0]):
        return None, f"unit mismatch: {req_unit} ({r[0]}) vs {act_unit} ({a[0]})"
    rv, av = r[1], a[1]
    tol = 1e-6 * max(abs(rv), 1)
    if op == ">=":
        ok = av >= rv - tol
    elif op == "<=":
        ok = av <= rv + tol
    elif op == "=":
        ok = abs(av - rv) <= max(tol, 0.005 * abs(rv))
    else:
        return None, f"operator '{op}' is not numeric"
    desc = f"submitted {actual:g} {act_unit or ''} {'meets' if ok else 'FAILS'} required {op} {required:g} {req_unit or ''}"
    return ok, re.sub(r"\s+", " ", desc).strip()
