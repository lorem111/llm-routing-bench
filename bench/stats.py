"""Summary statistics helpers (stdlib only)."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence


def percentile(values: Sequence[float], pct: float) -> Optional[float]:
    if not values:
        return None
    s = sorted(values)
    if len(s) == 1:
        return round(s[0], 2)
    rank = (pct / 100.0) * (len(s) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return round(s[lo], 2)
    frac = rank - lo
    return round(s[lo] + (s[hi] - s[lo]) * frac, 2)


def summarize(values: Sequence[Optional[float]]) -> Dict[str, Optional[float]]:
    clean: List[float] = [float(v) for v in values if v is not None and math.isfinite(v)]
    if not clean:
        return {"count": 0, "min": None, "p50": None, "mean": None, "p95": None, "max": None, "stddev": None}
    mean = sum(clean) / len(clean)
    var = sum((x - mean) ** 2 for x in clean) / len(clean)
    return {
        "count": len(clean),
        "min": round(min(clean), 2),
        "p50": percentile(clean, 50),
        "mean": round(mean, 2),
        "p95": percentile(clean, 95),
        "max": round(max(clean), 2),
        "stddev": round(math.sqrt(var), 2),
    }


def aggregate_runs(runs: Sequence[Dict[str, object]]) -> Dict[str, object]:
    ok = [r for r in runs if not r.get("error")]
    return {
        "total_runs": len(runs),
        "ok_count": len(ok),
        "error_count": len(runs) - len(ok),
        "ttfr_reasoning_ms": summarize([r.get("ttfr_reasoning_ms") for r in ok]),  # type: ignore[arg-type]
        "ttft_visible_ms": summarize([r.get("ttft_visible_ms") for r in ok]),  # type: ignore[arg-type]
        "thinking_duration_ms": summarize([r.get("thinking_duration_ms") for r in ok]),  # type: ignore[arg-type]
        "total_ms": summarize([r.get("total_ms") for r in ok]),  # type: ignore[arg-type]
        "visible_chars_per_sec": summarize([r.get("visible_chars_per_sec") for r in ok]),  # type: ignore[arg-type]
        "tokens_per_sec": summarize([r.get("tokens_per_sec") for r in ok]),  # type: ignore[arg-type]
    }
