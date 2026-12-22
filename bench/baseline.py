"""Fetch and compare benchmark results against live baselines from modelspeeds.com."""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

DEFAULT_BASELINES_URL = "https://modelspeeds.com/data/models.json"
HOMEPAGE = "https://modelspeeds.com"


def load_baselines(url: str = DEFAULT_BASELINES_URL, file_path: Optional[str] = None) -> Dict[str, Any]:
    if file_path:
        return json.loads(Path(file_path).read_text(encoding="utf-8"))
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "llm-routing-bench/1.0.0 (+https://modelspeeds.com)"},
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))


def match_baseline_model(baselines: Dict[str, Any], model_id: str) -> Optional[Dict[str, Any]]:
    models = baselines.get("models", [])
    q = (model_id or "").strip().lower()
    if not q:
        return None
    for m in models:
        if q in (
            (m.get("openrouterId") or "").lower(),
            (m.get("slug") or "").lower(),
            (m.get("probeModelId") or "").lower(),
        ):
            return m
    # Strip provider prefix if present (e.g. "anthropic/claude-sonnet-5.6" -> "claude-sonnet-5-6")
    tail = q.split("/")[-1].replace(".", "-")
    for m in models:
        if (m.get("slug") or "").lower() == tail:
            return m
    return None


def _delta_pct(local: Optional[float], base: Optional[float]) -> Optional[float]:
    if local is None or base is None or base == 0:
        return None
    return round(((local - base) / base) * 100.0, 1)


def compare_results(results: Dict[str, Any], baselines: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    model_entries = results.get("models") or []
    if not model_entries and results.get("model"):
        model_entries = [results]

    for entry in model_entries:
        model_id = str(entry.get("model", ""))
        summary = entry.get("summary") or {}
        local_ttft = (summary.get("ttft_visible_ms") or {}).get("p50")
        local_ttfr = (summary.get("ttfr_reasoning_ms") or {}).get("p50")
        local_tps = (summary.get("tokens_per_sec") or {}).get("p50")
        local_cps = (summary.get("visible_chars_per_sec") or {}).get("p50")

        base = match_baseline_model(baselines, model_id)
        base_ttft = base.get("snapshotTtftMs") if base else None
        base_tps = base.get("tokensPerSec") if base else None
        base_slug = base.get("slug") if base else None

        rows.append(
            {
                "model": model_id,
                "baseline_slug": base_slug,
                "baseline_url": f"{HOMEPAGE}/models/{base_slug}" if base_slug else HOMEPAGE,
                "local_ttft_p50_ms": local_ttft,
                "local_ttfr_p50_ms": local_ttfr,
                "baseline_ttft_ms": base_ttft,
                "ttft_delta_pct": _delta_pct(local_ttft, base_ttft),
                "local_tps_p50": local_tps,
                "baseline_tps": base_tps,
                "tps_delta_pct": _delta_pct(local_tps, base_tps),
                "local_visible_cps_p50": local_cps,
                "baseline_price_blended": base.get("blendedPer1M") if base else None,
                "baseline_measured_at": base.get("measuredAt") if base else None,
            }
        )
    return rows


def render_markdown_comparison(rows: List[Dict[str, Any]], synced: Optional[str] = None) -> str:
    def fms(v: Optional[float]) -> str:
        return "-" if v is None else f"{v:.0f} ms"

    def ftps(v: Optional[float]) -> str:
        return "-" if v is None else f"{v:.1f} tok/s"

    def fcps(v: Optional[float]) -> str:
        return "-" if v is None else f"{v:.0f} ch/s"

    def fdelta(v: Optional[float], lower_good: bool) -> str:
        if v is None:
            return "-"
        sign = "+" if v > 0 else ""
        tag = ""
        if abs(v) >= 15:
            if (lower_good and v > 0) or (not lower_good and v < 0):
                tag = " (slower)"
            else:
                tag = " (faster)"
        return f"{sign}{v:.1f}%{tag}"

    lines = [
        "### LLM Routing Benchmark vs Live `modelspeeds.com` Baselines",
        "",
        "| Model | Local TTFT (p50) | Local TTFR (p50) | Baseline TTFT | TTFT Δ | Local Tok/s | Baseline Tok/s | Tok/s Δ | Visible ch/s |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        name = f"[`{r['model']}`]({r['baseline_url']})" if r["baseline_slug"] else f"`{r['model']}`"
        lines.append(
            f"| {name} | {fms(r['local_ttft_p50_ms'])} | {fms(r['local_ttfr_p50_ms'])} | "
            f"{fms(r['baseline_ttft_ms'])} | {fdelta(r['ttft_delta_pct'], True)} | "
            f"{ftps(r['local_tps_p50'])} | {ftps(r['baseline_tps'])} | "
            f"{fdelta(r['tps_delta_pct'], False)} | {fcps(r['local_visible_cps_p50'])} |"
        )
    lines.append("")
    sync_note = f" (feed synced `{synced}`)" if synced else ""
    lines.append(f"_Live reference telemetry from [{HOMEPAGE}]({HOMEPAGE}){sync_note}._")
    return "\n".join(lines)
