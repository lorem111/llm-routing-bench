#!/usr/bin/env python3
"""
CLI runner for llm-routing-bench.

Supports any OpenAI-compatible streaming Chat Completions endpoint (OpenRouter,
OpenAI, Anthropic gateways, vLLM, llama.cpp, LiteLLM, etc.) with reasoning-token
separation and optional OpenRouter provider pinning.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

from bench import __version__
from bench.baseline import compare_results, load_baselines, render_markdown_comparison
from bench.prompts import get_prompts
from bench.sse import parse_sse_lines
from bench.stats import aggregate_runs


def run_single(
    base_url: str,
    api_key: Optional[str],
    model: str,
    prompt: Dict[str, Any],
    temperature: float = 0.0,
    max_tokens: Optional[int] = None,
    provider_config: Optional[Dict[str, Any]] = None,
    extra_headers: Optional[Dict[str, str]] = None,
    timeout: float = 120.0,
    include_usage: bool = True,
) -> Dict[str, Any]:
    endpoint = base_url.rstrip("/")
    if not endpoint.endswith("/chat/completions"):
        endpoint = f"{endpoint}/chat/completions"

    body: Dict[str, Any] = {
        "model": model,
        "messages": prompt["messages"],
        "temperature": temperature,
        "max_tokens": max_tokens or prompt["max_tokens"],
        "stream": True,
    }
    if include_usage:
        body["stream_options"] = {"include_usage": True}
    if provider_config:
        body["provider"] = provider_config

    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        "User-Agent": f"llm-routing-bench/{__version__} (+https://modelspeeds.com)",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if "openrouter.ai" in endpoint:
        headers.setdefault("HTTP-Referer", "https://modelspeeds.com")
        headers.setdefault("X-Title", "llm-routing-bench")
    if extra_headers:
        headers.update(extra_headers)

    req = urllib.request.Request(
        endpoint,
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
        method="POST",
    )

    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            hdr_provider = resp.headers.get("x-openrouter-provider") or resp.headers.get("x-provider")
            metrics = parse_sse_lines(resp, start_time=t0, header_provider=hdr_provider)
            d = metrics.to_dict()
            d["prompt"] = prompt["name"]
            d["http_status"] = resp.status
            return d
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")[:300]
        return {
            "prompt": prompt["name"],
            "http_status": exc.code,
            "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "error": f"HTTP {exc.code}: {err_body}",
        }
    except Exception as exc:
        return {
            "prompt": prompt["name"],
            "http_status": None,
            "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "error": str(exc),
        }


def benchmark_model(
    model: str,
    prompts: List[Dict[str, Any]],
    runs: int,
    base_url: str,
    api_key: Optional[str],
    provider_config: Optional[Dict[str, Any]] = None,
    max_tokens: Optional[int] = None,
    warmup: int = 0,
    timeout: float = 120.0,
    include_usage: bool = True,
) -> Dict[str, Any]:
    for _ in range(warmup):
        run_single(
            base_url=base_url,
            api_key=api_key,
            model=model,
            prompt=prompts[0],
            max_tokens=32,
            provider_config=provider_config,
            timeout=timeout,
            include_usage=include_usage,
        )

    results: List[Dict[str, Any]] = []
    for run_idx in range(runs):
        for prompt in prompts:
            r = run_single(
                base_url=base_url,
                api_key=api_key,
                model=model,
                prompt=prompt,
                max_tokens=max_tokens,
                provider_config=provider_config,
                timeout=timeout,
                include_usage=include_usage,
            )
            r["run_index"] = run_idx + 1
            results.append(r)

    return {
        "model": model,
        "provider_pin": provider_config,
        "summary": aggregate_runs(results),
        "runs": results,
    }


def _fmt_ms(v: Optional[float]) -> str:
    return "-" if v is None else f"{v:.0f}ms"


def _fmt_rate(v: Optional[float], unit: str) -> str:
    return "-" if v is None else f"{v:.1f} {unit}"


def print_summary_table(payload: Dict[str, Any]) -> None:
    print(f"llm-routing-bench v{__version__}  endpoint={payload['base_url']}")
    print("")
    print(f"{'Model':<34} {'TTFR p50':>10} {'TTFT p50':>10} {'TTFT p95':>10} {'Vis ch/s':>10} {'Tok/s':>10} {'OK':>6}")
    print("-" * 96)
    for entry in payload["models"]:
        s = entry["summary"]
        ttfr = s["ttfr_reasoning_ms"]["p50"]
        ttft50 = s["ttft_visible_ms"]["p50"]
        ttft95 = s["ttft_visible_ms"]["p95"]
        cps = s["visible_chars_per_sec"]["p50"]
        tps = s["tokens_per_sec"]["p50"]
        ok = f"{s['ok_count']}/{s['total_runs']}"
        print(
            f"{entry['model']:<34} {_fmt_ms(ttfr):>10} {_fmt_ms(ttft50):>10} "
            f"{_fmt_ms(ttft95):>10} {_fmt_rate(cps, 'c/s'):>10} {_fmt_rate(tps, 't/s'):>10} {ok:>6}"
        )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="llm-routing-bench",
        description="Reproducible LLM TTFT & streaming throughput benchmark harness with reasoning-token separation.",
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    p.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "https://openrouter.ai/api/v1"))
    p.add_argument("--api-key-env", default="OPENROUTER_API_KEY", help="Env var holding the API key (default: OPENROUTER_API_KEY)")
    p.add_argument("--models", required=True, nargs="+", help="One or more model IDs to benchmark")
    p.add_argument("--prompts", default="short,coding", help="Comma-separated prompt names (short,reasoning,coding,json,all)")
    p.add_argument("--runs", type=int, default=3, help="Iterations per prompt (default: 3)")
    p.add_argument("--warmup", type=int, default=0, help="Warmup requests per model (default: 0)")
    p.add_argument("--max-tokens", type=int, default=None, help="Override max_tokens across prompts")
    p.add_argument("--provider-config", default=None, help="Path to JSON file for OpenRouter `provider` routing object")
    p.add_argument("--provider-only", default=None, help="Comma-separated OpenRouter provider slugs to pin (shortcut)")
    p.add_argument("--no-usage", action="store_true", help="Omit stream_options.include_usage for older endpoints")
    p.add_argument("--timeout", type=float, default=120.0, help="Per-request timeout in seconds")
    p.add_argument("--out", default=None, help="Write JSON results to file")
    p.add_argument("--compare-baselines", action="store_true", help="Compare against live https://modelspeeds.com baselines")
    p.add_argument("--baselines-url", default="https://modelspeeds.com/data/models.json")
    p.add_argument("--baselines-file", default=None)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    prompts = get_prompts([p.strip() for p in args.prompts.split(",") if p.strip()])

    provider_config: Optional[Dict[str, Any]] = None
    if args.provider_config:
        provider_config = json.loads(Path(args.provider_config).read_text(encoding="utf-8"))
    elif args.provider_only:
        provider_config = {
            "only": [s.strip() for s in args.provider_only.split(",") if s.strip()],
            "allow_fallbacks": False,
        }

    api_key = os.environ.get(args.api_key_env) or os.environ.get("OPENAI_API_KEY")

    model_results = []
    for model in args.models:
        model_results.append(
            benchmark_model(
                model=model,
                prompts=prompts,
                runs=args.runs,
                base_url=args.base_url,
                api_key=api_key,
                provider_config=provider_config,
                max_tokens=args.max_tokens,
                warmup=args.warmup,
                timeout=args.timeout,
                include_usage=not args.no_usage,
            )
        )

    payload: Dict[str, Any] = {
        "schema_version": "1.0",
        "tool": "llm-routing-bench",
        "tool_version": __version__,
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        "base_url": args.base_url,
        "prompts": [p["name"] for p in prompts],
        "runs_per_prompt": args.runs,
        "models": model_results,
    }

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print_summary_table(payload)

    if args.compare_baselines:
        print("")
        baselines = load_baselines(url=args.baselines_url, file_path=args.baselines_file)
        rows = compare_results(payload, baselines)
        print(render_markdown_comparison(rows, synced=baselines.get("lastSynced")))

    total_ok = sum(m["summary"]["ok_count"] for m in model_results)
    return 0 if total_ok > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
