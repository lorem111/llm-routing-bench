#!/usr/bin/env python3
"""
Example: Compare the same model across pinned OpenRouter providers and verify
which upstream provider actually served each response.

Usage:
  export OPENROUTER_API_KEY="sk-or-..."
  python3 examples/openrouter-pin-demo.py --model anthropic/claude-sonnet-5.6 --providers Anthropic "Google"
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bench.prompts import PROMPTS  # noqa: E402
from bench.runner import benchmark_model  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark pinned OpenRouter providers side-by-side.")
    parser.add_argument("--model", default="anthropic/claude-sonnet-5.6")
    parser.add_argument("--providers", nargs="+", default=["Anthropic", "Google"], help="Provider names to pin")
    parser.add_argument("--runs", type=int, default=2)
    args = parser.parse_args()

    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        print("Error: set OPENROUTER_API_KEY to run against OpenRouter.", file=sys.stderr)
        return 1

    prompt = PROMPTS["short"]
    print(f"Benchmarking {args.model} across pinned providers: {', '.join(args.providers)}\n")
    print(f"{'Pinned Provider':<24} {'Served By':<20} {'TTFR p50':>10} {'TTFT p50':>10} {'Vis ch/s':>10} {'OK':>6}")
    print("-" * 84)

    for provider in args.providers:
        res = benchmark_model(
            model=args.model,
            prompts=[prompt],
            runs=args.runs,
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key,
            provider_config={"only": [provider], "allow_fallbacks": False},
        )
        s = res["summary"]
        served = next((r.get("served_provider") for r in res["runs"] if r.get("served_provider")), "-")
        ttfr = "-" if s["ttfr_reasoning_ms"]["p50"] is None else f"{s['ttfr_reasoning_ms']['p50']:.0f}ms"
        ttft = "-" if s["ttft_visible_ms"]["p50"] is None else f"{s['ttft_visible_ms']['p50']:.0f}ms"
        cps = "-" if s["visible_chars_per_sec"]["p50"] is None else f"{s['visible_chars_per_sec']['p50']:.1f}"
        ok = f"{s['ok_count']}/{s['total_runs']}"
        print(f"{provider:<24} {served:<20} {ttfr:>10} {ttft:>10} {cps:>10} {ok:>6}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
