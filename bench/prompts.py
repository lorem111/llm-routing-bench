"""Curated deterministic prompt suite for LLM routing benchmarks."""

from __future__ import annotations

from typing import Dict, List

PROMPTS: Dict[str, Dict[str, object]] = {
    "short": {
        "name": "short",
        "description": "Low-output latency probe measuring pure routing overhead and TTFT.",
        "max_tokens": 128,
        "messages": [
            {
                "role": "user",
                "content": "Give a crisp 3-bullet summary of why HTTP/2 multiplexing improves API latency.",
            }
        ],
    },
    "reasoning": {
        "name": "reasoning",
        "description": "Multi-step problem designed to separate ttfr_reasoning_ms from ttft_visible_ms.",
        "max_tokens": 1024,
        "messages": [
            {
                "role": "user",
                "content": (
                    "Three servers handle requests in round-robin. Server A fails 2% of requests, "
                    "B fails 5%, and C fails 8%. What is the overall failure rate, and how much "
                    "does it drop if you remove C and split traffic 60/40 between A and B? "
                    "Show the exact math concisely."
                ),
            }
        ],
    },
    "coding": {
        "name": "coding",
        "description": "Sustained code generation probe for measuring steady-state visible streaming speed.",
        "max_tokens": 1024,
        "messages": [
            {
                "role": "user",
                "content": (
                    "Write a zero-dependency TypeScript sliding-window rate limiter class with "
                    "`allow(key: string): boolean`, automatic stale bucket cleanup, and a brief usage example."
                ),
            }
        ],
    },
    "json": {
        "name": "json",
        "description": "Structured JSON output probe without markdown fences.",
        "max_tokens": 512,
        "messages": [
            {
                "role": "system",
                "content": "Return valid minified JSON only. No markdown fences or prose.",
            },
            {
                "role": "user",
                "content": (
                    "Produce a JSON array of 6 major cloud regions with keys: "
                    "code, city, continent, typical_eu_rtt_ms."
                ),
            },
        ],
    },
}


def get_prompts(names: List[str]) -> List[Dict[str, object]]:
    if not names or names == ["all"]:
        return [PROMPTS[k] for k in ("short", "coding", "json")]
    out = []
    for n in names:
        key = n.strip().lower()
        if key not in PROMPTS:
            valid = ", ".join(sorted(PROMPTS.keys()))
            raise ValueError(f'Unknown prompt "{n}". Valid prompts: {valid}, all')
        out.append(PROMPTS[key])
    return out
