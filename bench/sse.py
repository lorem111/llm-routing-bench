"""
SSE parser for OpenAI / OpenRouter / vLLM / DeepSeek streaming completions
with strict separation of reasoning tokens vs visible user-facing content.

Key metrics:
  - ttfr_reasoning_ms: time from request start to first reasoning/thinking token
  - ttft_visible_ms:   time from request start to first visible content token
  - thinking_duration_ms: ttft_visible_ms - ttfr_reasoning_ms (if both present)
  - visible_chars_per_sec: visible_chars / ((total_ms - ttft_visible_ms) / 1000)
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple


def _extract_text_parts(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: List[str] = []
        for item in value:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                t = item.get("text")
                if isinstance(t, str):
                    parts.append(t)
        return "".join(parts)
    return ""


def extract_delta_tokens(payload: Dict[str, Any]) -> Tuple[str, str]:
    """Return (reasoning_text, visible_text) from a single parsed SSE JSON event."""
    choices = payload.get("choices") or []
    if not choices or not isinstance(choices, list):
        return "", ""
    delta = choices[0].get("delta") or {}
    if not isinstance(delta, dict):
        return "", ""

    reasoning_parts: List[str] = []
    for key in ("reasoning", "reasoning_content", "thinking"):
        val = delta.get(key)
        if isinstance(val, str) and val:
            reasoning_parts.append(val)

    details = delta.get("reasoning_details")
    if isinstance(details, list):
        for entry in details:
            if isinstance(entry, dict):
                txt = entry.get("text") or entry.get("summary")
                if isinstance(txt, str) and txt:
                    reasoning_parts.append(txt)

    visible_text = _extract_text_parts(delta.get("content"))
    return "".join(reasoning_parts), visible_text


def extract_usage(payload: Dict[str, Any]) -> Dict[str, Optional[int]]:
    usage = payload.get("usage")
    if not isinstance(usage, dict):
        return {}
    out: Dict[str, Optional[int]] = {}
    if isinstance(usage.get("prompt_tokens"), int):
        out["prompt_tokens"] = usage["prompt_tokens"]
    if isinstance(usage.get("completion_tokens"), int):
        out["completion_tokens"] = usage["completion_tokens"]
    details = usage.get("completion_tokens_details")
    if isinstance(details, dict) and isinstance(details.get("reasoning_tokens"), int):
        out["reasoning_tokens"] = details["reasoning_tokens"]
    elif isinstance(usage.get("reasoning_tokens"), int):
        out["reasoning_tokens"] = usage["reasoning_tokens"]
    return out


@dataclass
class StreamMetrics:
    ttfr_reasoning_ms: Optional[float] = None
    ttft_visible_ms: Optional[float] = None
    first_chunk_ms: Optional[float] = None
    total_ms: float = 0.0
    reasoning_chars: int = 0
    visible_chars: int = 0
    chunk_count: int = 0
    finish_reason: Optional[str] = None
    served_provider: Optional[str] = None
    served_model: Optional[str] = None
    usage: Dict[str, Optional[int]] = field(default_factory=dict)
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        thinking_ms: Optional[float] = None
        if self.ttfr_reasoning_ms is not None and self.ttft_visible_ms is not None:
            thinking_ms = round(max(0.0, self.ttft_visible_ms - self.ttfr_reasoning_ms), 2)

        visible_stream_ms: Optional[float] = None
        visible_chars_per_sec: Optional[float] = None
        if self.ttft_visible_ms is not None and self.visible_chars > 0:
            visible_stream_ms = max(0.0, self.total_ms - self.ttft_visible_ms)
            if visible_stream_ms > 0:
                visible_chars_per_sec = round(self.visible_chars / (visible_stream_ms / 1000.0), 2)

        reasoning_chars_per_sec: Optional[float] = None
        if self.ttfr_reasoning_ms is not None and self.reasoning_chars > 0:
            r_end = self.ttft_visible_ms if self.ttft_visible_ms is not None else self.total_ms
            r_window_ms = max(0.0, r_end - self.ttfr_reasoning_ms)
            if r_window_ms > 0:
                reasoning_chars_per_sec = round(self.reasoning_chars / (r_window_ms / 1000.0), 2)

        e2e_visible_cps: Optional[float] = None
        if self.total_ms > 0 and self.visible_chars > 0:
            e2e_visible_cps = round(self.visible_chars / (self.total_ms / 1000.0), 2)

        comp_tokens = self.usage.get("completion_tokens")
        reas_tokens = self.usage.get("reasoning_tokens") or 0
        tokens_per_sec: Optional[float] = None
        tokens_estimated = False
        if self.total_ms > 0:
            if isinstance(comp_tokens, int) and comp_tokens > 0:
                vis_tok = max(comp_tokens - reas_tokens, 0)
                stream_s = (visible_stream_ms or self.total_ms) / 1000.0
                if vis_tok > 0 and stream_s > 0:
                    tokens_per_sec = round(vis_tok / stream_s, 2)
                elif self.total_ms > 0:
                    tokens_per_sec = round(comp_tokens / (self.total_ms / 1000.0), 2)
            elif visible_chars_per_sec is not None:
                tokens_per_sec = round(visible_chars_per_sec / 4.0, 2)
                tokens_estimated = True

        return {
            "ttfr_reasoning_ms": _r(self.ttfr_reasoning_ms),
            "ttft_visible_ms": _r(self.ttft_visible_ms),
            "first_chunk_ms": _r(self.first_chunk_ms),
            "thinking_duration_ms": thinking_ms,
            "total_ms": _r(self.total_ms),
            "reasoning_chars": self.reasoning_chars,
            "visible_chars": self.visible_chars,
            "reasoning_chars_per_sec": reasoning_chars_per_sec,
            "visible_chars_per_sec": visible_chars_per_sec,
            "end_to_end_visible_chars_per_sec": e2e_visible_cps,
            "tokens_per_sec": tokens_per_sec,
            "tokens_estimated": tokens_estimated,
            "chunk_count": self.chunk_count,
            "finish_reason": self.finish_reason,
            "served_provider": self.served_provider,
            "served_model": self.served_model,
            "usage": self.usage,
            "error": self.error,
        }


def _r(val: Optional[float]) -> Optional[float]:
    return None if val is None else round(val, 2)


def parse_sse_lines(
    lines: Iterable[bytes],
    start_time: Optional[float] = None,
    clock: Callable[[], float] = time.perf_counter,
    header_provider: Optional[str] = None,
) -> StreamMetrics:
    """
    Parse an iterable of raw SSE byte lines, recording exact monotonic timings
    for reasoning tokens vs visible output tokens.
    """
    t0 = clock() if start_time is None else start_time
    m = StreamMetrics(served_provider=header_provider)
    data_buf: List[str] = []

    def process_event(raw_data: str) -> bool:
        payload_str = raw_data.strip()
        if not payload_str:
            return False
        if payload_str == "[DONE]":
            return True

        elapsed_ms = (clock() - t0) * 1000.0
        try:
            payload = json.loads(payload_str)
        except json.JSONDecodeError:
            return False

        if not isinstance(payload, dict):
            return False

        if "error" in payload and payload["error"]:
            err = payload["error"]
            m.error = err.get("message", str(err)) if isinstance(err, dict) else str(err)
            return True

        if m.first_chunk_ms is None:
            m.first_chunk_ms = elapsed_ms
        m.chunk_count += 1

        if payload.get("provider") and not m.served_provider:
            m.served_provider = str(payload["provider"])
        if payload.get("model") and not m.served_model:
            m.served_model = str(payload["model"])

        choices = payload.get("choices") or []
        if choices and isinstance(choices, list) and choices[0].get("finish_reason"):
            m.finish_reason = str(choices[0]["finish_reason"])

        usage = extract_usage(payload)
        if usage:
            m.usage.update(usage)

        reasoning, visible = extract_delta_tokens(payload)
        if reasoning:
            if m.ttfr_reasoning_ms is None:
                m.ttfr_reasoning_ms = elapsed_ms
            m.reasoning_chars += len(reasoning)
        if visible:
            if m.ttft_visible_ms is None:
                m.ttft_visible_ms = elapsed_ms
            m.visible_chars += len(visible)
        return False

    for raw_line in lines:
        line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
        if not line:
            if data_buf:
                done = process_event("\n".join(data_buf))
                data_buf.clear()
                if done:
                    break
            continue
        if line.startswith(":"):
            continue
        if line.startswith("data:"):
            data_buf.append(line[5:].lstrip(" "))

    if data_buf and not m.error:
        process_event("\n".join(data_buf))

    m.total_ms = (clock() - t0) * 1000.0
    return m
