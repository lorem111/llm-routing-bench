/**
 * Zero-dependency SSE parser for OpenAI / OpenRouter / vLLM / DeepSeek streams
 * with strict separation of reasoning tokens vs visible user-facing content.
 */

export function extractTextParts(value) {
  if (typeof value === "string") return value;
  if (Array.isArray(value)) {
    return value
      .map((item) => {
        if (typeof item === "string") return item;
        if (item && typeof item === "object" && typeof item.text === "string") return item.text;
        return "";
      })
      .join("");
  }
  return "";
}

export function extractDeltaTokens(payload) {
  const choices = payload?.choices;
  if (!Array.isArray(choices) || choices.length === 0) {
    return { reasoning: "", visible: "" };
  }
  const delta = choices[0]?.delta;
  if (!delta || typeof delta !== "object") {
    return { reasoning: "", visible: "" };
  }

  let reasoning = "";
  for (const key of ["reasoning", "reasoning_content", "thinking"]) {
    if (typeof delta[key] === "string" && delta[key]) {
      reasoning += delta[key];
    }
  }
  if (Array.isArray(delta.reasoning_details)) {
    for (const entry of delta.reasoning_details) {
      if (entry && typeof entry === "object") {
        const txt = entry.text || entry.summary;
        if (typeof txt === "string" && txt) reasoning += txt;
      }
    }
  }

  const visible = extractTextParts(delta.content);
  return { reasoning, visible };
}

export function extractUsage(payload) {
  const usage = payload?.usage;
  if (!usage || typeof usage !== "object") return {};
  const out = {};
  if (Number.isInteger(usage.prompt_tokens)) out.prompt_tokens = usage.prompt_tokens;
  if (Number.isInteger(usage.completion_tokens)) out.completion_tokens = usage.completion_tokens;
  if (Number.isInteger(usage.completion_tokens_details?.reasoning_tokens)) {
    out.reasoning_tokens = usage.completion_tokens_details.reasoning_tokens;
  } else if (Number.isInteger(usage.reasoning_tokens)) {
    out.reasoning_tokens = usage.reasoning_tokens;
  }
  return out;
}

const r2 = (v) => (v == null ? null : Math.round(v * 100) / 100);

export async function parseSseStream(stream, { startTime = performance.now(), clock = () => performance.now(), headerProvider = null } = {}) {
  const state = {
    ttfr_reasoning_ms: null,
    ttft_visible_ms: null,
    first_chunk_ms: null,
    total_ms: 0,
    reasoning_chars: 0,
    visible_chars: 0,
    chunk_count: 0,
    finish_reason: null,
    served_provider: headerProvider || null,
    served_model: null,
    usage: {},
    error: null,
  };

  let dataBuf = [];
  let lineBuf = "";
  let done = false;

  const processEvent = (rawData) => {
    const trimmed = rawData.trim();
    if (!trimmed) return false;
    if (trimmed === "[DONE]") return true;

    const elapsedMs = clock() - startTime;
    let payload;
    try {
      payload = JSON.parse(trimmed);
    } catch {
      return false;
    }
    if (!payload || typeof payload !== "object") return false;

    if (payload.error) {
      state.error = typeof payload.error === "object" ? payload.error.message || JSON.stringify(payload.error) : String(payload.error);
      return true;
    }

    if (state.first_chunk_ms == null) state.first_chunk_ms = elapsedMs;
    state.chunk_count += 1;

    if (payload.provider && !state.served_provider) state.served_provider = String(payload.provider);
    if (payload.model && !state.served_model) state.served_model = String(payload.model);
    if (payload.choices?.[0]?.finish_reason) state.finish_reason = String(payload.choices[0].finish_reason);

    Object.assign(state.usage, extractUsage(payload));

    const { reasoning, visible } = extractDeltaTokens(payload);
    if (reasoning) {
      if (state.ttfr_reasoning_ms == null) state.ttfr_reasoning_ms = elapsedMs;
      state.reasoning_chars += reasoning.length;
    }
    if (visible) {
      if (state.ttft_visible_ms == null) state.ttft_visible_ms = elapsedMs;
      state.visible_chars += visible.length;
    }
    return false;
  };

  const handleLine = (rawLine) => {
    const line = rawLine.replace(/\r$/, "");
    if (!line) {
      if (dataBuf.length > 0) {
        done = processEvent(dataBuf.join("\n"));
        dataBuf = [];
      }
      return;
    }
    if (line.startsWith(":")) return;
    if (line.startsWith("data:")) {
      dataBuf.push(line.slice(5).replace(/^ /, ""));
    }
  };

  const decoder = new TextDecoder("utf-8");
  for await (const chunk of stream) {
    const text = typeof chunk === "string" ? chunk : decoder.decode(chunk, { stream: true });
    lineBuf += text;
    let idx;
    while ((idx = lineBuf.indexOf("\n")) !== -1) {
      const line = lineBuf.slice(0, idx);
      lineBuf = lineBuf.slice(idx + 1);
      handleLine(line);
      if (done) break;
    }
    if (done) break;
  }

  if (!done && lineBuf) handleLine(lineBuf);
  if (!done && dataBuf.length > 0 && !state.error) {
    processEvent(dataBuf.join("\n"));
  }

  state.total_ms = clock() - startTime;
  return finalizeMetrics(state);
}

export function finalizeMetrics(m) {
  const thinking_duration_ms =
    m.ttfr_reasoning_ms != null && m.ttft_visible_ms != null
      ? r2(Math.max(0, m.ttft_visible_ms - m.ttfr_reasoning_ms))
      : null;

  let visible_stream_ms = null;
  let visible_chars_per_sec = null;
  if (m.ttft_visible_ms != null && m.visible_chars > 0) {
    visible_stream_ms = Math.max(0, m.total_ms - m.ttft_visible_ms);
    if (visible_stream_ms > 0) {
      visible_chars_per_sec = r2(m.visible_chars / (visible_stream_ms / 1000));
    }
  }

  let reasoning_chars_per_sec = null;
  if (m.ttfr_reasoning_ms != null && m.reasoning_chars > 0) {
    const rEnd = m.ttft_visible_ms != null ? m.ttft_visible_ms : m.total_ms;
    const rWindowMs = Math.max(0, rEnd - m.ttfr_reasoning_ms);
    if (rWindowMs > 0) {
      reasoning_chars_per_sec = r2(m.reasoning_chars / (rWindowMs / 1000));
    }
  }

  const end_to_end_visible_chars_per_sec =
    m.total_ms > 0 && m.visible_chars > 0 ? r2(m.visible_chars / (m.total_ms / 1000)) : null;

  let tokens_per_sec = null;
  let tokens_estimated = false;
  const compTok = m.usage?.completion_tokens;
  const reasTok = m.usage?.reasoning_tokens || 0;
  if (m.total_ms > 0) {
    if (Number.isInteger(compTok) && compTok > 0) {
      const visTok = Math.max(compTok - reasTok, 0);
      const streamS = (visible_stream_ms || m.total_ms) / 1000;
      if (visTok > 0 && streamS > 0) {
        tokens_per_sec = r2(visTok / streamS);
      } else {
        tokens_per_sec = r2(compTok / (m.total_ms / 1000));
      }
    } else if (visible_chars_per_sec != null) {
      tokens_per_sec = r2(visible_chars_per_sec / 4);
      tokens_estimated = true;
    }
  }

  return {
    ttfr_reasoning_ms: r2(m.ttfr_reasoning_ms),
    ttft_visible_ms: r2(m.ttft_visible_ms),
    first_chunk_ms: r2(m.first_chunk_ms),
    thinking_duration_ms,
    total_ms: r2(m.total_ms),
    reasoning_chars: m.reasoning_chars,
    visible_chars: m.visible_chars,
    reasoning_chars_per_sec,
    visible_chars_per_sec,
    end_to_end_visible_chars_per_sec,
    tokens_per_sec,
    tokens_estimated,
    chunk_count: m.chunk_count,
    finish_reason: m.finish_reason,
    served_provider: m.served_provider,
    served_model: m.served_model,
    usage: m.usage,
    error: m.error,
  };
}
