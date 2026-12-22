import assert from "node:assert/strict";
import http from "node:http";
import { Readable } from "node:stream";
import { describe, it, before, after } from "node:test";
import { extractDeltaTokens, parseSseStream } from "../node/sse.mjs";
import { PROMPTS, aggregateRuns, percentile, runSingle } from "../node/bench.mjs";

const delay = (ms) => new Promise((r) => setTimeout(r, ms));

let server;
let port;

before(async () => {
  server = http.createServer(async (req, res) => {
    const chunks = [];
    for await (const c of req) chunks.push(c);
    const body = JSON.parse(Buffer.concat(chunks).toString("utf8"));

    if (body.model === "fail/error") {
      res.writeHead(429, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ error: "rate limited" }));
      return;
    }

    res.writeHead(200, {
      "Content-Type": "text/event-stream",
      "x-openrouter-provider": "NodeMock",
    });

    const emit = (obj) => res.write(`data: ${JSON.stringify(obj)}\n\n`);
    if (body.model.includes("reason")) {
      await delay(30);
      emit({ id: "1", model: body.model, choices: [{ delta: { reasoning: "Step 1. " } }] });
      await delay(50);
      emit({ id: "2", choices: [{ delta: { reasoning_details: [{ text: "Step 2." }] } }] });
      await delay(60);
    }
    await delay(30);
    emit({ id: "3", provider: "NodeMock", choices: [{ delta: { content: "Visible hello " } }] });
    await delay(50);
    emit({ id: "4", choices: [{ delta: { content: "world!" } }] });
    await delay(40);
    emit({
      id: "5",
      choices: [{ delta: {}, finish_reason: "stop" }],
      usage: { prompt_tokens: 15, completion_tokens: 30, completion_tokens_details: { reasoning_tokens: 15 } },
    });
    res.end("data: [DONE]\n\n");
  });

  await new Promise((resolve) => {
    server.listen(0, "127.0.0.1", () => {
      port = server.address().port;
      resolve();
    });
  });
});

after(() => {
  server.close();
});

describe("llm-routing-bench (Node)", () => {
  it("extracts reasoning and visible deltas across formats", () => {
    const a = extractDeltaTokens({ choices: [{ delta: { reasoning_content: "r", content: "v" } }] });
    assert.deepEqual(a, { reasoning: "r", visible: "v" });

    const b = extractDeltaTokens({
      choices: [{ delta: { reasoning_details: [{ text: "plan" }], content: [{ type: "text", text: "out" }] } }],
    });
    assert.deepEqual(b, { reasoning: "plan", visible: "out" });
  });

  it("parses chunked SSE deterministically", async () => {
    // startTime=0 is explicit; clock() fires on reasoning (100), visible #1 (300), visible #2 (500), end (600)
    const ticks = [100, 300, 500, 600];
    let idx = 0;
    const raw = [
      'data: {"choices":[{"delta":{"reasoning":"abc"}}]}\n\n',
      'data: {"choices":[{"delta":{"content":"hello "}}]}\n\n',
      'data: {"choices":[{"delta":{"content":"world"}}]}\n\n',
      'data: [DONE]\n\n',
    ];
    const m = await parseSseStream(Readable.from(raw), {
      startTime: 0,
      clock: () => ticks[Math.min(idx++, ticks.length - 1)],
    });
    assert.equal(m.ttfr_reasoning_ms, 100);
    assert.equal(m.ttft_visible_ms, 300);
    assert.equal(m.thinking_duration_ms, 200);
    assert.equal(m.total_ms, 600);
    assert.equal(m.visible_chars, 11);
    assert.equal(m.tokens_estimated, true);
  });

  it("separates ttfr_reasoning_ms vs ttft_visible_ms against mock SSE server", async () => {
    const r = await runSingle({
      baseUrl: `http://127.0.0.1:${port}/v1`,
      apiKey: "dummy",
      model: "mock/reasoning-model",
      prompt: PROMPTS.reasoning,
      providerConfig: { only: ["NodeMock"], allow_fallbacks: false },
    });
    assert.equal(r.error, null);
    assert.equal(r.served_provider, "NodeMock");
    assert.ok(r.ttfr_reasoning_ms > 0);
    assert.ok(r.ttft_visible_ms > r.ttfr_reasoning_ms);
    assert.ok(r.thinking_duration_ms > 40);
    assert.ok(r.visible_chars_per_sec > 0);
    assert.equal(r.tokens_estimated, false);
    assert.equal(r.usage.reasoning_tokens, 15);
  });

  it("captures HTTP errors cleanly", async () => {
    const r = await runSingle({
      baseUrl: `http://127.0.0.1:${port}/v1`,
      apiKey: "dummy",
      model: "fail/error",
      prompt: PROMPTS.short,
    });
    assert.match(r.error, /HTTP 429/);
    const agg = aggregateRuns([r]);
    assert.equal(agg.error_count, 1);
    assert.equal(agg.ok_count, 0);
    assert.equal(percentile([5, 10, 15], 50), 10);
  });
});
