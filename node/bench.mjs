#!/usr/bin/env node
/**
 * Zero-dependency Node.js runner for llm-routing-bench.
 * Mirrors bench/runner.py with reasoning-token separation and OpenRouter provider pinning.
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { parseSseStream } from "./sse.mjs";

export const VERSION = "1.0.0";

export const PROMPTS = {
  short: {
    name: "short",
    max_tokens: 128,
    messages: [
      { role: "user", content: "Give a crisp 3-bullet summary of why HTTP/2 multiplexing improves API latency." },
    ],
  },
  reasoning: {
    name: "reasoning",
    max_tokens: 1024,
    messages: [
      {
        role: "user",
        content:
          "Three servers handle requests in round-robin. Server A fails 2%, B fails 5%, C fails 8%. What is the overall failure rate, and how much does it drop if C is removed and traffic splits 60/40 A/B?",
      },
    ],
  },
  coding: {
    name: "coding",
    max_tokens: 1024,
    messages: [
      {
        role: "user",
        content:
          "Write a zero-dependency TypeScript sliding-window rate limiter class with allow(key: string): boolean and stale bucket cleanup.",
      },
    ],
  },
  json: {
    name: "json",
    max_tokens: 512,
    messages: [
      { role: "system", content: "Return valid minified JSON only. No markdown fences." },
      { role: "user", content: "Produce a JSON array of 6 cloud regions with code, city, continent, typical_eu_rtt_ms." },
    ],
  },
};

export function percentile(values, pct) {
  if (!values.length) return null;
  const s = [...values].sort((a, b) => a - b);
  if (s.length === 1) return Math.round(s[0] * 100) / 100;
  const rank = (pct / 100) * (s.length - 1);
  const lo = Math.floor(rank);
  const hi = Math.ceil(rank);
  if (lo === hi) return Math.round(s[lo] * 100) / 100;
  return Math.round((s[lo] + (s[hi] - s[lo]) * (rank - lo)) * 100) / 100;
}

export function summarize(values) {
  const clean = values.filter((v) => typeof v === "number" && Number.isFinite(v));
  if (!clean.length) return { count: 0, min: null, p50: null, mean: null, p95: null, max: null, stddev: null };
  const mean = clean.reduce((a, b) => a + b, 0) / clean.length;
  const variance = clean.reduce((acc, x) => acc + (x - mean) ** 2, 0) / clean.length;
  const r2 = (x) => Math.round(x * 100) / 100;
  return {
    count: clean.length,
    min: r2(Math.min(...clean)),
    p50: percentile(clean, 50),
    mean: r2(mean),
    p95: percentile(clean, 95),
    max: r2(Math.max(...clean)),
    stddev: r2(Math.sqrt(variance)),
  };
}

export function aggregateRuns(runs) {
  const ok = runs.filter((r) => !r.error);
  return {
    total_runs: runs.length,
    ok_count: ok.length,
    error_count: runs.length - ok.length,
    ttfr_reasoning_ms: summarize(ok.map((r) => r.ttfr_reasoning_ms)),
    ttft_visible_ms: summarize(ok.map((r) => r.ttft_visible_ms)),
    thinking_duration_ms: summarize(ok.map((r) => r.thinking_duration_ms)),
    total_ms: summarize(ok.map((r) => r.total_ms)),
    visible_chars_per_sec: summarize(ok.map((r) => r.visible_chars_per_sec)),
    tokens_per_sec: summarize(ok.map((r) => r.tokens_per_sec)),
  };
}

export async function runSingle({
  baseUrl,
  apiKey,
  model,
  prompt,
  temperature = 0,
  maxTokens = null,
  providerConfig = null,
  includeUsage = true,
  timeoutMs = 120_000,
}) {
  const cleanBase = baseUrl.replace(/\/$/, "");
  const endpoint = cleanBase.endsWith("/chat/completions") ? cleanBase : `${cleanBase}/chat/completions`;

  const body = {
    model,
    messages: prompt.messages,
    temperature,
    max_tokens: maxTokens ?? prompt.max_tokens,
    stream: true,
  };
  if (includeUsage) body.stream_options = { include_usage: true };
  if (providerConfig) body.provider = providerConfig;

  const headers = {
    "Content-Type": "application/json",
    Accept: "text/event-stream",
    "User-Agent": `llm-routing-bench-node/${VERSION} (+https://modelspeeds.com)`,
  };
  if (apiKey) headers.Authorization = `Bearer ${apiKey}`;
  if (endpoint.includes("openrouter.ai")) {
    headers["HTTP-Referer"] = "https://modelspeeds.com";
    headers["X-Title"] = "llm-routing-bench";
  }

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  const startTime = performance.now();

  try {
    const resp = await fetch(endpoint, {
      method: "POST",
      headers,
      body: JSON.stringify(body),
      signal: controller.signal,
    });
    if (!resp.ok) {
      const txt = (await resp.text()).slice(0, 300);
      return {
        prompt: prompt.name,
        http_status: resp.status,
        total_ms: Math.round((performance.now() - startTime) * 100) / 100,
        error: `HTTP ${resp.status}: ${txt}`,
      };
    }
    const hdrProvider = resp.headers.get("x-openrouter-provider") || resp.headers.get("x-provider");
    const metrics = await parseSseStream(resp.body, { startTime, headerProvider: hdrProvider });
    return { ...metrics, prompt: prompt.name, http_status: resp.status };
  } catch (err) {
    return {
      prompt: prompt.name,
      http_status: null,
      total_ms: Math.round((performance.now() - startTime) * 100) / 100,
      error: err.message,
    };
  } finally {
    clearTimeout(timer);
  }
}

function parseArgs(argv) {
  const opts = {
    baseUrl: process.env.OPENAI_BASE_URL || "https://openrouter.ai/api/v1",
    apiKeyEnv: "OPENROUTER_API_KEY",
    models: [],
    prompts: ["short", "coding"],
    runs: 3,
    maxTokens: null,
    providerConfig: null,
    includeUsage: true,
    out: null,
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--version" || a === "-v") {
      console.log(VERSION);
      process.exit(0);
    }
    if (a === "--help" || a === "-h") {
      console.log(
        `llm-routing-bench v${VERSION} (Node.js)

Usage:
  node node/bench.mjs --models <id...> [options]

Options:
  --base-url <url>          OpenAI-compatible API base URL (default: OpenRouter)
  --api-key-env <name>      Env var holding API key (default: OPENROUTER_API_KEY)
  --models <m1> <m2> ...    One or more model IDs
  --prompts <list>          Comma-separated: short,reasoning,coding,json,all
  --runs <n>                Iterations per prompt (default: 3)
  --max-tokens <n>          Override max_tokens
  --provider-only <slugs>   Comma-separated OpenRouter provider slugs to pin
  --provider-config <file>  JSON file with OpenRouter provider routing object
  --no-usage                Omit stream_options.include_usage
  --out <file>              Write JSON results to file`
      );
      process.exit(0);
    }
    if (a === "--base-url") opts.baseUrl = argv[++i];
    else if (a === "--api-key-env") opts.apiKeyEnv = argv[++i];
    else if (a === "--prompts") opts.prompts = argv[++i].split(",").map((s) => s.trim()).filter(Boolean);
    else if (a === "--runs") opts.runs = Number(argv[++i]);
    else if (a === "--max-tokens") opts.maxTokens = Number(argv[++i]);
    else if (a === "--provider-only") {
      opts.providerConfig = { only: argv[++i].split(",").map((s) => s.trim()).filter(Boolean), allow_fallbacks: false };
    } else if (a === "--provider-config") {
      opts.providerConfig = JSON.parse(fs.readFileSync(argv[++i], "utf8"));
    } else if (a === "--no-usage") opts.includeUsage = false;
    else if (a === "--out") opts.out = argv[++i];
    else if (a === "--models") {
      while (i + 1 < argv.length && !argv[i + 1].startsWith("--")) {
        opts.models.push(argv[++i]);
      }
    } else {
      throw new Error(`Unknown option: ${a}`);
    }
  }
  if (!opts.models.length) {
    throw new Error("Provide at least one model via --models <modelId>.");
  }
  return opts;
}

const isMain = (() => {
  try {
    return path.resolve(process.argv[1] || "") === fileURLToPath(import.meta.url);
  } catch {
    return false;
  }
})();

if (isMain) {
  const opts = parseArgs(process.argv.slice(2));
  const promptList =
    opts.prompts[0] === "all"
      ? [PROMPTS.short, PROMPTS.coding, PROMPTS.json]
      : opts.prompts.map((k) => {
          if (!PROMPTS[k]) throw new Error(`Unknown prompt: ${k}`);
          return PROMPTS[k];
        });
  const apiKey = process.env[opts.apiKeyEnv] || process.env.OPENAI_API_KEY || null;

  const models = [];
  for (const model of opts.models) {
    const runs = [];
    for (let r = 0; r < opts.runs; r++) {
      for (const prompt of promptList) {
        const res = await runSingle({
          baseUrl: opts.baseUrl,
          apiKey,
          model,
          prompt,
          maxTokens: opts.maxTokens,
          providerConfig: opts.providerConfig,
          includeUsage: opts.includeUsage,
        });
        res.run_index = r + 1;
        runs.push(res);
      }
    }
    models.push({ model, provider_pin: opts.providerConfig, summary: aggregateRuns(runs), runs });
  }

  const payload = {
    schema_version: "1.0",
    tool: "llm-routing-bench-node",
    tool_version: VERSION,
    timestamp: new Date().toISOString(),
    base_url: opts.baseUrl,
    prompts: promptList.map((p) => p.name),
    runs_per_prompt: opts.runs,
    models,
  };

  if (opts.out) {
    fs.mkdirSync(path.dirname(opts.out), { recursive: true });
    fs.writeFileSync(opts.out, JSON.stringify(payload, null, 2) + "\n", "utf8");
  }

  const fm = (v) => (v == null ? "-" : `${Math.round(v)}ms`);
  const fr = (v, u) => (v == null ? "-" : `${v.toFixed(1)} ${u}`);
  console.log(`llm-routing-bench v${VERSION} (Node.js)  endpoint=${opts.baseUrl}\n`);
  console.log(`${"Model".padEnd(34)} ${"TTFR p50".padStart(10)} ${"TTFT p50".padStart(10)} ${"Vis ch/s".padStart(10)} ${"Tok/s".padStart(10)} ${"OK".padStart(6)}`);
  console.log("-".repeat(86));
  for (const m of models) {
    const s = m.summary;
    console.log(
      `${m.model.padEnd(34)} ${fm(s.ttfr_reasoning_ms.p50).padStart(10)} ${fm(s.ttft_visible_ms.p50).padStart(10)} ${fr(s.visible_chars_per_sec.p50, "c/s").padStart(10)} ${fr(s.tokens_per_sec.p50, "t/s").padStart(10)} ${`${s.ok_count}/${s.total_runs}`.padStart(6)}`
    );
  }
  process.exitCode = models.some((m) => m.summary.ok_count > 0) ? 0 : 1;
}
