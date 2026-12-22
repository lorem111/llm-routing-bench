# llm-routing-bench

Reproducible, **zero-dependency** Python and Node.js benchmark harness for LLM **TTFT**, **streaming throughput**, and **OpenRouter provider routing** — with strict separation between hidden reasoning tokens and visible user-facing output.

Compares your local or CI runs directly against live public baselines at [modelspeeds.com](https://modelspeeds.com).

## Why Separate Reasoning Tokens from Visible TTFT?

Most naive streaming benchmarks stop the TTFT timer on the **first SSE chunk** — even if that chunk is hidden thinking (`delta.reasoning`, `delta.reasoning_content`, `reasoning_details`). For reasoning models, users still stare at a blank screen until the first visible `delta.content` token arrives.

```text
Request sent (t=0)
  │
  ├──► ttfr_reasoning_ms     First reasoning/thinking token (null if non-reasoning)
  │        └─ thinking_duration_ms ─┐
  ├──► ttft_visible_ms       First visible user-facing content token
  │        └─ visible streaming window ─► visible_chars_per_sec / tokens_per_sec
  └──► total_ms              Final chunk / [DONE]
```

`llm-routing-bench` tracks every phase separately across:
- `delta.reasoning` (OpenRouter / Anthropic / Gemini)
- `delta.reasoning_content` (DeepSeek / Qwen / Moonshot / vLLM / llama.cpp)
- `delta.reasoning_details` (OpenRouter structured reasoning blocks)
- `delta.thinking` (gateway compatibility)
- `delta.content` (string or multi-part text array)

When endpoints return streaming `usage` (`stream_options: {"include_usage": true}`), exact `completion_tokens` and `reasoning_tokens` are recorded. Otherwise, token throughput is explicitly flagged with `"tokens_estimated": true` using `visible_chars / 4`.

## Features

- **Zero runtime dependencies** — pure Python (`>=3.9`) stdlib and pure Node.js (`>=18`) ESM.
- **OpenAI-compatible**: works with OpenRouter, OpenAI, vLLM, llama.cpp, LiteLLM, and custom gateways.
- **OpenRouter provider pinning**: pin `only`, `order`, `ignore`, `sort`, `allow_fallbacks`, and record which upstream `served_provider` actually handled each request.
- **Live baseline comparison**: compare local `results.json` against `https://modelspeeds.com/data/models.json` and output Markdown tables ready for `$GITHUB_STEP_SUMMARY`.
- **Curated deterministic prompts**: `short`, `reasoning`, `coding`, `json`.

## Quick Start

### Python

```bash
export OPENROUTER_API_KEY="sk-or-..."

# Benchmark two models and compare against live modelspeeds.com baselines
python3 -m bench.runner \
  --models anthropic/claude-sonnet-5.6 google/gemini-3.5-flash-lite \
  --prompts reasoning,coding \
  --runs 3 \
  --compare-baselines \
  --out results.json
```

### Node.js

```bash
export OPENROUTER_API_KEY="sk-or-..."

node node/bench.mjs \
  --models anthropic/claude-sonnet-5.6 google/gemini-3.5-flash-lite \
  --prompts reasoning,coding \
  --runs 3 \
  --out results.json
```

### Any OpenAI-Compatible Endpoint (vLLM / llama.cpp / LiteLLM)

```bash
python3 -m bench.runner \
  --base-url http://127.0.0.1:8000/v1 \
  --models Qwen/Qwen3-32B \
  --prompts short,coding \
  --runs 5 \
  --no-usage
```

## OpenRouter Provider Pinning

Pin routing behavior via `--provider-only` or a JSON routing object (`--provider-config`):

```bash
# Pin strictly to one provider (no fallback)
python3 -m bench.runner \
  --models anthropic/claude-sonnet-5.6 \
  --provider-only "Anthropic" \
  --runs 3

# Use a routing policy file (order, sort, allow_fallbacks, data_collection)
python3 -m bench.runner \
  --models anthropic/claude-sonnet-5.6 \
  --provider-config examples/openrouter-provider-pin.json \
  --runs 3

# Compare multiple pinned providers side-by-side
python3 examples/openrouter-pin-demo.py \
  --model anthropic/claude-sonnet-5.6 \
  --providers Anthropic "Google"
```

See [`examples/openrouter-provider-pin.json`](examples/openrouter-provider-pin.json):

```json
{
  "order": ["Anthropic", "Google", "Amazon Bedrock"],
  "allow_fallbacks": true,
  "sort": "latency",
  "data_collection": "deny"
}
```

## Comparing Against Live `modelspeeds.com` Baselines

Run standalone against any results JSON file (including the included synthetic schema example `examples/sample-results.json`):

```bash
python3 scripts/compare_modelspeeds.py examples/sample-results.json
```

Example output:

| Model | Local TTFT (p50) | Local TTFR (p50) | Baseline TTFT | TTFT Δ | Local Tok/s | Baseline Tok/s | Tok/s Δ | Visible ch/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [`anthropic/claude-sonnet-5.6`](https://modelspeeds.com/models/claude-sonnet-5-6) | 2450 ms | 720 ms | 2524 ms | -2.9% | 135.0 tok/s | 137.1 tok/s | -1.5% | 540 ch/s |
| [`google/gemini-3.5-flash-lite`](https://modelspeeds.com/models/gemini-3-5-flash-lite) | 2650 ms | - | 2738 ms | -3.2% | 215.0 tok/s | 211.2 tok/s | +1.8% | 860 ch/s |

## GitHub Actions Workflow

A ready-to-use workflow ships at [`.github/workflows/compare-baselines.yml`](.github/workflows/compare-baselines.yml):

1. Add `OPENROUTER_API_KEY` to your repository secrets.
2. Trigger **Actions → Compare Against modelspeeds.com Baselines → Run workflow**.
3. Inspect the live Markdown comparison table in the job summary and download `results.json` from the workflow artifacts.

Without the secret configured, the workflow safely runs a dry-run comparison of `examples/sample-results.json` against live `modelspeeds.com` baselines.

## Testing

Both Python and Node.js suites include deterministic SSE parsing tests and real local mock HTTP SSE servers verifying reasoning-token separation and error handling:

```bash
# Python
python3 -m unittest discover -s tests -p "test_*.py" -v

# Node.js
npm test
```

## Related Projects

- [modelspeeds.com](https://modelspeeds.com) — Live LLM speed, TTFT, pricing, and historical routing telemetry.
- [modelspeeds-cli](https://github.com/lorem111/modelspeeds-cli) — Zero-dependency Node.js & Python CLI for querying `modelspeeds.com` directly from your terminal.

## License

MIT © 2026 lorem111
