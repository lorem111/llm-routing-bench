import http.server
import json
import sys
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bench.baseline import compare_results, match_baseline_model, render_markdown_comparison  # noqa: E402
from bench.prompts import PROMPTS, get_prompts  # noqa: E402
from bench.runner import benchmark_model  # noqa: E402
from bench.sse import extract_delta_tokens, parse_sse_lines  # noqa: E402
from bench.stats import aggregate_runs, percentile, summarize  # noqa: E402


class MockSSEHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format, *args):  # noqa: A002
        return

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length).decode("utf-8")
        req = json.loads(raw)

        if req.get("model") == "fail/error":
            self.send_response(429)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"error":"rate limit exceeded"}')
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("x-openrouter-provider", "MockFast")
        self.end_headers()

        def emit(obj):
            self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode("utf-8"))
            self.wfile.flush()

        # Simulate reasoning-first streaming if model contains "reason"
        if "reason" in req.get("model", ""):
            time.sleep(0.03)
            emit({"id": "c1", "model": req["model"], "choices": [{"delta": {"reasoning": "Let me think step by step. "}}]})
            time.sleep(0.05)
            emit({"id": "c2", "choices": [{"delta": {"reasoning_content": "Checking math."}}]})
            time.sleep(0.06)

        # Visible content chunks
        time.sleep(0.03)
        emit({"id": "c3", "provider": "MockFast", "choices": [{"delta": {"content": "Hello world! "}}]})
        time.sleep(0.05)
        emit({"id": "c4", "choices": [{"delta": {"content": "Streaming works cleanly."}}]})
        time.sleep(0.05)
        emit({
            "id": "c5",
            "choices": [{"delta": {}, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": 25,
                "completion_tokens": 40,
                "completion_tokens_details": {"reasoning_tokens": 20 if "reason" in req.get("model", "") else 0},
            },
        })
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


class BenchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MockSSEHandler)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def test_extract_delta_tokens_formats(self):
        r, v = extract_delta_tokens({"choices": [{"delta": {"reasoning": "a", "content": "b"}}]})
        self.assertEqual((r, v), ("a", "b"))

        r2, v2 = extract_delta_tokens({
            "choices": [{"delta": {"reasoning_details": [{"text": "step1"}], "content": [{"type": "text", "text": "ans"}]}}]
        })
        self.assertEqual((r2, v2), ("step1", "ans"))

    def test_parse_sse_lines_deterministic_clock(self):
        # start_time=0.0 is passed explicitly, so clock() is called for:
        # reasoning event (0.10), visible #1 (0.25), visible #2 (0.45), end (0.55)
        ticks = iter([0.1, 0.25, 0.45, 0.55])
        lines = [
            b': keepalive\n',
            b'data: {"choices":[{"delta":{"reasoning":"think"}}]}\n',
            b'\n',
            b'data: {"choices":[{"delta":{"content":"hello world"}}]}\n',
            b'\n',
            b'data: {"choices":[{"delta":{"content":"!"}}]}\n',
            b'\n',
            b'data: [DONE]\n',
            b'\n',
        ]
        m = parse_sse_lines(lines, start_time=0.0, clock=lambda: next(ticks))
        d = m.to_dict()
        self.assertAlmostEqual(d["ttfr_reasoning_ms"], 100.0)
        self.assertAlmostEqual(d["ttft_visible_ms"], 250.0)
        self.assertAlmostEqual(d["thinking_duration_ms"], 150.0)
        self.assertAlmostEqual(d["total_ms"], 550.0)
        self.assertEqual(d["reasoning_chars"], 5)
        self.assertEqual(d["visible_chars"], 12)
        self.assertAlmostEqual(d["visible_chars_per_sec"], 40.0)
        self.assertTrue(d["tokens_estimated"])

    def test_stats(self):
        self.assertEqual(percentile([10, 20, 30, 40, 50], 50), 30)
        s = summarize([10, 20, None, 30])
        self.assertEqual(s["count"], 3)
        self.assertEqual(s["mean"], 20.0)

        agg = aggregate_runs([
            {"ttft_visible_ms": 100, "ttfr_reasoning_ms": 50, "visible_chars_per_sec": 200, "tokens_per_sec": 50, "total_ms": 500, "thinking_duration_ms": 50},
            {"error": "boom"},
        ])
        self.assertEqual(agg["ok_count"], 1)
        self.assertEqual(agg["error_count"], 1)

    def test_live_mock_reasoning_separation(self):
        base = f"http://127.0.0.1:{self.port}/v1"
        res = benchmark_model(
            model="test/reasoning-model",
            prompts=[PROMPTS["reasoning"]],
            runs=1,
            base_url=base,
            api_key="dummy",
            provider_config={"only": ["MockFast"], "allow_fallbacks": False},
        )
        run = res["runs"][0]
        self.assertIsNone(run["error"])
        self.assertEqual(run["served_provider"], "MockFast")
        self.assertIsNotNone(run["ttfr_reasoning_ms"])
        self.assertIsNotNone(run["ttft_visible_ms"])
        self.assertGreater(run["ttft_visible_ms"], run["ttfr_reasoning_ms"])
        self.assertGreater(run["thinking_duration_ms"], 50)
        self.assertGreater(run["visible_chars_per_sec"], 0)
        self.assertFalse(run["tokens_estimated"])
        self.assertEqual(run["usage"]["reasoning_tokens"], 20)

    def test_live_mock_http_error(self):
        base = f"http://127.0.0.1:{self.port}/v1"
        res = benchmark_model(model="fail/error", prompts=[PROMPTS["short"]], runs=1, base_url=base, api_key="dummy")
        self.assertEqual(res["summary"]["error_count"], 1)
        self.assertIn("HTTP 429", res["runs"][0]["error"])

    def test_baseline_comparison(self):
        baselines = {
            "lastSynced": "2026-12-22",
            "models": [
                {
                    "slug": "claude-sonnet-5-6",
                    "openrouterId": "anthropic/claude-sonnet-5.6",
                    "snapshotTtftMs": 2500,
                    "tokensPerSec": 135.0,
                    "blendedPer1M": 4.0,
                    "measuredAt": "2026-12-22T16:00:00Z",
                }
            ],
        }
        self.assertIsNotNone(match_baseline_model(baselines, "anthropic/claude-sonnet-5.6"))
        results = {
            "models": [
                {
                    "model": "anthropic/claude-sonnet-5.6",
                    "summary": {
                        "ttft_visible_ms": {"p50": 2000.0},
                        "ttfr_reasoning_ms": {"p50": 700.0},
                        "tokens_per_sec": {"p50": 162.0},
                        "visible_chars_per_sec": {"p50": 650.0},
                    },
                }
            ]
        }
        rows = compare_results(results, baselines)
        self.assertEqual(rows[0]["ttft_delta_pct"], -20.0)
        self.assertEqual(rows[0]["tps_delta_pct"], 20.0)
        md = render_markdown_comparison(rows, synced="2026-12-22")
        self.assertIn("modelspeeds.com/models/claude-sonnet-5-6", md)
        self.assertIn("(faster)", md)

    def test_prompts(self):
        self.assertEqual(len(get_prompts(["all"])), 3)
        with self.assertRaises(ValueError):
            get_prompts(["does-not-exist"])


if __name__ == "__main__":
    unittest.main()
