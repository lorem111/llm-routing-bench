#!/usr/bin/env python3
"""
Compare a llm-routing-bench JSON output file against live baselines from
https://modelspeeds.com/data/models.json and emit a Markdown report.

Ideal for CI pipelines and GitHub Actions ($GITHUB_STEP_SUMMARY).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bench.baseline import (  # noqa: E402
    DEFAULT_BASELINES_URL,
    compare_results,
    load_baselines,
    render_markdown_comparison,
)


def main() -> int:
    p = argparse.ArgumentParser(description="Compare benchmark JSON against modelspeeds.com baselines.")
    p.add_argument("results_json", help="Path to results JSON produced by llm-routing-bench")
    p.add_argument("--baselines-url", default=DEFAULT_BASELINES_URL)
    p.add_argument("--baselines-file", default=None, help="Optional local models.json snapshot")
    p.add_argument("--json", action="store_true", help="Emit comparison rows as JSON instead of Markdown")
    p.add_argument("--write-summary", action="store_true", help="Append Markdown table to $GITHUB_STEP_SUMMARY if set")
    args = p.parse_args()

    results = json.loads(Path(args.results_json).read_text(encoding="utf-8"))
    baselines = load_baselines(url=args.baselines_url, file_path=args.baselines_file)
    rows = compare_results(results, baselines)

    if args.json:
        output = json.dumps({"synced": baselines.get("lastSynced"), "rows": rows}, indent=2)
    else:
        output = render_markdown_comparison(rows, synced=baselines.get("lastSynced"))

    print(output)

    if args.write_summary and not args.json:
        summary_file = os.environ.get("GITHUB_STEP_SUMMARY")
        if summary_file:
            with open(summary_file, "a", encoding="utf-8") as fh:
                fh.write(output + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
