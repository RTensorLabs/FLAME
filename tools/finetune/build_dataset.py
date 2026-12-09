#!/usr/bin/env python3
"""Build a fine-tune training set for FLAME Lintless.

Sources (merged in order):
  1. Rust-doctor JSONL  (--input)
  2. Hand-written extras (--extras)
  3. Scraped rustc tests (--rustc-data)   ← from scrape_rustc_tests.py

For the scraped rustc data, --rustc-limit caps examples per error code so one
common code (e.g. E0308) doesn't dominate.  The full scraped file is kept
untouched in data/rustc-ui-errors/ so you never need to re-clone.

Outputs:
  lintless_train.jsonl   structured pairs  {"id", "code", "prompt", "completion"}
  lintless_train.txt     prompt+completion blocks separated by newlines, for flame prepare

Usage:
  # baseline (Rust-doctor only)
  python3 tools/finetune/build_dataset.py

  # with scraped rustc tests, 200 per error code
  python3 tools/finetune/build_dataset.py \\
      --rustc-data data/rustc-ui-errors/rustc_tests_data.jsonl \\
      --rustc-limit 200 \\
      --extras tools/finetune/extra_examples_v2.jsonl \\
      --out-name lintless_train_v4
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path


SEPARATOR = "\n\n"   # between training examples in the .txt file


def error_prompt(stderr: str) -> tuple[str, str] | None:
    """Extract (prompt, completion) from a rustc stderr block.

    Mirrors task_eval.py's error_prompt() exactly so train and eval see the same format.
    Returns None if no usable help: line is found.
    """
    lines = stderr.splitlines()

    # Find the first line that starts an error block
    start = next((i for i, l in enumerate(lines) if l.strip().startswith("error")), None)
    if start is None:
        return None

    # Collect the error block until the first blank line
    block: list[str] = []
    for line in lines[start:]:
        if block and not line.strip():
            break
        block.append(line)

    text = "\n".join(block)
    cut = text.find("help:")
    if cut < 0:
        return None

    prompt = text[: cut + len("help:")]
    completion = text[cut + len("help:"):].rstrip()

    # Skip if completion is empty or only whitespace
    if not completion.strip():
        return None

    return prompt, completion


def extract_error_code(error_msg: str) -> str:
    m = re.search(r"error\[([EW]\d+)\]", error_msg)
    return m.group(1) if m else "unknown"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--input", default="data/fine-tune-data-test.json",
                   help="Rust-doctor JSONL source")
    p.add_argument("--extras", default="",
                   help="hand-written extra examples JSONL (optional)")
    p.add_argument("--rustc-data", default="",
                   help="scraped rustc tests JSONL from scrape_rustc_tests.py (optional)")
    p.add_argument("--rustc-limit", type=int, default=200,
                   help="max examples per error code from rustc-data (default: 200)")
    p.add_argument("--out", default="tools/finetune",
                   help="output directory (default: tools/finetune)")
    p.add_argument("--out-name", default="lintless_train",
                   help="output filename stem (default: lintless_train)")
    p.add_argument("--min-completion", type=int, default=10,
                   help="skip completions shorter than this many chars (default: 10)")
    args = p.parse_args()

    src = Path(args.input)
    if not src.exists():
        sys.exit(f"error: input file not found: {src}")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    jsonl_path = out_dir / f"{args.out_name}.jsonl"
    txt_path   = out_dir / f"{args.out_name}.txt"

    raw_lines = src.read_text().strip().splitlines()
    print(f"Input: {len(raw_lines)} entries from {src}")

    skipped_no_help   = 0
    skipped_short     = 0
    skipped_bad_json  = 0
    records: list[dict] = []
    code_counts: Counter = Counter()

    for i, line in enumerate(raw_lines):
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            skipped_bad_json += 1
            continue

        error_msg = entry.get("error_msg", "")
        result = error_prompt(error_msg)

        if result is None:
            skipped_no_help += 1
            continue

        prompt, completion = result

        if len(completion.strip()) < args.min_completion:
            skipped_short += 1
            continue

        code = extract_error_code(error_msg)
        code_counts[code] += 1

        records.append({
            "id":         f"{code.lower()}_{i}",
            "code":       code,
            "prompt":     prompt,
            "completion": completion,
        })

    # Merge hand-written extras
    if args.extras:
        extras_path = Path(args.extras)
        if extras_path.exists():
            seen_ids = {r["id"] for r in records}
            extra_added = 0
            for line in extras_path.read_text().strip().splitlines():
                e = json.loads(line)
                if e.get("id") not in seen_ids:
                    code = e.get("code", "")
                    records.append({"id": e["id"], "code": code,
                                    "prompt": e["prompt"], "completion": e["completion"]})
                    seen_ids.add(e["id"])
                    code_counts[code] += 1
                    extra_added += 1
            print(f"Extras:  {extra_added} examples added from {extras_path}")

    # Merge scraped rustc tests with per-code cap
    if args.rustc_data:
        rustc_path = Path(args.rustc_data)
        if rustc_path.exists():
            seen_ids   = {r["id"] for r in records}
            rustc_per  = Counter()
            rustc_added = 0
            for line in rustc_path.read_text().strip().splitlines():
                e = json.loads(line)
                code = e.get("code", "")
                if rustc_per[code] >= args.rustc_limit:
                    continue
                if e.get("id") in seen_ids:
                    continue
                records.append({"id": e["id"], "code": code,
                                 "prompt": e["prompt"], "completion": e["completion"]})
                seen_ids.add(e["id"])
                code_counts[code] += 1
                rustc_per[code] += 1
                rustc_added += 1
            print(f"Rustc:   {rustc_added} examples added from {rustc_path} "
                  f"(limit {args.rustc_limit}/code)")

    # Write JSONL
    with jsonl_path.open("w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")

    # Write plain text for flame prepare — prompt immediately followed by completion
    with txt_path.open("w") as f:
        for rec in records:
            f.write(rec["prompt"] + rec["completion"])
            f.write(SEPARATOR)

    print(f"\nKept:    {len(records)} examples")
    print(f"Skipped: {skipped_no_help} (no help:)  "
          f"{skipped_short} (completion too short)  "
          f"{skipped_bad_json} (bad JSON)")
    print(f"\nOutputs:")
    print(f"  {jsonl_path}  ({jsonl_path.stat().st_size // 1024} KB)")
    print(f"  {txt_path}   ({txt_path.stat().st_size // 1024} KB)")

    print(f"\nTop error codes in training set:")
    for code, count in code_counts.most_common(15):
        print(f"  {code}: {count}")

    # Warn about eval codes that are thin
    eval_codes = ["E0382", "E0384", "E0425", "E0596", "E0433", "E0308", "E0502", "E0507"]
    thin = [(c, code_counts.get(c, 0)) for c in eval_codes if code_counts.get(c, 0) < 10]
    if thin:
        print(f"\nWARNING: these eval error codes have < 10 training examples — "
              f"consider adding hand-written examples:")
        for code, n in thin:
            print(f"  {code}: {n} examples")

    return 0


if __name__ == "__main__":
    sys.exit(main())
