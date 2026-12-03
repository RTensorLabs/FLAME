#!/usr/bin/env python3
"""Scrape rust-lang/rust tests/ui/ for error→help training pairs.

Scrapes ALL matching examples and stores them in data/rustc-ui-errors/.
Use build_dataset.py (--rustc-data) to sample from this when building a
training set — that way you never need to re-clone the rust repo.

Usage:
    git clone --depth=1 --filter=blob:none --sparse https://github.com/rust-lang/rust /tmp/rust-src
    cd /tmp/rust-src && git sparse-checkout set tests/ui

    python3 tools/finetune/scrape_rustc_tests.py \
        --ui-dir /tmp/rust-src/tests/ui
"""
import argparse
import json
import re
from pathlib import Path

# Error codes to target — the ones we're weakest on
TARGET_CODES = {"E0308", "E0382", "E0384", "E0425", "E0433", "E0502", "E0507", "E0596"}

# How many characters max for prompt and completion
MAX_PROMPT      = 800
MAX_COMPLETION  = 300


def extract_pairs(stderr_text: str) -> list[dict]:
    """Extract (prompt, completion, code) triples from one .stderr file."""
    results = []
    lines = stderr_text.splitlines()

    # Find each error block
    i = 0
    while i < len(lines):
        line = lines[i]
        m = re.match(r"error\[(\w+)\]", line)
        if not m:
            i += 1
            continue

        code = m.group(1)
        if code not in TARGET_CODES:
            i += 1
            continue

        # Collect the block until a blank line or next top-level error
        block = []
        j = i
        while j < len(lines):
            l = lines[j]
            # stop at blank line after block started
            if block and not l.strip():
                break
            # stop at next error block
            if block and re.match(r"error(\[|\s)", l):
                break
            block.append(l)
            j += 1

        block_text = "\n".join(block)

        # Must contain help:
        help_pos = block_text.find("help:")
        if help_pos < 0:
            i = j
            continue

        prompt     = block_text[: help_pos + len("help:")]
        completion = block_text[help_pos + len("help:"):]

        # Skip if completion is empty or just whitespace
        completion = completion.rstrip()
        if not completion.strip():
            i = j
            continue

        # Skip if too long or too short
        if len(prompt) > MAX_PROMPT or len(completion) > MAX_COMPLETION:
            i = j
            continue
        if len(completion.strip()) < 10:
            i = j
            continue

        # Skip noisy / meta lines in completion
        first_line = completion.splitlines()[0].strip()
        if first_line.startswith("error") or first_line.startswith("warning"):
            i = j
            continue

        results.append({
            "code":       code,
            "prompt":     prompt,
            "completion": completion,
        })
        i = j

    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ui-dir", required=True,
                   help="path to tests/ui/ in rust-lang/rust checkout")
    p.add_argument("--out",    default="data/rustc-ui-errors/rustc_tests_data.jsonl",
                   help="output path (default: data/rustc-ui-errors/rustc_tests_data.jsonl)")
    args = p.parse_args()

    ui_dir = Path(args.ui_dir)
    if not ui_dir.exists():
        raise FileNotFoundError(f"ui-dir not found: {ui_dir}")

    stderr_files = list(ui_dir.rglob("*.stderr"))
    print(f"Scanning {len(stderr_files)} .stderr files in {ui_dir}...")

    all_pairs  = []
    per_code   = {}

    for sf in stderr_files:
        try:
            text = sf.read_text(errors="replace")
        except Exception:
            continue

        for pair in extract_pairs(text):
            code = pair["code"]
            pair["id"] = f"rustc_ui_{sf.stem}_{len(all_pairs)}"
            all_pairs.append(pair)
            per_code[code] = per_code.get(code, 0) + 1

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(json.dumps({
        "id":         e["id"],
        "code":       e["code"],
        "prompt":     e["prompt"],
        "completion": e["completion"],
    }) for e in all_pairs) + "\n")

    print(f"\nExtracted {len(all_pairs)} examples → {out}")
    for code, n in sorted(per_code.items()):
        print(f"  {code}: {n}")


if __name__ == "__main__":
    main()
