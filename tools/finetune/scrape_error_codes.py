#!/usr/bin/env python3
"""Scrape compiler/rustc_error_codes/ — one .md per error code.

Each .md has fenced code blocks showing code that triggers the error.
This script:
  1. Finds all code blocks in each .md
  2. Runs rustc on them to get real stderr output
  3. Extracts the error→help: prompt/completion pair
  4. Saves to data/rustc-error-codes/error_codes_data.jsonl

Usage:
    # Add to sparse checkout first (one-time):
    cd /tmp/rust-src && git sparse-checkout add compiler/rustc_error_codes

    python3 tools/finetune/scrape_error_codes.py \
        --codes-dir /tmp/rust-src/compiler/rustc_error_codes/src/error_codes \
        --out data/rustc-error-codes/error_codes_data.jsonl
"""
import argparse
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

TARGET_CODES = {"E0308", "E0382", "E0384", "E0425", "E0433",
                "E0502", "E0507", "E0596"}

MAX_PROMPT     = 800
MAX_COMPLETION = 300


def extract_code_blocks(md_text: str) -> list[str]:
    """Pull out all fenced code blocks that should produce an error."""
    # matches ```rust, ```compile_fail, ```compile_fail,E0XXX
    blocks = re.findall(r"```(?:rust|compile_fail[^\n]*)\n(.*?)```", md_text, re.DOTALL)
    # keep only blocks that have fn main or look like a standalone snippet
    result = []
    for b in blocks:
        b = b.strip()
        if not b:
            continue
        # wrap bare snippets in fn main
        if "fn main" not in b and "fn " not in b:
            b = f"fn main() {{\n{b}\n}}"
        result.append(b)
    return result


def run_rustc(source: str, rustc: str, workdir: Path) -> str | None:
    """Compile source, return stderr string or None on timeout."""
    src = workdir / "src" / "main.rs"
    src.parent.mkdir(parents=True, exist_ok=True)
    src.write_text(source)
    try:
        r = subprocess.run(
            [rustc, "--edition", "2021", "--color", "never",
             "--crate-name", "eval", "-o", "/dev/null", "src/main.rs"],
            cwd=workdir, capture_output=True, text=True, timeout=15
        )
        return r.stderr if r.returncode != 0 else None
    except subprocess.TimeoutExpired:
        return None


def extract_pair(stderr: str) -> tuple[str, str, str] | None:
    """Return (code, prompt, completion) or None."""
    lines = stderr.splitlines()
    start = next((i for i, l in enumerate(lines)
                  if re.match(r"error\[(\w+)\]", l)), None)
    if start is None:
        return None

    m = re.match(r"error\[(\w+)\]", lines[start])
    code = m.group(1) if m else ""
    if code not in TARGET_CODES:
        return None

    block = []
    for line in lines[start:]:
        if block and not line.strip():
            break
        if block and re.match(r"error(\[|\s)", line):
            break
        block.append(line)

    text = "\n".join(block)
    pos  = text.find("help:")
    if pos < 0:
        return None

    prompt     = text[: pos + len("help:")]
    completion = text[pos + len("help:"):].rstrip()

    if not completion.strip() or len(completion.strip()) < 10:
        return None
    if len(prompt) > MAX_PROMPT or len(completion) > MAX_COMPLETION:
        return None

    return code, prompt, completion


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--codes-dir", required=True,
                   help="path to compiler/rustc_error_codes/src/error_codes/")
    p.add_argument("--out", default="data/rustc-error-codes/error_codes_data.jsonl")
    p.add_argument("--rustc", default=shutil.which("rustc") or
                   str(Path.home() / ".cargo/bin/rustc"))
    args = p.parse_args()

    codes_dir = Path(args.codes_dir)
    if not codes_dir.exists():
        raise FileNotFoundError(
            f"{codes_dir} not found — run:\n"
            "  cd /tmp/rust-src && git sparse-checkout add compiler/rustc_error_codes"
        )

    md_files = list(codes_dir.glob("*.md"))
    print(f"Found {len(md_files)} error code .md files")

    results  = []
    per_code = {}

    with tempfile.TemporaryDirectory(prefix="flame-ec-") as tmp:
        for md in sorted(md_files):
            ec = md.stem  # already uppercase e.g. E0384
            if ec not in TARGET_CODES:
                continue

            md_text = md.read_text(errors="replace")
            blocks  = extract_code_blocks(md_text)

            for i, code_block in enumerate(blocks):
                workdir = Path(tmp) / f"{ec}_{i}"
                workdir.mkdir()
                stderr = run_rustc(code_block, args.rustc, workdir)
                if not stderr:
                    continue

                result = extract_pair(stderr)
                if not result:
                    continue

                found_code, prompt, completion = result
                eid = f"ec_{ec.lower()}_{i}_{len(results)}"
                results.append({
                    "id":         eid,
                    "code":       found_code,
                    "prompt":     prompt,
                    "completion": completion,
                })
                per_code[found_code] = per_code.get(found_code, 0) + 1

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(json.dumps(e) for e in results) + "\n")

    print(f"\nExtracted {len(results)} examples → {out}")
    for code, n in sorted(per_code.items()):
        print(f"  {code}: {n}")


if __name__ == "__main__":
    main()
