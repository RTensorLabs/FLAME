#!/usr/bin/env python3
"""Task evaluation for a trained FLAME Rust model: does its output actually work?

Perplexity (`flame eval`) measures how well a model predicts text. This script measures
two tasks, checked automatically with the Rust compiler:

  complete  The prompt is a doc comment + function signature. The model writes the body.
            Score: does the function compile, and does it pass the task's asserts?
  fix       The prompt is a real rustc error for a broken program, cut off at `help:`.
            Score: does the model's help text contain the known fix (e.g. `.clone()`)?

Every task is sampled with several seeds. The report gives, per task and overall:
  rate    share of all samples that passed       (how often the model is right)
  any@k   share of tasks where at least one of k seeds passed

Usage (from a folder that holds the model package: runs/, data/tokenizers/, target/):
  python3 tools/task_eval.py
  python3 tools/task_eval.py --root ~/flame-model --seeds 5 --out report.json

Needs `rustc` on PATH (or --rustc). Generation runs on the CPU unless --gpu is given.
The "fix" score is a substring match: it can miss a correct fix worded differently,
and a match is not proof the model understood. Read the saved samples too.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

try:
    import mlflow
    import dagshub_setup as _dh
    _MLFLOW = True
except ImportError:
    _MLFLOW = False

DEFAULT_RUN = "runs/rust-30m-dgx-20261102-stage2"
DEFAULT_TASKS = Path(__file__).resolve().parent / "eval" / "rust_tasks.json"


# ---------------------------------------------------------------- generation

def generate(args, prompt: str, seed: int) -> str:
    """Run `flame generate` once and return only the continuation after the prompt."""
    cmd = [args.flame, "generate", "--run", args.run, "--prompt", prompt,
           "--max-tokens", str(args.max_tokens), "--temperature", str(args.temperature),
           "--seed", str(seed)]
    if not args.gpu:
        cmd.append("--cpu")
    res = subprocess.run(cmd, cwd=args.root, capture_output=True, text=True, timeout=600)
    if res.returncode != 0:
        raise RuntimeError(f"flame generate failed:\n{res.stderr.strip()}")
    out = res.stdout
    if out.endswith("\n"):
        out = out[:-1]  # flame prints a final newline after the sample
    # flame echoes the prompt; strip it. Tokenizer round trips can alter whitespace,
    # so fall back to the whole output if the echo does not match exactly.
    return out[len(prompt):] if out.startswith(prompt) else out


# ---------------------------------------------------------------- rust helpers

def run_rustc(args, source: str, workdir: Path, binary: bool) -> subprocess.CompletedProcess:
    src = workdir / "src" / "main.rs"
    src.parent.mkdir(parents=True, exist_ok=True)
    src.write_text(source)
    out = workdir / "prog"
    # Always write to a path inside workdir; /dev/null causes rustc to try creating
    # temp files in /dev/ which fails with permission denied on some systems.
    cmd = [args.rustc, "--edition", "2021", "--color", "never", "--crate-name", "eval",
           "-o", str(out), "src/main.rs"]
    if not binary:
        cmd += ["--emit", "metadata"]
    return subprocess.run(cmd, cwd=workdir, capture_output=True, text=True, timeout=120)


def close_function(continuation: str) -> str | None:
    """Cut the continuation where the function body (opened by the prompt's `{`) closes.

    Tracks braces outside strings and `//` comments. Returns None if it never closes.
    """
    depth, i, n = 1, 0, len(continuation)
    while i < n:
        c = continuation[i]
        if c == "/" and continuation.startswith("//", i):
            j = continuation.find("\n", i)
            i = n if j < 0 else j
            continue
        if c == '"':
            i += 1
            while i < n and continuation[i] != '"':
                i += 2 if continuation[i] == "\\" else 1
        elif c == "'" and i + 2 < n and continuation[i + 2] == "'":
            i += 2  # char literal like '{'
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return continuation[: i + 1]
        i += 1
    return None


def error_prompt(stderr: str) -> str:
    """First rustc error block, cut right after its first `help:` (or with `help:` added)."""
    lines = stderr.splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith("error"))
    block = []
    for line in lines[start:]:
        if block and not line.strip():
            break
        block.append(line)
    text = "\n".join(block)
    cut = text.find("help:")
    if cut >= 0:
        return text[: cut + len("help:")]
    return text.rstrip() + "\nhelp:"


# ---------------------------------------------------------------- compile-judge patch extraction

def extract_patch(output: str) -> dict:
    """Parse rustc-style diff lines from model output into a structured patch.

    Handles three formats the model produces:
      LL + use std::collections::HashSet;   → import to prepend
      N  + use std::collections::HashMap;   → import (alternate format)
      LL - <old line> / LL + <new line>     → line replacement
      N  | <corrected line>  (next line has +++) → corrected line at position N
    """
    lines = output.splitlines()
    imports, ll_minus, ll_plus, line_corrections = [], [], [], []

    for i, line in enumerate(lines):
        # import additions: "LL + use ...;" or "N + use ...;"
        m = re.match(r'^(?:LL|\d+)\s*\+\s+(use\s+\S+;)\s*$', line)
        if m:
            imports.append(m.group(1))
            continue

        # LL - <code>  (non-import)
        m = re.match(r'^LL -\s+(.+)$', line)
        if m:
            ll_minus.append(m.group(1).rstrip())
            continue

        # LL + <code>  (non-import, caught above)
        m = re.match(r'^LL \+\s+(.+)$', line)
        if m:
            ll_plus.append(m.group(1).rstrip())
            continue

        # "N | <corrected line>" followed immediately by a line containing +++
        # Use exactly one space after | to preserve source indentation in group(2)
        m = re.match(r'^(\d+) \| (.+)$', line)
        if m and i + 1 < len(lines) and re.search(r'\+{2,}', lines[i + 1]):
            line_corrections.append((int(m.group(1)), m.group(2)))

    return {
        "imports":          list(dict.fromkeys(imports)),   # deduplicate, preserve order
        "replacements":     list(zip(ll_minus, ll_plus)),
        "line_corrections": line_corrections,
    }


def apply_patch(source: str, patch: dict) -> str | None:
    """Apply an extracted patch to source. Returns patched source, or None if nothing applied."""
    src_lines = source.splitlines()

    # Priority 1: import — prepend unique use-statements
    if patch["imports"]:
        return "\n".join(patch["imports"]) + "\n" + source

    # Priority 2: LL- / LL+ replacement pairs
    if patch["replacements"]:
        changed = False
        for old, new in patch["replacements"]:
            for i, sl in enumerate(src_lines):
                if sl.strip() == old.strip():
                    indent = len(sl) - len(sl.lstrip())
                    src_lines[i] = " " * indent + new.lstrip()
                    changed = True
                    break
        if changed:
            return "\n".join(src_lines)

    # Priority 3: line-number correction (N | corrected with +++ marker)
    for lineno, corrected in patch["line_corrections"]:
        idx = lineno - 1
        if 0 <= idx < len(src_lines):
            src_lines[idx] = corrected
            return "\n".join(src_lines)

    return None


# ---------------------------------------------------------------- tasks

def eval_complete(args, task, seed, workdir):
    prompt = task["prompt"]
    cont = generate(args, prompt, seed)
    body = close_function(cont)
    rec = {"output": cont}
    if body is None:
        rec.update(passed=False, stage="unclosed", detail="function body never closed")
        return rec
    program = "#![allow(warnings)]\n" + prompt + body + "\n\n" + task["test"] + "\n"
    rec["program"] = program
    comp = run_rustc(args, program, workdir, binary=True)
    if comp.returncode != 0:
        first = next((l for l in comp.stderr.splitlines() if l.startswith("error")), "")
        rec.update(passed=False, stage="compile", detail=first)
        return rec
    try:
        run = subprocess.run([str(workdir / "prog")], capture_output=True, text=True,
                             timeout=10)
    except subprocess.TimeoutExpired:
        rec.update(passed=False, stage="test", detail="timed out")
        return rec
    ok = run.returncode == 0
    err = run.stderr.strip().splitlines()
    why = next((l for l in err if "assert" in l or "left:" in l), err[0] if err else "")
    rec.update(passed=ok, stage="pass" if ok else "test", detail="" if ok else why.strip())
    return rec


def eval_fix(args, task, seed, prompt, workdir: Path):
    cont = generate(args, prompt, seed)

    if args.judge == "compile" and task.get("source") and task.get("code"):
        patch = extract_patch(cont)
        patched = apply_patch(task["source"], patch)
        if patched is not None:
            patch_dir = workdir / "patch"
            patch_dir.mkdir(exist_ok=True)
            result = run_rustc(args, patched, patch_dir, binary=False)
            passed = result.returncode == 0
            return {"output": cont, "patched": patched, "passed": passed,
                    "stage": "pass" if passed else "wrong",
                    "detail": "compile-pass" if passed else "compile-fail",
                    "judge": "compile"}
        # patch extraction failed — fall through to substring

    # Substring fallback (default judge, or when no patch could be extracted)
    head = "\n".join(cont.splitlines()[: args.fix_lines])
    hit = next((s for s in task["accept"] if s in head), None)
    return {"output": cont, "judged": head, "passed": hit is not None,
            "stage": "pass" if hit else "wrong", "detail": hit or "",
            "judge": "substring"}


def build_fix_prompt(args, task, workdir) -> str:
    comp = run_rustc(args, task["source"], workdir, binary=False)
    code = task.get("code")
    if comp.returncode == 0 or (code and f"error[{code}]" not in comp.stderr):
        raise RuntimeError(f"task {task['id']}: broken program did not give {code}:\n"
                           f"{comp.stderr}")
    return error_prompt(comp.stderr)


# ---------------------------------------------------------------- main

def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--root", default=".", help="folder holding runs/ and data/ (default: .)")
    p.add_argument("--run", default=DEFAULT_RUN, help=f"run directory (default: {DEFAULT_RUN})")
    p.add_argument("--flame", help="flame binary (default: <root>/target/release/flame)")
    p.add_argument("--rustc", default=shutil.which("rustc") or
                   str(Path.home() / ".cargo/bin/rustc"))
    p.add_argument("--tasks", default=str(DEFAULT_TASKS))
    p.add_argument("--only", choices=["complete", "fix"], help="run one task type")
    p.add_argument("--seeds", type=int, default=3, help="samples per task (default: 3)")
    p.add_argument("--max-tokens", type=int, default=120)
    p.add_argument("--temperature", type=float, default=0.5)
    p.add_argument("--fix-lines", type=int, default=4,
                   help="lines after `help:` that are judged (default: 4)")
    p.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1),
                   help="samples generated at the same time (default: 4, or fewer CPUs)")
    p.add_argument("--gpu", action="store_true", help="do not pass --cpu to flame")
    p.add_argument("--out", help="save every sample and the scores as JSON")
    p.add_argument("--judge", choices=["substring", "compile"], default="substring",
                   help="how to score fix tasks: substring match (default) or "
                        "compile-verify (extract LL+/LL- patch, apply, check error gone)")
    args = p.parse_args()

    args.root = str(Path(args.root).expanduser().resolve())
    args.flame = str(Path(args.flame).expanduser().resolve()) if args.flame else \
        str(Path(args.root) / "target/release/flame")
    for path, what in [(args.flame, "flame binary"), (args.rustc, "rustc"),
                       (Path(args.root) / args.run / "config.toml", "trained run")]:
        if not Path(path).exists():
            sys.exit(f"error: {what} not found at {path}")

    tasks = json.loads(Path(args.tasks).read_text())["tasks"]
    if args.only:
        tasks = [t for t in tasks if t["kind"] == args.only]
    seeds = list(range(1, args.seeds + 1))
    print(f"FLAME task eval: {len(tasks)} tasks x {len(seeds)} seeds, run {args.run}, "
          f"{args.jobs} jobs", flush=True)

    results, started = [], time.time()
    with tempfile.TemporaryDirectory(prefix="flame-eval-") as tmp, \
            ThreadPoolExecutor(max_workers=args.jobs) as pool:
        prompts = {t["id"]: build_fix_prompt(args, t, Path(tmp)) for t in tasks
                   if t["kind"] == "fix"}

        def one_sample(task, seed):
            workdir = Path(tmp) / f"{task['id']}-{seed}"  # each sample compiles alone
            workdir.mkdir(exist_ok=True)
            if task["kind"] == "complete":
                rec = eval_complete(args, task, seed, workdir)
            else:
                rec = eval_fix(args, task, seed, prompts[task["id"]], workdir)
            rec["seed"] = seed
            return rec

        # Submit everything up front; print tasks in order as each one finishes.
        futures = [[pool.submit(one_sample, t, s) for s in seeds] for t in tasks]
        for task, task_futures in zip(tasks, futures):
            prompt = prompts.get(task["id"])
            samples = [f.result() for f in task_futures]
            passed = sum(s["passed"] for s in samples)
            stages = ", ".join(s["stage"] for s in samples)
            print(f"  [{task['kind']:8}] {task['id']:22} {passed}/{len(samples)}  ({stages})", flush=True)
            results.append({"id": task["id"], "kind": task["kind"],
                            "prompt": prompt or task["prompt"], "samples": samples})

    print(f"\nScores ({time.time() - started:.0f} s):")
    summary = {}
    for kind in ["complete", "fix"]:
        rs = [r for r in results if r["kind"] == kind]
        if not rs:
            continue
        total = sum(len(r["samples"]) for r in rs)
        good = sum(s["passed"] for r in rs for s in r["samples"])
        anyk = sum(any(s["passed"] for s in r["samples"]) for r in rs)
        summary[kind] = {"tasks": len(rs), "samples": total, "passed": good,
                         "rate": good / total, f"any@{len(seeds)}": anyk / len(rs)}
        label = "code completion (compiles + tests pass)" if kind == "complete" \
            else "error fixing (known fix in help text)"
        print(f"  {label}: {good}/{total} samples = {good / total:.0%}, "
              f"any@{len(seeds)} = {anyk}/{len(rs)} tasks")
        if kind == "complete":
            comp = sum(s["stage"] in ("pass", "test") for r in rs for s in r["samples"])
            print(f"    compiled at all: {comp}/{total} = {comp / total:.0%}")

    if args.out:
        report = {"run": args.run, "seeds": seeds, "max_tokens": args.max_tokens,
                  "temperature": args.temperature, "summary": summary, "tasks": results}
        Path(args.out).write_text(json.dumps(report, indent=2))
        print(f"\nAll samples saved to {args.out}")

    if _MLFLOW and summary and _dh.setup():
        run_label = Path(args.run).name
        with mlflow.start_run(run_name=f"eval-{run_label}"):
            mlflow.log_params({
                "eval_run":    args.run,
                "seeds":       args.seeds,
                "max_tokens":  args.max_tokens,
                "temperature": args.temperature,
            })
            for kind, s in summary.items():
                prefix = kind
                mlflow.log_metrics({
                    f"{prefix}_rate":              s["rate"],
                    f"{prefix}_passed":            s["passed"],
                    f"{prefix}_samples":           s["samples"],
                    f"{prefix}_any_at_{args.seeds}": s[f"any@{args.seeds}"],
                })

    return 0


if __name__ == "__main__":
    sys.exit(main())
