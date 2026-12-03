# FLAME — Claude Code Context

This file is the first thing Claude Code reads in every session. Keep it up to date.

---

## What this repo is

FLAME is a **Rust + Candle** framework for training small language models from scratch on a
single laptop or GPU. It is the engineering base for a research program on efficient,
edge-friendly AI.

**Three-repo ecosystem** — clone them next to each other:
```
code/
  FLAME/            ← this repo (framework + base model)
  flame-research/   ← research track: modular vs MoE vs dense experiments
  lintless/         ← Lintless application: fine-tuned Rust error explainer
```
`flame-research` and `lintless` both depend on the `flame` Rust library via relative path.

GitHub org: `RTensorLabs` — `https://github.com/RTensorLabs/FLAME`

---

## Codebase layout

```
crates/
  flame/        Rust library (all core logic — see below)
  flame-cli/    `flame` binary (thin CLI wrapper over the library)
  flame-wasm/   WebAssembly build for in-browser inference

configs/        TOML training configs (model + train + data sections)
tools/          Python helper scripts (GPU trainer, eval, DGX runner)
deploy/
  web/          Static HF Space (WebAssembly demo)
  hf-space/     Docker/Gradio route — ABANDONED (HF requires PRO)
docs/           All documentation (see docs/README.md)
examples/       overfit.txt (the Phase 1 sanity dataset)
```

### `crates/flame/src/` — library modules

| file | job |
|---|---|
| `config.rs` | TOML config types; config is frozen into the run dir at start |
| `tokenizer.rs` | Byte tokenizer + BPE trainer/encoder/decoder |
| `data.rs` | Memory-mapped token files, deterministic batching, weighted mixing |
| `nn.rs` | RMSNorm, RoPE, causal self-attention, SwiGLU, residual Block |
| `model.rs` | `LanguageModel`, `Transformer`, cross-entropy loss |
| `init.rs` | Seeded weight initialisation |
| `optim.rs` | Hand-written AdamW, warmup + cosine LR, grad clipping |
| `trainer.rs` | Training loop, validation, best-model tracking, ETA |
| `control.rs` | Ctrl+C, `--max-minutes`, PAUSE file |
| `checkpoint.rs` | Atomic safetensors saves; `state.json` for step/tokens/etc |
| `generate.rs` | Temperature + top-k sampling |
| `estimate.rs` | FLOP-based training time estimates |

### `tools/` — Python scripts

| file | job |
|---|---|
| `torch_train.py` | Optional BF16/fused-attention GPU trainer; feeds on the Rust batch-server for bit-identical batches; writes `metrics.jsonl` |
| `torch_backend.py` | PyTorch model reimplementation used by `torch_train.py` |
| `dgx_train.py` | DGX two-stage orchestrator: recovery archives, GitHub publisher |
| `task_eval.py` | Code-completion + error-fix eval; checks output with `rustc` |
| `eval_report.py` | Turns `task_eval.py` JSON into a Markdown report |
| `reference_check.py` | PyTorch cross-check (measured max diff 5e-7) |
| `fetch_corpus.sh` | Download/extract the four corpus sources |
| `fetch_english.py` | English subset fetcher |
| `cloud_setup.sh` | Bootstrap script for cloud GPU machines |

---

## The trained model

**`rust-30m-dgx-20261102`** — 29.89 M parameters, two stages:

| | stage 1 | stage 2 |
|---|---|---|
| steps | 7,500 | 2,500 |
| tokens | ~1 B | ~330 M |
| Rust code | 59% | 50% |
| English | 35% | 29.5% |
| Rust docs | 6% | 20% |
| rustc errors | — | 0.5% |
| config | `configs/dgx-30m-stage1.toml` | `configs/dgx-30m-stage2.toml` |

Stage 2 is the **annealing** pass — higher Rust docs weight + rustc error messages,
so the Lintless fine-tune has a better starting point.

Architecture: `d_model=512`, `n_layers=8`, `n_heads=8`, `max_seq_len=1024`, 8k BPE tokenizer
(`data/tokenizers/rust-en-8k.json`).

**Run ID used throughout the codebase:** `rust-30m-dgx-20261102`

---

## Checkpoint / run layout

```
runs/<run-name>/
  checkpoints/
    latest/          current weights
      state.json     step, tokens_seen, sessions, best_val_loss, ...
      model.safetensors
      optim.safetensors
    best/            checkpoint with lowest val_loss so far
  config.toml        frozen at run start (model/data sections locked)
  metrics.jsonl      one JSON line per logged step: step, loss, lr, grad_norm, val_loss
  sessions.log       session start/stop audit trail
```

`metrics.jsonl` is the canonical metrics source for MLflow integration.

---

## Build commands

```bash
# CPU build (works everywhere)
cargo build --release

# GPU build (needs CUDA toolkit / nvcc on PATH)
cargo build --release --features cuda

# Tests — run before any significant change
cargo test --release          # ~30 s; covers causality, overfit, resume exactness, Ctrl+C

# Sanity smoke-test (CPU, ~2 min)
cargo build --release
./target/release/flame train --config configs/rust-smoke.toml --run runs/smoke
```

**WebAssembly build** (browser demo only):
```bash
deploy/web/build.sh           # requires wasm-pack; outputs into deploy/web/out/
```

---

## Key CLI commands

```bash
flame train  --config <cfg> --run <dir>  [--max-minutes N] [--steps N] [--fresh]
flame status --run <dir>
flame eval   --run <dir>
flame generate --run <dir> --prompt "..." [--max-tokens 200] [--temperature 0.8] [--cpu]
flame params   --config <cfg>
flame estimate --config <cfg> [--tflops N]
flame tokenizer train --input <file> --vocab-size 8192 --out <json>
flame prepare --input <dir> --tokenizer <json> --out <dir>
```

Python GPU trainer:
```bash
python3 tools/torch_train.py --config configs/dgx-30m-stage1.toml --run runs/<name>
```

Task evaluation:
```bash
python3 tools/task_eval.py --root ~/flame-model --seeds 5 --out report.json
python3 tools/eval_report.py --model "stage2=report.json" --title "FLAME 30M"
```

---

## Current project state (as of 2026-12)

### Done
- Full Rust framework: tokenizer, Transformer, training, eval, generation, CLI
- Pause/resume with bit-exact CPU replication and crash-safe checkpoints
- PyTorch cross-check (max diff 5e-7)
- 30M Rust + English base model trained on DGX (`rust-30m-dgx-20261102`)
- Task eval (compile + error-fix checks via `rustc`): `tools/task_eval.py`
- In-browser WebAssembly demo live at `https://huggingface.co/spaces/Rohxn08/flame-30m-rust`
  - Built by `deploy/web/build.sh`; weights are f16 (58 MB); ~2 tokens/s (no KV cache)
  - Re-upload: `hf upload Rohxn08/flame-30m-rust <out-dir> . --repo-type space`

### In progress / next
- **DVC + MLflow integration** (DagHub as remote for both)
  - MLflow to log metrics from `tools/torch_train.py` and task eval results
  - DVC to version `data/` and `runs/` artifacts
  - User's DagHub username/repo needed to wire the remote
- **Lintless fine-tune on Modal**
  - Fine-tune the stage-2 base model on error→fix pairs from the Lintless dataset
  - Keep the 8 eval error programs OUT of fine-tune data (they're the test set)
  - Modal $30 credits — check balance at modal.com before starting
  - Compare stage-2 vs fine-tuned with `task_eval.py`
- **KV cache** — the obvious speedup for the browser demo (~2 tokens/s → much faster)
  - Also ties into the attention/RoPE tutoring track (see learning context below)

### Roadmap items (not started)
- Memory-efficient attention (recompute in backward) for 2k–8k context
- Fused training in Candle core
- 100M model (only if 30M Lintless isn't good enough)

---

## External connections

| service | what | detail |
|---|---|---|
| GitHub | source, checkpoint releases | `RTensorLabs/FLAME`; DGX runner publishes checkpoint tarballs as releases |
| DagHub | ML experiment tracking + DVC remote | repo already connected; MLflow/DVC integration pending |
| HuggingFace | model weights + live demo | `Rohxn08/flame-rust-30m` (weights), `Rohxn08/flame-30m-rust` (Space) |
| Modal | fine-tune compute | A10G, ~$1–2/hr for a 30M model; check credit balance first |

---

## Data

`data/` is **not committed** (large binary files). It lives outside the repo or is managed
via DVC. Sources:

| name | dir | content |
|---|---|---|
| rust-code | `data/rust-code/` | Rust source files from crates.io |
| rust-docs | `data/rust-docs/` | Rust documentation |
| rustc-errors | `data/rustc-errors/` | Compiler diagnostic explanations |
| english | `data/english/` | English text (Wikipedia subset etc.) |
| tokenizer | `data/tokenizers/rust-en-8k.json` | 8192-token BPE vocab |

Fetch script: `tools/fetch_corpus.sh`. Details + licences: `docs/datasets.md`.

---

## User learning context

The user is learning FLAME's internals with Claude as tutor (plain English, one step at a
time — check understanding before continuing). Progress as of 2026-11-07:

**Covered:** beginners-guide (all), BPE tokenizer in depth, architecture §1/§4/§7/§9,
embeddings (lookup table, weight tying), RoPE step 1 (why positions are needed).

**Next topics:** attention (step by step), RoPE step 2 (how rotation works), SwiGLU,
RMSNorm, residuals, LM head, generation, then developer-guide.md.

**Watch for:** confuses gradient / optimizer / lr roles; thinks data sources are trained
sequentially rather than mixed.

---

## Code conventions to follow

- Rust core is the source of truth for model correctness; Python tools are optional accelerators.
- No comments explaining what code does — only why (hidden constraint, workaround, non-obvious invariant).
- No error handling for things that can't happen; validate only at system boundaries.
- Don't add abstractions beyond what the task requires.
- Tests run with `cargo test --release` (opt-level 2 — tensor math is slow unoptimised).
- `configs/` TOML: `[model]` and `[data]` are frozen after a run starts; only `[train]` can change.
- Keep the 8 eval tasks in `tools/eval/rust_tasks.json` out of any fine-tuning dataset.
