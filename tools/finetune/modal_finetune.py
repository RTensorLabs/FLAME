#!/usr/bin/env python3
"""Fine-tune the FLAME 30M model on Lintless error→help data using Modal.

Setup:
  pip install modal
  modal setup              # authenticate once
  modal secret create dagshub-token DAGSHUB_USER_TOKEN=<your_token>  # optional

Quick smoke-test (10 steps, should finish in ~2 min):
  Set max_steps = 10 in configs/lintless-finetune.toml, then:
  modal run tools/finetune/modal_finetune.py

Full run (300 steps, ~$0.30 on A10G):
  Set max_steps = 300, then:
  modal run tools/finetune/modal_finetune.py

The fine-tuned checkpoint is saved to a Modal Volume (flame-finetune-vol) and
downloaded locally to runs/lintless-finetune/checkpoints/latest/.

Requires:
  tools/finetune/lintless_train.jsonl   built by build_dataset.py
  data/tokenizers/rust-en-8k.json       tokenizer
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parents[2]   # …/FLAME
VOL_MOUNT = Path("/vol")
RUN_NAME  = "lintless-finetune"

# ---------------------------------------------------------------------------
# Modal image — files bundled in via add_local_file so they exist in container
# ---------------------------------------------------------------------------

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.3.1",
        "safetensors>=0.4",
        "numpy",
        "mlflow>=2.0",
        "dagshub>=0.3",
    )
    .add_local_file(
        str(REPO_ROOT / "data" / "tokenizers" / "rust-en-8k.json"),
        "/assets/tokenizer.json",
    )
    .add_local_file(
        str(REPO_ROOT / "tools" / "finetune" / "lintless_train.jsonl"),
        "/assets/lintless_train.jsonl",
    )
    .add_local_file(
        str(REPO_ROOT / "runs" / "rust-30m-dgx-20261102-stage2" /
            "checkpoints" / "latest" / "model.safetensors"),
        "/assets/base_model.safetensors",
    )
    .add_local_file(
        str(REPO_ROOT / "configs" / "lintless-finetune.toml"),
        "/assets/config.toml",
    )
    .add_local_file(
        str(REPO_ROOT / "tools" / "torch_backend.py"),
        "/assets/torch_backend.py",
    )
    .add_local_file(
        str(REPO_ROOT / "tools" / "dagshub_setup.py"),
        "/assets/dagshub_setup.py",
    )
)

app = modal.App("flame-lintless-finetune", image=image)
vol = modal.Volume.from_name("flame-finetune-vol", create_if_missing=True)

# ---------------------------------------------------------------------------
# Data preparation — tokenise lintless_train.jsonl inside the container
# ---------------------------------------------------------------------------

PREP_SCRIPT = r"""
import json, struct, math, sys
from pathlib import Path


def load_tokenizer(path):
    data = json.loads(Path(path).read_text())
    vocab = data["vocab"]
    merges = data.get("merges", [])
    id2tok = {v: k for k, v in vocab.items()}
    return vocab, merges, id2tok


def bpe_encode(text, vocab, merges, id2tok):
    ids = []
    for b in text.encode("utf-8"):
        ch = chr(b)
        if ch in vocab:
            ids.append(vocab[ch])
        else:
            ids.append(vocab.get(f"<0x{b:02X}>", 0))

    merge_map = {}
    for i, m in enumerate(merges):
        parts = m.split(" ", 1)
        if len(parts) == 2:
            merge_map[(parts[0], parts[1])] = i

    while True:
        best_rank = len(merges)
        best_pos = -1
        for i in range(len(ids) - 1):
            pair = (id2tok.get(ids[i], ""), id2tok.get(ids[i + 1], ""))
            rank = merge_map.get(pair, len(merges))
            if rank < best_rank:
                best_rank, best_pos = rank, i
        if best_pos < 0:
            break
        a = id2tok.get(ids[best_pos], "")
        b = id2tok.get(ids[best_pos + 1], "")
        merged = vocab.get(a + b)
        if merged is None:
            break
        ids = ids[:best_pos] + [merged] + ids[best_pos + 2:]

    return ids


tok_path  = sys.argv[1]
jsonl     = sys.argv[2]
out_train = sys.argv[3]
out_val   = sys.argv[4]

vocab, merges, id2tok = load_tokenizer(tok_path)
eos = vocab.get("<|endoftext|>", 0)

all_ids = []
for line in Path(jsonl).read_text().strip().splitlines():
    entry = json.loads(line)
    text = entry["prompt"] + entry["completion"] + "\n"
    all_ids.extend(bpe_encode(text, vocab, merges, id2tok))
    all_ids.append(eos)

split = int(len(all_ids) * 0.95)
train_ids, val_ids = all_ids[:split], all_ids[split:]

def write_tokens(path, tokens):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        for t in tokens:
            f.write(struct.pack("<I", t))

write_tokens(out_train, train_ids)
write_tokens(out_val, val_ids)
print(f"train {len(train_ids):,} tokens  val {len(val_ids):,} tokens", flush=True)
"""

# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

TRAIN_SCRIPT = r"""
import json, math, signal, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).parent))
from torch_backend import Model, optimizer

try:
    import mlflow
    import dagshub_setup as _dh
    _MLFLOW = True
except ImportError:
    _MLFLOW = False

import tomllib

config_path  = Path(sys.argv[1])
run_dir      = Path(sys.argv[2])
weights_path = Path(sys.argv[3])
data_train   = Path(sys.argv[4])
data_val     = Path(sys.argv[5])

cfg  = tomllib.loads(config_path.read_text())
mc   = cfg["model"]
tc   = cfg["train"]

SEQ    = tc["seq_len"]
BS     = tc["micro_batch_size"]
ACCUM  = tc.get("grad_accum_steps", 1)
STEPS  = tc["max_steps"]
LR     = tc["lr"]
MIN_LR = tc.get("min_lr", 0)
WARMUP = tc.get("warmup_steps", 50)
CLIP   = tc.get("grad_clip", 1.0)
EVAL_EVERY = tc.get("eval_every", 100)


def load_tokens(path):
    raw = path.read_bytes()
    return np.frombuffer(raw, dtype="<u4").copy()


train_tok = load_tokens(data_train)
val_tok   = load_tokens(data_val)
print(f"train {len(train_tok):,} tokens  val {len(val_tok):,} tokens", flush=True)

rng = np.random.default_rng(tc.get("seed", 42))


def get_batch(tokens, bs, seq):
    if len(tokens) < bs * seq + 1:
        tokens = np.tile(tokens, math.ceil((bs * seq + 1) / len(tokens)))
    ix = rng.integers(0, len(tokens) - seq - 1, size=bs)
    x = np.stack([tokens[i: i + seq] for i in ix])
    y = np.stack([tokens[i + 1: i + seq + 1] for i in ix])
    return (torch.from_numpy(x.astype(np.int64)).cuda(),
            torch.from_numpy(y.astype(np.int64)).cuda())


def val_loss_avg(model, steps=20):
    model.eval()
    losses = []
    with torch.no_grad():
        for _ in range(steps):
            x, y = get_batch(val_tok, BS, SEQ)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model.loss(x, y)
            losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


def lr_at(step):
    if step < WARMUP:
        return LR * (step + 1) / WARMUP
    t = (step - WARMUP) / max(1, STEPS - WARMUP)
    return MIN_LR + 0.5 * (LR - MIN_LR) * (1 + math.cos(math.pi * t))


weights = {k: v.cuda() for k, v in load_file(weights_path).items()}
model   = Model(weights, mc).cuda()
opt     = optimizer(model, LR, betas=(0.9, 0.95), weight_decay=0.1)
print(f"Loaded weights from {weights_path}", flush=True)

ckpt_dir     = run_dir / "checkpoints" / "latest"
best_dir     = run_dir / "checkpoints" / "best"
metrics_path = run_dir / "metrics.jsonl"
ckpt_dir.mkdir(parents=True, exist_ok=True)
best_dir.mkdir(parents=True, exist_ok=True)

if _MLFLOW and _dh.setup():
    mlflow.start_run(run_name=run_dir.name)
    mlflow.log_params({
        "base_model": "rust-30m-dgx-20261102-stage2",
        "lr": LR, "min_lr": MIN_LR, "warmup_steps": WARMUP,
        "max_steps": STEPS, "batch_size": BS,
        "grad_accum_steps": ACCUM, "seq_len": SEQ,
    })

interrupted = []
signal.signal(signal.SIGTERM, lambda *_: interrupted.append("shutdown"))
signal.signal(signal.SIGINT,  lambda *_: interrupted.append("Ctrl+C"))

best_val = float("inf")
print(f"Fine-tuning {STEPS} steps  LR={LR}  seq={SEQ}  bs={BS}x{ACCUM}", flush=True)

for step in range(1, STEPS + 1):
    if interrupted:
        break

    lr = lr_at(step - 1)
    for pg in opt.param_groups:
        pg["lr"] = lr

    opt.zero_grad()
    total_loss = 0.0
    t0 = time.monotonic()

    for _ in range(ACCUM):
        x, y = get_batch(train_tok, BS, SEQ)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model.loss(x, y) / ACCUM
        loss.backward()
        total_loss += loss.item()

    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP).item()
    opt.step()
    tok_s = BS * SEQ * ACCUM / max(time.monotonic() - t0, 1e-6)

    if step % 10 == 0:
        print(f"step {step:4d}/{STEPS}  loss {total_loss:.4f}  "
              f"lr {lr:.2e}  norm {norm:.3f}  {tok_s:.0f} tok/s", flush=True)

    with metrics_path.open("a") as f:
        f.write(json.dumps({"step": step, "loss": total_loss,
                            "lr": lr, "grad_norm": norm}) + "\n")

    if _MLFLOW and mlflow.active_run():
        mlflow.log_metrics({"train_loss": total_loss, "lr": lr,
                            "grad_norm": norm}, step=step)

    if step % EVAL_EVERY == 0 or step == STEPS:
        v = val_loss_avg(model)
        print(f"  val_loss {v:.4f}  perplexity {math.exp(v):.2f}", flush=True)
        with metrics_path.open("a") as f:
            f.write(json.dumps({"step": step, "val_loss": v}) + "\n")
        if _MLFLOW and mlflow.active_run():
            mlflow.log_metrics({"val_loss": v, "perplexity": math.exp(v)}, step=step)
        if v < best_val:
            best_val = v
            save_file({n: p.detach().float() for n, p in zip(model.names, model.params)},
                      str(best_dir / "model.safetensors"))

save_file({n: p.detach().float() for n, p in zip(model.names, model.params)},
          str(ckpt_dir / "model.safetensors"))
(ckpt_dir / "state.json").write_text(json.dumps({
    "step": step, "best_val_loss": best_val, "sessions": 1,
    "tokens_seen": 0, "train_seconds": 0.0,
}))
print(f"Checkpoint saved to {ckpt_dir}", flush=True)

if _MLFLOW and mlflow.active_run():
    mlflow.end_run()

reason = interrupted[0] if interrupted else "completed"
print(f"Done ({reason})  best_val={best_val:.4f}", flush=True)
"""

# ---------------------------------------------------------------------------
# Modal function
# ---------------------------------------------------------------------------

@app.function(
    gpu="A10G",
    timeout=60 * 60,
    volumes={str(VOL_MOUNT): vol},
    secrets=[modal.Secret.from_name("dagshub-token")],
)
def finetune():
    import shutil
    import subprocess
    import tempfile

    tmp     = Path(tempfile.mkdtemp())
    run_dir = VOL_MOUNT / RUN_NAME

    # Copy bundled assets into temp working dir
    for name in ["tokenizer.json", "lintless_train.jsonl", "base_model.safetensors",
                 "config.toml", "torch_backend.py", "dagshub_setup.py"]:
        shutil.copy(f"/assets/{name}", tmp / name)

    (tmp / "prep.py").write_text(PREP_SCRIPT)
    (tmp / "train.py").write_text(TRAIN_SCRIPT)

    data_train = tmp / "data" / "train.bin"
    data_val   = tmp / "data" / "val.bin"

    print("Tokenising fine-tune data...", flush=True)
    subprocess.run(
        ["python3", str(tmp / "prep.py"),
         str(tmp / "tokenizer.json"),
         str(tmp / "lintless_train.jsonl"),
         str(data_train), str(data_val)],
        check=True,
    )

    print("Starting fine-tune...", flush=True)
    subprocess.run(
        ["python3", str(tmp / "train.py"),
         str(tmp / "config.toml"),
         str(run_dir),
         str(tmp / "base_model.safetensors"),
         str(data_train), str(data_val)],
        check=True,
        env={**os.environ, "PYTHONPATH": str(tmp)},
    )

    vol.commit()
    print(f"Checkpoint committed to Modal Volume: {run_dir}", flush=True)


# ---------------------------------------------------------------------------
# Local entrypoint
# ---------------------------------------------------------------------------

@app.local_entrypoint()
def main():
    print("Launching fine-tune on Modal A10G (~$1.10/hr)...")
    print("Estimated time: 10–15 min for 300 steps")
    print("Estimated cost: ~$0.20–$0.30")
    print()
    finetune.remote()

    local_out = REPO_ROOT / "runs" / RUN_NAME / "checkpoints" / "latest"
    local_out.mkdir(parents=True, exist_ok=True)

    print(f"Downloading checkpoint to {local_out} ...")
    for entry in vol.listdir(f"{RUN_NAME}/checkpoints/latest"):
        dest = local_out / Path(entry.path).name
        dest.write_bytes(b"".join(vol.read_file(entry.path)))
        print(f"  {dest}")

    print("\nDone. Run eval with:")
    print(f"  python3 tools/task_eval.py --only fix --seeds 5 "
          f"--run runs/{RUN_NAME} --out lintless_eval.json")
