"""
FLAME Lintless Fine-tune on Colab T4
=====================================
Copy each cell (marked # %%) into a Colab code cell in order.

BEFORE YOU START:
  Runtime > Change runtime type > T4 GPU

FILES TO UPLOAD (Cell 3 tells you when):
  - data/rustc-ui-errors/rustc_tests_data.jsonl  (the training dataset)
  - data/tokenizers/rust-en-8k.json              (the tokenizer)

The base model weights are downloaded automatically from HuggingFace.
The fine-tuned model.safetensors is downloaded to your machine at the end.

Split:
  train  90% = 2,642 examples  (what the model learns from)
  val    10% =   294 examples  (tracks overfitting — loss logged each epoch)
  test        = 158 tasks      (rust_tasks.json eval, run locally after download)
"""

# %% ── Cell 1: Check GPU ────────────────────────────────────────────────────
import subprocess
r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total",
                    "--format=csv,noheader"], capture_output=True, text=True)
if r.returncode == 0:
    print("GPU:", r.stdout.strip())
else:
    print("NO GPU — go to Runtime > Change runtime type > T4 GPU and re-run")

# %% ── Cell 2: Install dependencies ────────────────────────────────────────
# safetensors  — load/save model weights
# tokenizers   — HuggingFace fast tokenizer (loads rust-en-8k.json directly)
# huggingface_hub — download base model from HF
import subprocess
subprocess.run(["pip", "install", "-q", "safetensors", "tokenizers", "huggingface_hub"],
               check=True)
print("Dependencies installed.")

# %% ── Cell 3: Upload dataset + tokenizer ──────────────────────────────────
# Upload these two files from your local machine when prompted:
#   data/rustc-ui-errors/rustc_tests_data.jsonl
#   data/tokenizers/rust-en-8k.json
from google.colab import files
print("Upload rustc_tests_data.jsonl and rust-en-8k.json when the dialog opens.")
uploaded = files.upload()
# After upload, files land in /content/ with their original names.
# If names differ, update the paths in Cell 5 and Cell 7 accordingly.
print("Uploaded:", list(uploaded.keys()))

# %% ── Cell 4: Download base model weights from HuggingFace ────────────────
from huggingface_hub import hf_hub_download
from pathlib import Path

HF_REPO = "Rohxn08/flame-rust-30m"

print(f"Downloading model weights from {HF_REPO}...")
model_path = hf_hub_download(repo_id=HF_REPO, filename="model.safetensors",
                              local_dir="/content/base_model")
print(f"Saved to: {model_path}  ({Path(model_path).stat().st_size / 1e6:.0f} MB)")

# %% ── Cell 5: Load dataset and split 90/10 ────────────────────────────────
import json, random

DATASET_PATH   = "/content/rustc_tests_data.jsonl"
TOKENIZER_PATH = "/content/rust-en-8k.json"
RANDOM_SEED    = 42

data = [json.loads(l) for l in Path(DATASET_PATH).read_text().splitlines() if l.strip()]
random.seed(RANDOM_SEED)
random.shuffle(data)

split    = int(0.9 * len(data))
train_data = data[:split]
val_data   = data[split:]

from collections import Counter
def code_dist(d):
    return dict(Counter(x["code"] for x in d).most_common())

print(f"Total  : {len(data)}")
print(f"Train  : {len(train_data)}  {code_dist(train_data)}")
print(f"Val    : {len(val_data)}   {code_dist(val_data)}")

# %% ── Cell 6: Load tokenizer and define tokenize function ─────────────────
from tokenizers import Tokenizer

tok = Tokenizer.from_file(TOKENIZER_PATH)
print(f"Vocab size: {tok.get_vocab_size()}")

def tokenize_pair(prompt: str, completion: str, max_len: int = 384):
    """
    Tokenize prompt+completion.  Returns (input_ids, loss_mask) where
    loss_mask = 0 on prompt tokens (we don't supervise those) and
    loss_mask = 1 on completion tokens (what the model must learn to predict).
    """
    prompt_ids     = tok.encode(prompt).ids
    full_ids       = tok.encode(prompt + completion).ids

    # Truncate to max_len
    full_ids = full_ids[:max_len]
    prompt_len = min(len(prompt_ids), len(full_ids))

    # Loss mask: 0 = prompt (no loss), 1 = completion (compute loss here)
    loss_mask = [0] * prompt_len + [1] * (len(full_ids) - prompt_len)
    return full_ids, loss_mask


def tokenize_dataset(data, max_len=384, min_completion_tokens=4):
    result = []
    skipped = 0
    for item in data:
        ids, mask = tokenize_pair(item["prompt"], item["completion"], max_len)
        # Skip if completion part is too short (nothing useful to learn)
        if sum(mask) < min_completion_tokens:
            skipped += 1
            continue
        result.append((ids, mask))
    print(f"  Tokenized {len(result)} examples  (skipped {skipped} short completions)")
    return result

print("Tokenizing train set...")
train_tok = tokenize_dataset(train_data)
print("Tokenizing val set...")
val_tok   = tokenize_dataset(val_data)

# %% ── Cell 7: Load the base model ─────────────────────────────────────────
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")

# Model config — matches the DGX 30M run exactly
CFG = {
    "d_model":      512,
    "n_layers":     8,
    "n_heads":      8,
    "max_seq_len":  1024,
    "vocab_size":   8192,
    "tie_embeddings": True,
    "rope_theta":   10000.0,
    "norm_eps":     1e-5,
}


class FLAMEModel(torch.nn.Module):
    """Minimal PyTorch reimplementation matching torch_backend.py weight names."""

    def __init__(self, weights: dict, cfg: dict):
        super().__init__()
        self.cfg   = cfg
        self.names = sorted(weights)
        self.params = torch.nn.ParameterList(
            [torch.nn.Parameter(weights[n]) for n in self.names])
        self.lookup = dict(zip(self.names, self.params))

        hd  = cfg["d_model"] // cfg["n_heads"]
        inv = cfg["rope_theta"] ** (
            -torch.arange(0, hd, 2, dtype=torch.float32) / hd)
        freqs = torch.outer(
            torch.arange(cfg["max_seq_len"], dtype=torch.float32), inv)
        emb = torch.cat((freqs, freqs), -1)
        self.register_buffer("cos", emb.cos(), persistent=False)
        self.register_buffer("sin", emb.sin(), persistent=False)

    def _norm(self, x, name):
        return (x.float() *
                torch.rsqrt(x.float().square().mean(-1, keepdim=True) +
                             self.cfg["norm_eps"]) *
                self.lookup[name]).to(x.dtype)

    def _rope(self, x):
        half = x.shape[-1] // 2
        rot  = torch.cat((-x[..., half:], x[..., :half]), -1)
        return (x.float() * self.cos[:x.shape[-2]] +
                rot.float() * self.sin[:x.shape[-2]]).to(x.dtype)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        w, c = self.lookup, self.cfg
        b, t  = ids.shape
        h, d  = c["n_heads"], c["d_model"]
        hd    = d // h
        x = F.embedding(ids, w["tok_emb.weight"])
        for i in range(c["n_layers"]):
            p = f"layers.{i}."
            a = self._norm(x, p + "attn_norm.weight")
            q, k, v = [
                F.linear(a, w[p + f"attn.{n}_proj.weight"])
                 .view(b, t, h, hd).transpose(1, 2)
                for n in ("q", "k", "v")]
            q, k = self._rope(q), self._rope(k)
            y = F.scaled_dot_product_attention(q, k, v,
                                               is_causal=True, dropout_p=0.0)
            x = x + F.linear(
                y.transpose(1, 2).reshape(b, t, d), w[p + "attn.o_proj.weight"])
            m  = self._norm(x, p + "mlp_norm.weight")
            g  = F.silu(F.linear(m, w[p + "mlp.gate.weight"]))
            u  = F.linear(m, w[p + "mlp.up.weight"])
            x  = x + F.linear(g * u, w[p + "mlp.down.weight"])
        x = self._norm(x, "norm.weight")
        lm_head = w["tok_emb.weight"] if c["tie_embeddings"] else w["lm_head.weight"]
        return F.linear(x, lm_head)

    def state_dict_fp32(self):
        return {n: p.detach().float().cpu().contiguous()
                for n, p in zip(self.names, self.params)}


weights = load_file(model_path, device=device)
model   = FLAMEModel(weights, CFG).to(device)

n_params = sum(p.numel() for p in model.parameters())
print(f"Model loaded — {n_params/1e6:.1f} M parameters")

# %% ── Cell 8: Collation helper ─────────────────────────────────────────────
def collate(batch, device):
    """Pad a list of (ids, mask) to the same length and return tensors."""
    max_len   = max(len(x[0]) for x in batch)
    ids_list, mask_list = [], []
    for ids, mask in batch:
        pad = max_len - len(ids)
        ids_list.append(ids  + [0] * pad)
        mask_list.append(mask + [0] * pad)
    return (torch.tensor(ids_list,  device=device, dtype=torch.long),
            torch.tensor(mask_list, device=device, dtype=torch.float32))

# %% ── Cell 9: Training loop ────────────────────────────────────────────────
# Hyperparameters — tuned for a 30M model on a T4
EPOCHS     = 3        # 3 passes through the data is enough for SFT
BATCH_SIZE = 16       # fits comfortably in T4 16 GB
LR         = 3e-5     # low LR — we're fine-tuning, not training from scratch
GRAD_CLIP  = 1.0
LOG_EVERY  = 50       # print train loss every N steps

opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01,
                         betas=(0.9, 0.95))

best_val_loss = float("inf")
best_state    = None
history       = []   # [{epoch, train_loss, val_loss}]

for epoch in range(EPOCHS):
    # ── Train ──────────────────────────────────────────────────────────────
    model.train()
    random.shuffle(train_tok)
    total_loss, steps = 0.0, 0

    for i in range(0, len(train_tok), BATCH_SIZE):
        batch = train_tok[i : i + BATCH_SIZE]
        ids, loss_mask = collate(batch, device)

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits  = model(ids[:, :-1])          # (B, T-1, V)
            targets = ids[:, 1:]                   # (B, T-1)
            mask    = loss_mask[:, 1:]             # shift mask alongside targets

            per_tok = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                targets.reshape(-1),
                reduction="none")
            loss = (per_tok * mask.reshape(-1)).sum() / mask.sum().clamp(min=1)

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        opt.step()

        total_loss += loss.item()
        steps += 1

        if steps % LOG_EVERY == 0:
            print(f"  epoch {epoch+1}  step {steps:4d}/{len(train_tok)//BATCH_SIZE}"
                  f"  train_loss={total_loss/steps:.4f}")

    train_loss = total_loss / max(steps, 1)

    # ── Validate ───────────────────────────────────────────────────────────
    model.eval()
    val_loss_sum, val_steps = 0.0, 0

    with torch.no_grad():
        for i in range(0, len(val_tok), BATCH_SIZE):
            batch = val_tok[i : i + BATCH_SIZE]
            ids, loss_mask = collate(batch, device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits  = model(ids[:, :-1])
                targets = ids[:, 1:]
                mask    = loss_mask[:, 1:]
                per_tok = F.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]),
                    targets.reshape(-1),
                    reduction="none")
                loss = (per_tok * mask.reshape(-1)).sum() / mask.sum().clamp(min=1)
            val_loss_sum += loss.item()
            val_steps    += 1

    val_loss = val_loss_sum / max(val_steps, 1)
    history.append({"epoch": epoch + 1,
                    "train_loss": round(train_loss, 4),
                    "val_loss":   round(val_loss, 4)})

    marker = ""
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_state    = model.state_dict_fp32()
        marker        = "  ← best so far, checkpoint saved"

    print(f"\nEpoch {epoch+1}/{EPOCHS}  "
          f"train={train_loss:.4f}  val={val_loss:.4f}{marker}\n")

print("Training complete.")
print("Loss history:")
for row in history:
    print(f"  epoch {row['epoch']}  train={row['train_loss']}  val={row['val_loss']}")

# %% ── Cell 10: Save fine-tuned weights ────────────────────────────────────
from safetensors.torch import save_file

out_dir = Path("/content/lintless-v4")
out_dir.mkdir(exist_ok=True)

weights_out = out_dir / "model.safetensors"
save_file(best_state, weights_out)
print(f"Saved best checkpoint ({weights_out.stat().st_size / 1e6:.0f} MB)  "
      f"val_loss={best_val_loss:.4f}")

# Save loss history alongside the weights
(out_dir / "train_history.json").write_text(json.dumps(history, indent=2))

# %% ── Cell 11: Download weights to your machine ───────────────────────────
from google.colab import files
files.download(str(weights_out))
files.download(str(out_dir / "train_history.json"))
print("Files sent to your browser downloads folder.")
print()
print("Next steps on your local machine:")
print("  1. Copy model.safetensors into runs/lintless-finetune/checkpoints/latest/")
print("  2. python3 tools/task_eval.py --only fix --seeds 1 \\")
print("         --run runs/lintless-finetune --out lintless_v4_eval.json")
print("  3. python3 tools/finetune/register_model.py \\")
print("         --run-dir runs/lintless-finetune --eval lintless_v4_eval.json \\")
print("         --steps 2642 --dataset rustc_tests_v1")
