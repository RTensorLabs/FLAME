#!/usr/bin/env python3
"""Register a Lintless checkpoint in the DagHub MLflow Model Registry.

Creates a new MLflow run that logs:
  - training params (steps, dataset, lr)
  - eval metrics (fix_rate, any@5, fix_passed)
  - model weights as artifact
Then registers it under the name "lintless-30m".

Each call creates the next version number automatically:
  v1 = 300-step run  (fix_rate=7.5%)
  v2 = 800-step run  (fix_rate=?)
  ...

Usage:
  python3 tools/finetune/register_model.py \\
      --run-dir runs/lintless-finetune \\
      --eval    lintless_eval.json \\
      --steps   300 \\
      --dataset lintless_train_v2

To roll back: load model weights from any version via DagHub UI or:
  client = mlflow.tracking.MlflowClient()
  v = client.get_model_version("lintless-30m", "1")
  mlflow.artifacts.download_artifacts(v.source, dst_path="runs/rollback/")
"""
import argparse
import json
from pathlib import Path

import mlflow
import dagshub


DAGSHUB_USER = "Rohxn08"
DAGSHUB_REPO = "FLAME"
MODEL_NAME   = "lintless-30m"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", default="runs/lintless-finetune",
                   help="path to the checkpoint run directory")
    p.add_argument("--eval",    default="lintless_eval.json",
                   help="path to task_eval.py output JSON")
    p.add_argument("--steps",   type=int, default=None,
                   help="training steps (read from state.json if omitted)")
    p.add_argument("--dataset", default="lintless_train_v2",
                   help="training dataset name, for the registry tag")
    p.add_argument("--lr",      type=float, default=3e-5)
    return p.parse_args()


def main():
    args = parse_args()

    run_dir    = Path(args.run_dir)
    checkpoint = run_dir / "checkpoints" / "latest"
    weights    = checkpoint / "model.safetensors"
    state_file = checkpoint / "state.json"
    eval_file  = Path(args.eval)

    # Validate paths
    for p in [weights, eval_file]:
        if not p.exists():
            raise FileNotFoundError(p)

    # Read state.json for step count if not provided
    steps = args.steps
    if steps is None and state_file.exists():
        steps = json.loads(state_file.read_text()).get("step", 0)

    # Read DVC hash for the dataset so the model version is linked to exact data
    dataset_hash = None
    dvc_file = Path(f"tools/finetune/{args.dataset}.jsonl.dvc")
    if dvc_file.exists():
        dvc_data = json.loads(dvc_file.read_text().replace("outs:\n", "").strip()
                              ) if dvc_file.suffix == ".json" else None
        # DVC files are YAML; parse the md5 field directly
        for line in dvc_file.read_text().splitlines():
            if "md5:" in line:
                dataset_hash = line.split("md5:")[-1].strip()
                break

    # Read eval results
    eval_data = json.loads(eval_file.read_text())
    fix       = eval_data["summary"]["fix"]
    fix_rate  = fix["rate"]          # e.g. 0.075
    any_at_5  = fix["any@5"]         # e.g. 0.25
    passed    = fix["passed"]        # e.g. 3
    samples   = fix["samples"]       # e.g. 40

    # Connect to DagHub MLflow
    dagshub.init(repo_owner=DAGSHUB_USER, repo_name=DAGSHUB_REPO, mlflow=True)

    run_name = f"lintless-{args.dataset}-step{steps}"
    print(f"Creating MLflow run: {run_name}")

    with mlflow.start_run(run_name=run_name) as run:
        run_id = run.info.run_id

        # Params
        params = {
            "steps":   steps,
            "dataset": args.dataset,
            "lr":      args.lr,
            "seeds":   len(eval_data.get("seeds", [5])),
        }
        if dataset_hash:
            params["dataset_hash"] = dataset_hash
        mlflow.log_params(params)

        # Metrics
        mlflow.log_metrics({
            "fix_rate":    fix_rate,
            "any_at_5":    any_at_5,
            "fix_passed":  passed,
            "fix_samples": samples,
        })

        # Upload model weights
        print(f"Uploading weights ({weights.stat().st_size / 1e6:.0f} MB)...")
        mlflow.log_artifact(str(weights), artifact_path="model")

        # Register in Model Registry
        model_uri = f"runs:/{run_id}/model"
        mv = mlflow.register_model(model_uri, MODEL_NAME)

        # Tag with key info
        client = mlflow.tracking.MlflowClient()
        client.set_model_version_tag(MODEL_NAME, mv.version, "steps",    str(steps))
        client.set_model_version_tag(MODEL_NAME, mv.version, "fix_rate", f"{fix_rate:.1%}")
        client.set_model_version_tag(MODEL_NAME, mv.version, "dataset",  args.dataset)

    print()
    print(f"Registered  : {MODEL_NAME} v{mv.version}")
    print(f"Run ID      : {run_id}")
    print(f"Steps       : {steps}")
    print(f"fix_rate    : {fix_rate:.1%}  ({passed}/{samples})")
    print(f"any@5       : {any_at_5:.1%}")
    print()
    print("To roll back to this version later:")
    print(f"  client = mlflow.tracking.MlflowClient()")
    print(f"  v = client.get_model_version('{MODEL_NAME}', '{mv.version}')")
    print(f"  mlflow.artifacts.download_artifacts(v.source, dst_path='runs/rollback/')")


if __name__ == "__main__":
    main()
