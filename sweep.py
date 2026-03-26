"""
Hyperparameter sweep for BERT MLM using Optuna.

Usage:
    python sweep.py [--n-trials 30] [--epochs 20] [--study-name my_sweep]

The best config is printed at the end. Re-run train.sh with those args for a
full-length training run.
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import optuna
from optuna.samplers import TPESampler


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--n-trials", type=int, default=30)
    p.add_argument("--epochs", type=int, default=20,
                   help="Epochs per trial (use fewer than full run to save time)")
    p.add_argument("--study-name", type=str, default="bert_mlm_sweep")
    p.add_argument("--storage", type=str, default=None,
                   help="Optuna storage URL (e.g. sqlite:///sweep.db). "
                        "Omit for in-memory (results lost on exit).")
    p.add_argument("--train-file", type=str, default="phase_1_data/train.txt")
    p.add_argument("--eligible-file", type=str, default="phase_1_data/vocab_eligible.txt")
    return p.parse_args()


def extract_best_metric(output_dir: Path) -> float:
    """Parse val_abs_acc from the best checkpoint filename."""
    ckpt_dir = output_dir / "checkpoints"
    if not ckpt_dir.exists():
        return 0.0
    ckpts = list(ckpt_dir.glob("*.ckpt"))
    if not ckpts:
        return 0.0
    # Checkpoint name: bert-mlm-{epoch}-{val_overall_score}-{val_abs_acc}-{val_rel_acc}.ckpt
    best = 0.0
    for ckpt in ckpts:
        m = re.search(r"val_abs_acc=([0-9.]+)", ckpt.name)
        if m:
            best = max(best, float(m.group(1)))
    return best


def objective(trial: optuna.Trial, base_args: argparse.Namespace) -> float:
    # --- search space ---
    hidden_size = trial.suggest_categorical("hidden_size", [256, 512])
    num_attention_heads = trial.suggest_categorical("num_attention_heads", [4, 8])
    num_hidden_layers = trial.suggest_int("num_hidden_layers", 2, 6)
    intermediate_size = trial.suggest_categorical(
        "intermediate_size", [512, 1024, 2048]
    )
    max_length = 128
    learning_rate = trial.suggest_float("learning_rate", 5e-5, 5e-4, log=True)
    weight_decay = trial.suggest_float("weight_decay", 0.01, 0.1)
    warmup_ratio = trial.suggest_float("warmup_ratio", 0.05, 0.2)
    dropout_prob = trial.suggest_float("dropout_prob", 0.1, 0.3)

    output_dir = Path(f"outputs/trial_{trial.number}")

    cmd = [
        sys.executable, "main.py", "train",
        "--train-file", base_args.train_file,
        "--eligible-file", base_args.eligible_file,
        "--output-dir", str(output_dir),
        "--max-epochs", str(base_args.epochs),
        "--hidden-size", str(hidden_size),
        "--num-hidden-layers", str(num_hidden_layers),
        "--num-attention-heads", str(num_attention_heads),
        "--intermediate-size", str(intermediate_size),
        "--max-length", "128",
        "--learning-rate", str(learning_rate),
        "--weight-decay", str(weight_decay),
        "--warmup-ratio", str(warmup_ratio),
        "--dropout-prob", str(dropout_prob),
        "--use-augmentation",
        "--multi-mask-ratio", "0.5",
        "--num-workers", "0",
    ]

    print(f"\n[Trial {trial.number}] Running: {' '.join(cmd)}\n")
    result = subprocess.run(cmd, capture_output=False, text=True)

    if result.returncode != 0:
        print(f"[Trial {trial.number}] Training failed.")
        return 0.0

    val_abs_acc = extract_best_metric(output_dir)
    print(f"[Trial {trial.number}] val_abs_acc = {val_abs_acc:.4f}")
    return val_abs_acc


def main():
    args = parse_args()

    study = optuna.create_study(
        study_name=args.study_name,
        direction="maximize",
        sampler=TPESampler(seed=123),
        storage=args.storage,
        load_if_exists=True,
    )

    study.optimize(
        lambda trial: objective(trial, args),
        n_trials=args.n_trials,
    )

    print("\n" + "=" * 60)
    print("Best trial:")
    t = study.best_trial
    print(f"  val_abs_acc : {t.value:.4f}")
    print("  Params:")
    for k, v in t.params.items():
        print(f"    {k}: {v}")

    # Print the equivalent train.sh command
    p = t.params
    cmd = (
        f"python main.py train \\\n"
        f"  --train-file {args.train_file} \\\n"
        f"  --eligible-file {args.eligible_file} \\\n"
        f"  --hidden-size {p['hidden_size']} \\\n"
        f"  --num-hidden-layers {p['num_hidden_layers']} \\\n"
        f"  --num-attention-heads {p['num_attention_heads']} \\\n"
        f"  --intermediate-size {p['intermediate_size']} \\\n"
        f"  --max-length {p['max_length']} \\\n"
        f"  --learning-rate {p['learning_rate']:.2e} \\\n"
        f"  --weight-decay {p['weight_decay']:.4f} \\\n"
        f"  --warmup-ratio {p['warmup_ratio']:.4f} \\\n"
        f"  --dropout-prob {p['dropout_prob']:.4f} \\\n"
        f"  --use-augmentation \\\n"
        f"  --output-dir outputs/best"
    )
    print("\nFull training command with best params:")
    print(cmd)

    # Save results
    results = {
        "best_val_abs_acc": t.value,
        "best_params": t.params,
        "all_trials": [
            {"number": tr.number, "value": tr.value, "params": tr.params}
            for tr in study.trials
        ],
    }
    out_path = Path("outputs/sweep_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
