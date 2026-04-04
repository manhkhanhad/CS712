"""
Evaluates individual best checkpoints and all ensemble combinations
on a fixed validation split from train.txt.
"""
import json, random
import torch
from pathlib import Path
from torch.utils.data import DataLoader
from data.mlm_data import (
    PAD_TOKEN, MASK_TOKEN, read_token_set, read_lines,
    infer_hash_bit_length, sentence_tokens,
    MaskedLMTrainDataset, collate_batches
)
from main import build_token_hash_values
from models import BertMLMModule

VOCAB_PATH    = Path("outputs/best/vocab.json")
TRAIN_FILE    = Path("phase_1_data/train.txt")
ELIGIBLE_FILE = Path("phase_1_data/vocab_eligible.txt")
SEED          = 42
VAL_SPLIT     = 0.1
BATCH_SIZE    = 64
MAX_LENGTH    = 128

# ── Checkpoint groups ──────────────────────────────────────────────────────────
CKPTS_BASE = [
    "outputs/saved_best/checkpoints/bert-mlm-epoch=17-val_overall_score=0.0000-val_abs_acc=0.2581-val_rel_acc=0.6926.ckpt",
    "outputs/old_trial_7/checkpoints/bert-mlm-epoch=14-val_overall_score=0.0000-val_abs_acc=0.2556-val_rel_acc=0.6948.ckpt",
    "outputs/best/checkpoints/bert-mlm-epoch=07-val_overall_score=0.0000-val_abs_acc=0.2526-val_rel_acc=0.6953.ckpt",
    "outputs/old_trial_4/checkpoints/bert-mlm-epoch=15-val_overall_score=0.0000-val_abs_acc=0.2441-val_rel_acc=0.6887.ckpt",
    "outputs/old_trial_8/checkpoints/bert-mlm-epoch=14-val_overall_score=0.0000-val_abs_acc=0.2441-val_rel_acc=0.6914.ckpt",
]

CKPTS_MM03 = [
    "outputs/trial_0/checkpoints/bert-mlm-epoch=15-val_overall_score=0.0000-val_abs_acc=0.2571-val_rel_acc=0.6968.ckpt",
    "outputs/trial_1/checkpoints/bert-mlm-epoch=19-val_overall_score=0.0000-val_abs_acc=0.2506-val_rel_acc=0.6886.ckpt",
    "outputs/trial_4/checkpoints/bert-mlm-epoch=17-val_overall_score=0.0000-val_abs_acc=0.2611-val_rel_acc=0.7001.ckpt",
    "outputs/trial_7/checkpoints/bert-mlm-epoch=19-val_overall_score=0.0000-val_abs_acc=0.2506-val_rel_acc=0.6886.ckpt",
]

CKPTS_MM05 = [
    "outputs/trial_1/checkpoints/bert-mlm-epoch=16-val_overall_score=0.0000-val_abs_acc=0.2581-val_rel_acc=0.6943.ckpt",
    "outputs/trial_0/checkpoints/bert-mlm-epoch=16-val_overall_score=0.0000-val_abs_acc=0.2436-val_rel_acc=0.6905.ckpt",
    "outputs/trial_3/checkpoints/bert-mlm-epoch=06-val_overall_score=0.0000-val_abs_acc=0.2251-val_rel_acc=0.6844.ckpt",
]

# ── Fixed val split ────────────────────────────────────────────────────────────
all_lines = read_lines(str(TRAIN_FILE))
rng = random.Random(SEED)
shuffled = all_lines[:]
rng.shuffle(shuffled)
split_idx = int(len(shuffled) * (1.0 - VAL_SPLIT))
val_lines = shuffled[split_idx:]
print(f"Fixed val set: {len(val_lines)} sentences")

# ── Vocab & eligible ───────────────────────────────────────────────────────────
with open(VOCAB_PATH) as f:
    vocab = {k: int(v) for k, v in json.load(f).items()}

eligible_tokens   = read_token_set(str(ELIGIBLE_FILE))
eligible_ids      = sorted({vocab[t] for t in eligible_tokens if t in vocab})
eligible_ids_t    = torch.tensor(eligible_ids, dtype=torch.long)

all_train_tokens  = set()
for line in all_lines:
    all_train_tokens.update(sentence_tokens(line))
train_vocab_ids   = sorted({vocab[t] for t in all_train_tokens if t in vocab})
hash_bit_length   = infer_hash_bit_length(all_train_tokens)
token_hash_values = build_token_hash_values(vocab)

# ── Val dataloader ─────────────────────────────────────────────────────────────
random.seed(123)
torch.manual_seed(123)

val_ds = MaskedLMTrainDataset(
    lines=val_lines,
    vocab=vocab,
    eligible_ids=set(eligible_ids),
    max_length=MAX_LENGTH,
    multi_mask_ratio=0.0,
)
val_loader = DataLoader(
    val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0,
    collate_fn=lambda b: collate_batches(b, vocab[PAD_TOKEN]),
)
print(f"Val samples: {len(val_ds)}\n")

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Device: {device}\n")


# ── Helpers ────────────────────────────────────────────────────────────────────
def load_model(ckpt_path: str):
    return BertMLMModule.load_from_checkpoint(
        checkpoint_path=ckpt_path,
        vocab_size=len(vocab),
        pad_token_id=vocab[PAD_TOKEN],
        mask_token_id=vocab[MASK_TOKEN],
        eligible_ids=eligible_ids,
        train_vocab_ids=train_vocab_ids,
        token_hash_values=token_hash_values,
        hash_bit_length=hash_bit_length,
    ).eval().to(device)


def evaluate_ensemble(models, loader):
    correct, total = 0, 0
    with torch.no_grad():
        for batch in loader:
            input_ids = batch.input_ids.to(device)
            labels    = batch.labels.to(device)
            attn_mask = batch.attention_mask.to(device)

            summed_logits = None
            for m in models:
                out = m(input_ids, attn_mask)
                summed_logits = out.logits if summed_logits is None else summed_logits + out.logits

            masked_pos  = labels >= 0
            if not masked_pos.any():
                continue
            logits      = summed_logits[masked_pos]
            true_labels = labels[masked_pos]
            elig_logits = logits.index_select(-1, eligible_ids_t.to(device))
            pred_ids    = eligible_ids_t.to(device)[elig_logits.argmax(dim=-1)]

            correct += (pred_ids == true_labels).sum().item()
            total   += true_labels.size(0)

    return correct / total if total > 0 else 0.0


# ── Load all checkpoints once ──────────────────────────────────────────────────
print("Loading checkpoints...")
print("  Base models...")
models_base = [load_model(c) for c in CKPTS_BASE]
print("  mm=0.3 models...")
models_mm03 = [load_model(c) for c in CKPTS_MM03]
print("  mm=0.5 models...")
models_mm05 = [load_model(c) for c in CKPTS_MM05]
print()

# ── Individual best checkpoints ────────────────────────────────────────────────
print("Evaluating individual best checkpoints...")
single_results = {
    "Base (best single)":       evaluate_ensemble([models_base[0]], val_loader),
    "mm=0.3 (best single)":     evaluate_ensemble([models_mm03[2]], val_loader),  # trial_4, abs=0.2611
    "mm=0.5 (best single)":     evaluate_ensemble([models_mm05[0]], val_loader),  # trial_1, abs=0.2581
}

# ── Ensemble ablations ─────────────────────────────────────────────────────────
print("Evaluating ensemble combinations...")
ensemble_results = {
    "Ensemble: Base only":           evaluate_ensemble(models_base, val_loader),
    "Ensemble: mm=0.3 only":         evaluate_ensemble(models_mm03, val_loader),
    "Ensemble: mm=0.5 only":         evaluate_ensemble(models_mm05, val_loader),
    "Ensemble: Base + mm=0.3":       evaluate_ensemble(models_base + models_mm03, val_loader),
    "Ensemble: Base + mm=0.5":       evaluate_ensemble(models_base + models_mm05, val_loader),
    "Ensemble: mm=0.3 + mm=0.5":     evaluate_ensemble(models_mm03 + models_mm05, val_loader),
    "Ensemble: Base + mm=0.3 + mm=0.5": evaluate_ensemble(models_base + models_mm03 + models_mm05, val_loader),
}

# ── Print summary ──────────────────────────────────────────────────────────────
print("\n" + "="*55)
print("  INDIVIDUAL CHECKPOINTS")
print("="*55)
for name, acc in single_results.items():
    print(f"  {name:<30}  Abs Acc: {acc:.4f}")

print("\n" + "="*55)
print("  ENSEMBLE ABLATIONS")
print("="*55)
for name, acc in ensemble_results.items():
    print(f"  {name:<40}  Abs Acc: {acc:.4f}")
print("="*55)