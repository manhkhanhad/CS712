"""
Ensemble prediction: averages logits across multiple checkpoints.

Usage:
    python ensemble_predict.py
"""
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent))

from data.mlm_data import (
    PAD_TOKEN, MASK_TOKEN,
    read_token_set, read_lines, infer_hash_bit_length, sentence_tokens,
    MaskedLMPredictDataset, collate_batches,
)
from main import build_token_hash_values
from models import BertMLMModule


# ── Config ─────────────────────────────────────────────────────────────────────
REPO_DIR       = Path(__file__).parent
VOCAB_PATH     = REPO_DIR / "outputs/best/vocab.json"
TRAIN_FILE     = REPO_DIR / "phase_1_data/train.txt"
ELIGIBLE_FILE  = REPO_DIR / "phase_1_data/vocab_eligible.txt"
# PREDICT_FILE   = REPO_DIR / "phase_1_data/validation.txt"
PREDICT_FILE   = REPO_DIR / "phase_2_data/test.txt"
# OUTPUT_FILE    = REPO_DIR / "outputs/validation_predictions_ensemble.txt"
OUTPUT_FILE    = REPO_DIR / "outputs/test_predictions_ensemble.txt"
MAX_LENGTH     = 128
BATCH_SIZE     = 64

# Only max_length=128 checkpoints (max_length=64 models have max_position_embeddings=72
# which can't handle validation sequences up to 77 tokens long)
CHECKPOINTS = [
    # --- old sweep (no multi-mask) ---
    "outputs/saved_best/checkpoints/bert-mlm-epoch=17-val_overall_score=0.0000-val_abs_acc=0.2581-val_rel_acc=0.6926.ckpt",       # old trial_1, abs=0.2581
    "outputs/old_trial_7/checkpoints/bert-mlm-epoch=14-val_overall_score=0.0000-val_abs_acc=0.2556-val_rel_acc=0.6948.ckpt",      # old trial_7, abs=0.2556
    "outputs/best/checkpoints/bert-mlm-epoch=07-val_overall_score=0.0000-val_abs_acc=0.2526-val_rel_acc=0.6953.ckpt",             # train_best,  abs=0.2526
    "outputs/old_trial_4/checkpoints/bert-mlm-epoch=15-val_overall_score=0.0000-val_abs_acc=0.2441-val_rel_acc=0.6887.ckpt",      # old trial_4, abs=0.2441
    "outputs/old_trial_8/checkpoints/bert-mlm-epoch=14-val_overall_score=0.0000-val_abs_acc=0.2441-val_rel_acc=0.6914.ckpt",      # old trial_8, abs=0.2441
    # --- new sweep (multi-mask-ratio=0.3) ---
    "outputs/trial_0/checkpoints/bert-mlm-epoch=15-val_overall_score=0.0000-val_abs_acc=0.2571-val_rel_acc=0.6968.ckpt",          # new trial_0, abs=0.2571
    "outputs/trial_1/checkpoints/bert-mlm-epoch=19-val_overall_score=0.0000-val_abs_acc=0.2506-val_rel_acc=0.6886.ckpt",          # new trial_1, abs=0.2506
    "outputs/trial_4/checkpoints/bert-mlm-epoch=17-val_overall_score=0.0000-val_abs_acc=0.2611-val_rel_acc=0.7001.ckpt",          # new trial_4, abs=0.2611
    "outputs/trial_7/checkpoints/bert-mlm-epoch=19-val_overall_score=0.0000-val_abs_acc=0.2506-val_rel_acc=0.6886.ckpt",          # new trial_7, abs=0.2506
    # --- new sweep (multi-mask-ratio=0.5) ---
    "outputs/trial_1/checkpoints/bert-mlm-epoch=16-val_overall_score=0.0000-val_abs_acc=0.2581-val_rel_acc=0.6943.ckpt",          # mm=0.5 trial_1, abs=0.2581
    "outputs/trial_0/checkpoints/bert-mlm-epoch=16-val_overall_score=0.0000-val_abs_acc=0.2436-val_rel_acc=0.6905.ckpt",          # mm=0.5 trial_0, abs=0.2436
    "outputs/trial_3/checkpoints/bert-mlm-epoch=06-val_overall_score=0.0000-val_abs_acc=0.2251-val_rel_acc=0.6844.ckpt",          # mm=0.5 trial_3, abs=0.2251
]


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {device}")

    # ── Vocab & eligible ids ───────────────────────────────────────────────────
    with open(VOCAB_PATH) as f:
        vocab = {k: int(v) for k, v in json.load(f).items()}

    eligible_tokens = read_token_set(str(ELIGIBLE_FILE))
    eligible_ids    = sorted({vocab[t] for t in eligible_tokens if t in vocab})
    eligible_ids_t  = torch.tensor(eligible_ids, dtype=torch.long).to(device)

    all_train_lines = read_lines(str(TRAIN_FILE))
    all_train_tokens: set = set()
    for line in all_train_lines:
        all_train_tokens.update(sentence_tokens(line))
    train_vocab_ids   = sorted({vocab[t] for t in all_train_tokens if t in vocab})
    hash_bit_length   = infer_hash_bit_length(all_train_tokens)
    token_hash_values = build_token_hash_values(vocab)

    # ── Dataloader ─────────────────────────────────────────────────────────────
    pred_lines = read_lines(str(PREDICT_FILE))
    pred_ds    = MaskedLMPredictDataset(lines=pred_lines, vocab=vocab, max_length=MAX_LENGTH)
    pred_loader = DataLoader(
        pred_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        collate_fn=lambda b: collate_batches(b, vocab[PAD_TOKEN]),
    )
    print(f"Predict samples: {len(pred_ds)}")

    # ── Load models ────────────────────────────────────────────────────────────
    models = []
    for ckpt_rel in CHECKPOINTS:
        ckpt_path = REPO_DIR / ckpt_rel
        print(f"Loading {ckpt_path.name} ...")
        m = BertMLMModule.load_from_checkpoint(
            checkpoint_path=str(ckpt_path),
            vocab_size=len(vocab),
            pad_token_id=vocab[PAD_TOKEN],
            mask_token_id=vocab[MASK_TOKEN],
            eligible_ids=eligible_ids,
            train_vocab_ids=train_vocab_ids,
            token_hash_values=token_hash_values,
            hash_bit_length=hash_bit_length,
        )
        m.eval().to(device)
        models.append(m)
    print(f"\nEnsemble of {len(models)} models.")

    # ── Inference ──────────────────────────────────────────────────────────────
    all_pred_ids = []

    with torch.no_grad():
        for batch in pred_loader:
            input_ids      = batch.input_ids.to(device)
            attention_mask = batch.attention_mask.to(device)

            # Sum logits across all models
            summed_logits = None
            for m in models:
                out = m(input_ids, attention_mask)
                if summed_logits is None:
                    summed_logits = out.logits
                else:
                    summed_logits = summed_logits + out.logits

            bs = input_ids.size(0)
            for i in range(bs):
                mask_positions = (input_ids[i] == vocab[MASK_TOKEN]).nonzero(as_tuple=False).flatten()
                pos = mask_positions[0] if mask_positions.numel() > 0 else torch.tensor(0)
                token_logits  = summed_logits[i, pos]
                elig_logits   = token_logits.index_select(0, eligible_ids_t)
                best_idx      = elig_logits.argmax()
                all_pred_ids.append(eligible_ids_t[best_idx].item())

    # ── Write output ───────────────────────────────────────────────────────────
    id_to_tok = {v: k for k, v in vocab.items()}
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_FILE, "w") as f:
        for pid in all_pred_ids:
            f.write(id_to_tok.get(pid, "[UNK]") + "\n")

    print(f"\nWrote {len(all_pred_ids)} predictions to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
