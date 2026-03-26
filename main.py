import argparse
import json
from pathlib import Path
from typing import Dict, List

import lightning as L
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint

from data import MASK_TOKEN, PAD_TOKEN, MLMDataModule, inverse_vocab, read_token_set
from models import BertMLMModule


def build_token_hash_values(vocab: Dict[str, int]) -> List[int]:
    values = [0] * len(vocab)
    for token, idx in vocab.items():
        try:
            values[idx] = int(token, 16)
        except ValueError:
            try:
                values[idx] = int(token)
            except ValueError:
                values[idx] = 0
    return values


def write_predictions(path: str, pred_token_ids: List[int], id2token: Dict[int, str]) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for pid in pred_token_ids:
            f.write(id2token.get(pid, "[UNK]") + "\n")


def train(args: argparse.Namespace) -> None:
    L.seed_everything(args.seed, workers=True)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dm = MLMDataModule(
        train_file=args.train_file,
        eligible_file=args.eligible_file,
        batch_size=args.batch_size,
        max_length=args.max_length,
        num_workers=args.num_workers,
        val_split=args.val_split,
        seed=args.seed,
        use_augmentation=args.use_augmentation,
        multi_mask_ratio=args.multi_mask_ratio,
    )
    dm.setup("fit")

    vocab_path = out_dir / "vocab.json"
    dm.save_vocab(str(vocab_path))

    model = BertMLMModule(
        vocab_size=len(dm.vocab),
        pad_token_id=dm.vocab[PAD_TOKEN],
        mask_token_id=dm.vocab[MASK_TOKEN],
        eligible_ids=sorted(dm.eligible_ids),
        train_vocab_ids=sorted(dm.train_vocab_ids),
        token_hash_values=build_token_hash_values(dm.vocab),
        hash_bit_length=dm.hash_bit_length,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        hidden_size=args.hidden_size,
        num_hidden_layers=args.num_hidden_layers,
        num_attention_heads=args.num_attention_heads,
        intermediate_size=args.intermediate_size,
        max_position_embeddings=max(args.max_length + 8, 64),
        dropout_prob=args.dropout_prob,
    )

    ckpt_cb = ModelCheckpoint(
        dirpath=str(out_dir / "checkpoints"),
        filename="bert-mlm-{epoch:02d}-{val_overall_score:.4f}-{val_abs_acc:.4f}-{val_rel_acc:.4f}",
        save_top_k=1,
        monitor="val_abs_acc",
        mode="max",
    )
    trainer = L.Trainer(
        max_epochs=args.max_epochs,
        accelerator=args.accelerator,
        devices=args.devices,
        precision=args.precision,
        callbacks=[ckpt_cb, LearningRateMonitor(logging_interval="step")],
        gradient_clip_val=args.gradient_clip_val,
        log_every_n_steps=10,
    )
    trainer.fit(model=model, datamodule=dm)

    metadata = {
        "best_checkpoint": ckpt_cb.best_model_path,
        "vocab_path": str(vocab_path),
        "max_length": args.max_length,
        "use_augmentation": args.use_augmentation,
    }
    with open(out_dir / "train_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=True, indent=2)
    print(json.dumps(metadata, indent=2))


def predict(args: argparse.Namespace) -> None:
    with open(args.vocab_file, "r", encoding="utf-8") as f:
        vocab = {k: int(v) for k, v in json.load(f).items()}
    id2token = inverse_vocab(vocab)

    eligible_tokens = read_token_set(args.eligible_file)
    eligible_ids = [vocab[t] for t in eligible_tokens if t in vocab]
    if not eligible_ids:
        raise ValueError("No eligible tokens from eligible_file were found in vocab.")

    dm = MLMDataModule(
        train_file=args.train_file,
        eligible_file=args.eligible_file,
        predict_file=args.predict_file,
        batch_size=args.batch_size,
        max_length=args.max_length,
        num_workers=args.num_workers,
        vocab_path=args.vocab_file,
    )
    dm.setup("predict")

    model = BertMLMModule.load_from_checkpoint(
        checkpoint_path=args.checkpoint,
        vocab_size=len(vocab),
        pad_token_id=vocab[PAD_TOKEN],
        mask_token_id=vocab[MASK_TOKEN],
        eligible_ids=eligible_ids,
        train_vocab_ids=sorted(dm.train_vocab_ids),
        token_hash_values=build_token_hash_values(vocab),
        hash_bit_length=dm.hash_bit_length,
    )
    trainer = L.Trainer(
        accelerator=args.accelerator,
        devices=args.devices,
        precision=args.precision,
        logger=False,
        enable_checkpointing=False,
    )
    outputs = trainer.predict(model=model, datamodule=dm)
    pred_ids: List[int] = []
    for t in outputs:
        pred_ids.extend(t.detach().cpu().tolist())
    write_predictions(args.output_file, pred_ids, id2token)
    print(f"Wrote {len(pred_ids)} predictions to {args.output_file}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="BERT masked token prediction with PyTorch Lightning")
    sub = parser.add_subparsers(dest="command", required=True)

    train_p = sub.add_parser("train", help="Train masked token model")
    train_p.add_argument("--train-file", type=str, default="train.txt")
    train_p.add_argument("--eligible-file", type=str, default="vocab_eligible.txt")
    train_p.add_argument("--output-dir", type=str, default="outputs")
    train_p.add_argument("--batch-size", type=int, default=64)
    train_p.add_argument("--max-length", type=int, default=64)
    train_p.add_argument("--num-workers", type=int, default=4)
    train_p.add_argument("--val-split", type=float, default=0.1)
    train_p.add_argument("--seed", type=int, default=42)
    train_p.add_argument("--max-epochs", type=int, default=50)
    train_p.add_argument("--learning-rate", type=float, default=1e-4)
    train_p.add_argument("--weight-decay", type=float, default=0.05)
    train_p.add_argument("--warmup-ratio", type=float, default=0.1)
    train_p.add_argument("--hidden-size", type=int, default=512)
    train_p.add_argument("--num-hidden-layers", type=int, default=4)
    train_p.add_argument("--num-attention-heads", type=int, default=4)
    train_p.add_argument("--intermediate-size", type=int, default=1024)
    train_p.add_argument("--dropout-prob", type=float, default=0.2)
    train_p.add_argument("--num-bpr-negatives", type=int, default=8)
    train_p.add_argument("--gradient-clip-val", type=float, default=1.0)
    train_p.add_argument("--accelerator", type=str, default="auto")
    train_p.add_argument("--devices", type=str, default="auto")
    train_p.add_argument("--precision", type=str, default="32-true")
    train_p.add_argument("--use-augmentation", action="store_true")
    train_p.add_argument("--multi-mask-ratio", type=float, default=0.0,
                         help="Fraction of other eligible positions to additionally mask per sample (0=disabled)")

    pred_p = sub.add_parser("predict", help="Run prediction on masked sentences")
    pred_p.add_argument("--train-file", type=str, default="train.txt")
    pred_p.add_argument("--eligible-file", type=str, default="vocab_eligible.txt")
    pred_p.add_argument("--predict-file", type=str, default="validation.txt")
    pred_p.add_argument("--checkpoint", type=str, required=True)
    pred_p.add_argument("--vocab-file", type=str, required=True)
    pred_p.add_argument("--output-file", type=str, default="outputs/validation_predictions.txt")
    pred_p.add_argument("--batch-size", type=int, default=128)
    pred_p.add_argument("--max-length", type=int, default=128)
    pred_p.add_argument("--num-workers", type=int, default=4)
    pred_p.add_argument("--accelerator", type=str, default="auto")
    pred_p.add_argument("--devices", type=str, default="auto")
    pred_p.add_argument("--precision", type=str, default="32-true")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "train":
        train(args)
    elif args.command == "predict":
        predict(args)
    else:
        raise ValueError(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    main()
