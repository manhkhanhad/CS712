import math
from typing import Optional, Sequence

import torch
import torch.nn.functional as F
from transformers import BertConfig, BertForMaskedLM, get_linear_schedule_with_warmup

from data.mlm_data import Batch
from models.interface import BaseMaskedLMModule


class BertMLMModule(BaseMaskedLMModule):
    def __init__(
        self,
        vocab_size: int,
        pad_token_id: int,
        mask_token_id: int,
        eligible_ids: Sequence[int],
        train_vocab_ids: Sequence[int],
        token_hash_values: Sequence[int],
        hash_bit_length: int,
        learning_rate: float = 5e-4,
        weight_decay: float = 0.01,
        warmup_ratio: float = 0.1,
        hidden_size: int = 768,
        num_hidden_layers: int = 12,
        num_attention_heads: int = 12,
        intermediate_size: int = 1024,
        max_position_embeddings: int = 256,
        dropout_prob: float = 0.1,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()

        config = BertConfig(
            vocab_size=vocab_size,
            pad_token_id=pad_token_id,
            hidden_size=hidden_size,
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=num_attention_heads,
            intermediate_size=intermediate_size,
            max_position_embeddings=max_position_embeddings,
            hidden_dropout_prob=dropout_prob,
            attention_probs_dropout_prob=dropout_prob,
        )
        self.model = BertForMaskedLM(config)
        eligible_ids_sorted = torch.tensor(sorted(set(eligible_ids)), dtype=torch.long)
        self.register_buffer("eligible_ids_tensor", eligible_ids_sorted)

        id_to_eligible_idx = torch.full((vocab_size,), fill_value=-1, dtype=torch.long)
        id_to_eligible_idx[eligible_ids_sorted] = torch.arange(eligible_ids_sorted.numel(), dtype=torch.long)
        self.register_buffer("id_to_eligible_idx", id_to_eligible_idx)

        train_vocab_mask = torch.zeros((vocab_size,), dtype=torch.bool)
        train_vocab_mask[torch.tensor(sorted(set(train_vocab_ids)), dtype=torch.long)] = True
        self.register_buffer("train_vocab_mask", train_vocab_mask)

        self.register_buffer("token_hash_values", torch.tensor(token_hash_values, dtype=torch.long))

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, labels: Optional[torch.Tensor] = None):
        return self.model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)

    def _eligible_mlm_loss(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        eligible_logits = logits.index_select(dim=-1, index=self.eligible_ids_tensor)

        labels_flat = labels.view(-1)
        mapped_flat = torch.full_like(labels_flat, fill_value=-100)
        valid_pos = labels_flat >= 0
        if valid_pos.any():
            valid_labels = labels_flat[valid_pos]
            mapped_valid = self.id_to_eligible_idx[valid_labels]
            keep_pos = mapped_valid >= 0
            if keep_pos.any():
                mapped_labels_indices = valid_pos.nonzero(as_tuple=False).squeeze(-1)[keep_pos]
                mapped_flat[mapped_labels_indices] = mapped_valid[keep_pos]

        return F.cross_entropy(
            eligible_logits.view(-1, eligible_logits.size(-1)),
            mapped_flat,
            ignore_index=-100,
        )

    def _compute_batch_metrics(self, logits: torch.Tensor, labels: torch.Tensor):
        masked_positions = labels >= 0
        if not masked_positions.any():
            zero = logits.new_tensor(0.0)
            return zero, zero, zero

        masked_logits = logits[masked_positions]
        masked_labels = labels[masked_positions]

        eligible_logits = masked_logits.index_select(dim=-1, index=self.eligible_ids_tensor)
        pred_eligible_idx = torch.argmax(eligible_logits, dim=-1)
        pred_ids = self.eligible_ids_tensor[pred_eligible_idx]

        abs_acc = (pred_ids == masked_labels).float().mean()

        k = max(int(self.hparams.hash_bit_length), 1)
        rel_scores = []
        pred_list = pred_ids.detach().cpu().tolist()
        true_list = masked_labels.detach().cpu().tolist()
        for pred_id, true_id in zip(pred_list, true_list):
            if not bool(self.train_vocab_mask[pred_id].item()):
                rel_scores.append(0.0)
                continue
            pred_hash = int(self.token_hash_values[pred_id].item())
            true_hash = int(self.token_hash_values[true_id].item())
            hd = (pred_hash ^ true_hash).bit_count()
            rel_scores.append(1.0 - (hd / float(k)))

        rel_acc = logits.new_tensor(sum(rel_scores) / len(rel_scores))
        denom = abs_acc + rel_acc
        harmonic = torch.where(denom > 0, 2.0 * abs_acc * rel_acc / denom, logits.new_tensor(0.0))
        return abs_acc, rel_acc, harmonic

    def training_step(self, batch: Batch, batch_idx: int) -> torch.Tensor:
        out = self(batch.input_ids, batch.attention_mask, labels=None)
        loss = self._eligible_mlm_loss(out.logits, batch.labels)
        abs_acc, rel_acc, harmonic = self._compute_batch_metrics(out.logits, batch.labels)
        self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=True, batch_size=batch.input_ids.size(0))
        self.log("train_abs_acc", abs_acc, prog_bar=False, on_step=False, on_epoch=True, batch_size=batch.input_ids.size(0))
        self.log("train_rel_acc", rel_acc, prog_bar=False, on_step=False, on_epoch=True, batch_size=batch.input_ids.size(0))
        self.log("train_hmean", harmonic, prog_bar=False, on_step=False, on_epoch=True, batch_size=batch.input_ids.size(0))
        return loss

    def validation_step(self, batch: Batch, batch_idx: int) -> torch.Tensor:
        out = self(batch.input_ids, batch.attention_mask, labels=None)
        loss = self._eligible_mlm_loss(out.logits, batch.labels)
        abs_acc, rel_acc, harmonic = self._compute_batch_metrics(out.logits, batch.labels)
        self.log("val_loss", loss, prog_bar=True, on_step=False, on_epoch=True, batch_size=batch.input_ids.size(0))
        self.log("val_abs_acc", abs_acc, prog_bar=True, on_step=False, on_epoch=True, batch_size=batch.input_ids.size(0))
        self.log("val_rel_acc", rel_acc, prog_bar=True, on_step=False, on_epoch=True, batch_size=batch.input_ids.size(0))
        self.log("val_hmean", harmonic, prog_bar=True, on_step=False, on_epoch=True, batch_size=batch.input_ids.size(0))
        return loss

    def predict_step(self, batch: Batch, batch_idx: int) -> torch.Tensor:
        out = self(batch.input_ids, batch.attention_mask, labels=None)
        logits = out.logits
        bs = batch.input_ids.size(0)
        preds = []
        for i in range(bs):
            mask_positions = (batch.input_ids[i] == self.hparams.mask_token_id).nonzero(as_tuple=False).flatten()
            if mask_positions.numel() == 0:
                preds.append(torch.tensor(self.hparams.mask_token_id, device=logits.device))
                continue
            pos = mask_positions[0]
            token_logits = logits[i, pos]
            allowed_logits = token_logits.index_select(dim=0, index=self.eligible_ids_tensor)
            best_idx = torch.argmax(allowed_logits)
            pred_id = self.eligible_ids_tensor[best_idx]
            preds.append(pred_id)
        return torch.stack(preds, dim=0)

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.hparams.learning_rate,
            weight_decay=self.hparams.weight_decay,
        )
        total_steps = self.trainer.estimated_stepping_batches
        warmup_steps = int(math.ceil(total_steps * self.hparams.warmup_ratio))
        scheduler = get_linear_schedule_with_warmup(
            optimizer=optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
                "frequency": 1,
            },
        }
