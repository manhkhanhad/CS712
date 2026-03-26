import json
import os
import random
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import torch
from torch.utils.data import DataLoader, Dataset

from data.interface import BaseMLMDataModule


PAD_TOKEN = "[PAD]"
UNK_TOKEN = "[UNK]"
CLS_TOKEN = "[CLS]"
SEP_TOKEN = "[SEP]"
MASK_TOKEN = "MASK"
SPECIAL_TOKENS = [PAD_TOKEN, UNK_TOKEN, CLS_TOKEN, SEP_TOKEN, MASK_TOKEN]


def read_lines(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def read_token_set(path: str) -> Set[str]:
    return set(read_lines(path))


def sentence_tokens(line: str) -> List[str]:
    return line.strip().split()


def build_vocab(sentences: Iterable[str], eligible_tokens: Set[str]) -> Dict[str, int]:
    token_set: Set[str] = set()
    for line in sentences:
        token_set.update(sentence_tokens(line))
    token_set.update(eligible_tokens)
    token_set.discard(MASK_TOKEN)

    ordered_tokens = SPECIAL_TOKENS + sorted(token_set)
    return {token: i for i, token in enumerate(ordered_tokens)}


def inverse_vocab(vocab: Dict[str, int]) -> Dict[int, str]:
    return {v: k for k, v in vocab.items()}


def encode_sentence(tokens: List[str], vocab: Dict[str, int], unk_id: int) -> List[int]:
    return [vocab.get(t, unk_id) for t in tokens]


def token_to_int(token: str) -> Optional[int]:
    try:
        return int(token, 16)
    except ValueError:
        try:
            return int(token)
        except ValueError:
            return None


def infer_hash_bit_length(tokens: Iterable[str]) -> int:
    max_bits = 0
    for tok in tokens:
        tok_int = token_to_int(tok)
        if tok_int is None:
            continue
        max_bits = max(max_bits, tok_int.bit_length())
    return max(max_bits, 1)


@dataclass
class Batch:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    labels: Optional[torch.Tensor] = None


def collate_batches(batch: List[Batch], pad_id: int) -> Batch:
    max_len = max(item.input_ids.size(0) for item in batch)
    bs = len(batch)

    input_ids = torch.full((bs, max_len), fill_value=pad_id, dtype=torch.long)
    attention_mask = torch.zeros((bs, max_len), dtype=torch.long)

    has_labels = batch[0].labels is not None
    labels = torch.full((bs, max_len), fill_value=-100, dtype=torch.long) if has_labels else None

    for i, item in enumerate(batch):
        length = item.input_ids.size(0)
        input_ids[i, :length] = item.input_ids
        attention_mask[i, :length] = item.attention_mask
        if has_labels and item.labels is not None:
            labels[i, :length] = item.labels

    return Batch(input_ids=input_ids, attention_mask=attention_mask, labels=labels)


class MaskedLMTrainDataset(Dataset):
    def __init__(
        self,
        lines: Sequence[str],
        vocab: Dict[str, int],
        eligible_ids: Set[int],
        max_length: int,
        use_augmentation: bool = False,
        min_crop_body_len: int = 8,
        mask_prob: float = 0.8,
        random_replace_prob: float = 0.1,
        multi_mask_ratio: float = 0.0,
    ) -> None:
        self.vocab = vocab
        self.max_length = max_length
        self.use_augmentation = use_augmentation
        self.min_crop_body_len = min_crop_body_len
        self.eligible_ids = eligible_ids
        self.mask_prob = mask_prob
        self.random_replace_prob = random_replace_prob
        self.multi_mask_ratio = multi_mask_ratio

        self.unk_id = vocab[UNK_TOKEN]
        self.cls_id = vocab[CLS_TOKEN]
        self.sep_id = vocab[SEP_TOKEN]
        self.mask_id = vocab[MASK_TOKEN]
        self.non_special_ids = [v for k, v in vocab.items() if k not in SPECIAL_TOKENS]

        self.encoded: List[List[int]] = []
        self.mask_candidates: List[List[int]] = []
        self.augment_center_pos: List[Optional[int]] = []
        for line in lines:
            ids = encode_sentence(sentence_tokens(line), vocab=vocab, unk_id=self.unk_id)
            ids = ids[: max_length - 2]
            full_ids = [self.cls_id] + ids + [self.sep_id]
            eligible_positions = [p for p in range(1, len(full_ids) - 1) if full_ids[p] in self.eligible_ids]
            # Only keep samples where masking target is in eligible tokens.
            if not eligible_positions:
                continue

            if self.use_augmentation:
                for pos in eligible_positions:
                    self.encoded.append(full_ids)
                    self.mask_candidates.append([pos])
                    self.augment_center_pos.append(pos)
            else:
                self.encoded.append(full_ids)
                self.mask_candidates.append(eligible_positions)
                self.augment_center_pos.append(None)

    def _crop_around_position(self, full_ids: List[int], center_pos: int) -> Tuple[List[int], int]:
        max_body_len = self.max_length - 2
        body = full_ids[1:-1]
        body_len = len(body)
        center_body = center_pos - 1
        upper_len = min(max_body_len, body_len)
        lower_len = min(max(self.min_crop_body_len, 1), upper_len)
        crop_len = random.randint(lower_len, upper_len)

        start_min = max(0, center_body - crop_len + 1)
        start_max = min(center_body, body_len - crop_len)
        start = random.randint(start_min, start_max)
        end = start + crop_len

        cropped_body = body[start:end]
        cropped_center_pos = 1 + (center_body - start)
        cropped_full = [self.cls_id] + cropped_body + [self.sep_id]
        return cropped_full, cropped_center_pos

    def __len__(self) -> int:
        return len(self.encoded)

    def _pick_mask_position(self, idx: int) -> int:
        return random.choice(self.mask_candidates[idx])

    def __getitem__(self, idx: int) -> Batch:
        center_pos = self.augment_center_pos[idx]
        if self.use_augmentation and center_pos is not None:
            ids, mask_pos = self._crop_around_position(self.encoded[idx], center_pos)
        else:
            ids = self.encoded[idx][:]
            mask_pos = self._pick_mask_position(idx)

        labels = [-100] * len(ids)
        original = ids[mask_pos]
        labels[mask_pos] = original

        r = random.random()
        if r < self.mask_prob:
            ids[mask_pos] = self.mask_id
        elif r < self.mask_prob + self.random_replace_prob:
            ids[mask_pos] = random.choice(self.non_special_ids)

        # Multi-mask: additionally mask a fraction of other eligible positions
        if self.multi_mask_ratio > 0.0:
            other_eligible = [
                p for p in range(1, len(ids) - 1)
                if p != mask_pos and ids[p] in self.eligible_ids
            ]
            k = max(1, round(len(other_eligible) * self.multi_mask_ratio))
            for p in random.sample(other_eligible, min(k, len(other_eligible))):
                labels[p] = ids[p]
                r2 = random.random()
                if r2 < self.mask_prob:
                    ids[p] = self.mask_id
                elif r2 < self.mask_prob + self.random_replace_prob:
                    ids[p] = random.choice(self.non_special_ids)

        input_ids = torch.tensor(ids, dtype=torch.long)
        attention_mask = torch.ones_like(input_ids)
        labels_t = torch.tensor(labels, dtype=torch.long)
        return Batch(input_ids=input_ids, attention_mask=attention_mask, labels=labels_t)


class MaskedLMPredictDataset(Dataset):
    def __init__(self, lines: Sequence[str], vocab: Dict[str, int], max_length: int) -> None:
        self.vocab = vocab
        self.max_length = max_length
        self.unk_id = vocab[UNK_TOKEN]
        self.cls_id = vocab[CLS_TOKEN]
        self.sep_id = vocab[SEP_TOKEN]
        self.mask_id = vocab[MASK_TOKEN]

        self.encoded: List[List[int]] = []
        for line in lines:
            toks = sentence_tokens(line)
            toks = toks[: max_length - 2]
            ids = []
            for t in toks:
                if t == MASK_TOKEN:
                    ids.append(self.mask_id)
                else:
                    ids.append(vocab.get(t, self.unk_id))
            self.encoded.append([self.cls_id] + ids + [self.sep_id])

    def __len__(self) -> int:
        return len(self.encoded)

    def __getitem__(self, idx: int) -> Batch:
        ids = torch.tensor(self.encoded[idx], dtype=torch.long)
        attention_mask = torch.ones_like(ids)
        return Batch(input_ids=ids, attention_mask=attention_mask, labels=None)


class MLMDataModule(BaseMLMDataModule):
    def __init__(
        self,
        train_file: str,
        eligible_file: str,
        predict_file: Optional[str] = None,
        batch_size: int = 64,
        max_length: int = 64,
        num_workers: int = 4,
        val_split: float = 0.1,
        seed: int = 42,
        use_augmentation: bool = False,
        multi_mask_ratio: float = 0.0,
        vocab_path: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.train_file = train_file
        self.eligible_file = eligible_file
        self.predict_file = predict_file
        self.batch_size = batch_size
        self.max_length = max_length
        self.num_workers = num_workers
        self.val_split = val_split
        self.seed = seed
        self.use_augmentation = use_augmentation
        self.multi_mask_ratio = multi_mask_ratio
        self.vocab_path = vocab_path

        self.vocab: Dict[str, int] = {}
        self.eligible_ids: Set[int] = set()
        self.train_vocab_ids: Set[int] = set()
        self.hash_bit_length: int = 1
        self.train_ds: Optional[MaskedLMTrainDataset] = None
        self.val_ds: Optional[MaskedLMTrainDataset] = None
        self.pred_ds: Optional[MaskedLMPredictDataset] = None

    @property
    def pad_id(self) -> int:
        return self.vocab[PAD_TOKEN]

    def save_vocab(self, out_path: str) -> None:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(self.vocab, f, ensure_ascii=True, indent=2)

    def setup(self, stage: Optional[str] = None) -> None:
        eligible_tokens = read_token_set(self.eligible_file)
        all_train_lines = read_lines(self.train_file)

        if self.vocab_path:
            with open(self.vocab_path, "r", encoding="utf-8") as f:
                self.vocab = {k: int(v) for k, v in json.load(f).items()}
        else:
            self.vocab = build_vocab(all_train_lines, eligible_tokens)

        self.eligible_ids = {self.vocab[t] for t in eligible_tokens if t in self.vocab}
        train_tokens: Set[str] = set()
        for line in all_train_lines:
            train_tokens.update(sentence_tokens(line))
        train_tokens.discard(MASK_TOKEN)
        self.train_vocab_ids = {self.vocab[t] for t in train_tokens if t in self.vocab}
        self.hash_bit_length = infer_hash_bit_length(train_tokens)

        if stage in (None, "fit"):
            rng = random.Random(self.seed)
            shuffled = all_train_lines[:]
            rng.shuffle(shuffled)
            split_idx = max(1, int(len(shuffled) * (1.0 - self.val_split)))
            train_lines = shuffled[:split_idx]
            val_lines = shuffled[split_idx:]
            if not val_lines:
                val_lines = train_lines[: min(512, len(train_lines))]

            self.train_ds = MaskedLMTrainDataset(
                lines=train_lines,
                vocab=self.vocab,
                eligible_ids=self.eligible_ids,
                max_length=self.max_length,
                use_augmentation=self.use_augmentation,
                multi_mask_ratio=self.multi_mask_ratio,
            )
            self.val_ds = MaskedLMTrainDataset(
                lines=val_lines,
                vocab=self.vocab,
                eligible_ids=self.eligible_ids,
                max_length=self.max_length,
                use_augmentation=False,
            )
            if len(self.train_ds) == 0:
                raise ValueError("No training samples contain tokens from eligible_file after preprocessing.")
            if len(self.val_ds) == 0:
                raise ValueError("No validation samples contain tokens from eligible_file after preprocessing.")

        if stage in (None, "predict") and self.predict_file:
            pred_lines = read_lines(self.predict_file)
            self.pred_ds = MaskedLMPredictDataset(
                lines=pred_lines,
                vocab=self.vocab,
                max_length=self.max_length,
            )

    def train_dataloader(self) -> DataLoader:
        assert self.train_ds is not None
        return DataLoader(
            self.train_ds,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
            collate_fn=lambda b: collate_batches(b, self.pad_id),
        )

    def val_dataloader(self) -> DataLoader:
        assert self.val_ds is not None
        return DataLoader(
            self.val_ds,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            collate_fn=lambda b: collate_batches(b, self.pad_id),
        )

    def predict_dataloader(self) -> DataLoader:
        assert self.pred_ds is not None
        return DataLoader(
            self.pred_ds,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            collate_fn=lambda b: collate_batches(b, self.pad_id),
        )
