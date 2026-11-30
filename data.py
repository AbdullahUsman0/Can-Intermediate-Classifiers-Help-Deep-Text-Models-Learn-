"""
CLINC150 data pipeline: loading, filtering, tokenization, subsampling, DataLoaders.
"""

import collections
from typing import Dict, List, Tuple

import numpy as np
import torch
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset

from config import Config


# ── Vocabulary ─────────────────────────────────────────────────────────────

class Vocabulary:
    """Word-level vocabulary built from training data."""

    def __init__(self, pad_token: str = "<PAD>", unk_token: str = "<UNK>"):
        self.pad_token = pad_token
        self.unk_token = unk_token
        self.word2idx: Dict[str, int] = {pad_token: 0, unk_token: 1}
        self.idx2word: Dict[int, str] = {0: pad_token, 1: unk_token}

    def build(self, texts: List[str], min_freq: int = 2) -> "Vocabulary":
        """Build vocabulary from a list of texts."""
        counter = collections.Counter()
        for text in texts:
            counter.update(text.lower().split())

        for word, freq in counter.most_common():
            if freq >= min_freq:
                idx = len(self.word2idx)
                self.word2idx[word] = idx
                self.idx2word[idx] = word
        return self

    def encode(self, text: str, max_len: int) -> Tuple[List[int], int]:
        """Convert text to fixed-length token indices and return true length."""
        tokens = text.lower().split()
        indices = [self.word2idx.get(t, self.word2idx[self.unk_token]) for t in tokens]
        true_len = max(1, min(len(indices), max_len))
        # Truncate or pad
        if len(indices) > max_len:
            indices = indices[:max_len]
        else:
            indices += [self.word2idx[self.pad_token]] * (max_len - len(indices))
        return indices, true_len

    def __len__(self) -> int:
        return len(self.word2idx)


# ── Dataset Class ──────────────────────────────────────────────────────────

class IntentDataset(Dataset):
    """PyTorch Dataset wrapping tokenized texts, lengths, and intent labels."""

    def __init__(self, token_ids: np.ndarray, lengths: np.ndarray, labels: np.ndarray):
        self.token_ids = torch.tensor(token_ids, dtype=torch.long)
        self.lengths = torch.tensor(lengths, dtype=torch.long)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        return self.token_ids[idx], self.lengths[idx], self.labels[idx]


# ── Data Loading and Preprocessing ────────────────────────────────────────

def _filter_in_scope(split_data, oos_label: int = 42) -> Tuple[List[str], List[int]]:
    """Filter out OOS samples and return in-scope texts and labels."""
    texts = []
    labels = []
    for item in split_data:
        if item["intent"] != oos_label:
            texts.append(item["text"])
            labels.append(item["intent"])
    return texts, labels


def _remap_labels(labels: List[int]) -> Tuple[np.ndarray, Dict[int, int]]:
    """
    Re-map intent labels to a contiguous 0–(N-1) range.
    Returns the remapped labels and the mapping dict.
    """
    unique_sorted = sorted(set(labels))
    label_map = {old: new for new, old in enumerate(unique_sorted)}
    remapped = np.array([label_map[l] for l in labels])
    return remapped, label_map


def _stratified_subsample(
    texts: List[str], labels: np.ndarray, fraction: float, seed: int
) -> Tuple[List[str], np.ndarray]:
    """
    Subsample the data while preserving class balance (stratified).
    Each class retains `fraction` of its samples (at least 1).
    """
    if fraction >= 1.0:
        return texts, labels

    rng = np.random.RandomState(seed)
    selected_indices = []

    for cls in np.unique(labels):
        cls_indices = np.where(labels == cls)[0]
        n_keep = max(1, int(len(cls_indices) * fraction))
        chosen = rng.choice(cls_indices, size=n_keep, replace=False)
        selected_indices.extend(chosen)

    selected_indices = sorted(selected_indices)
    sub_texts = [texts[i] for i in selected_indices]
    sub_labels = labels[selected_indices]
    return sub_texts, sub_labels


def _encode_split(
    texts: List[str], vocab: Vocabulary, max_seq_len: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Encode a list of texts into padded token IDs and true lengths arrays."""
    encoded = [vocab.encode(t, max_seq_len) for t in texts]
    token_ids = np.array([pair[0] for pair in encoded])
    lengths = np.array([pair[1] for pair in encoded])
    return token_ids, lengths


# ── Main Entry Point ──────────────────────────────────────────────────────

def prepare_data(
    cfg: Config, data_fraction: float = 1.0, seed: int = 42
) -> Tuple[DataLoader, DataLoader, DataLoader, Vocabulary, int]:
    """
    Load CLINC150, filter to in-scope, tokenize, subsample training set,
    and return DataLoaders + vocabulary.

    Returns:
        train_loader, val_loader, test_loader, vocab, num_classes
    """
    print(f"  Loading CLINC150 (fraction={data_fraction}, seed={seed})...")
    dataset = load_dataset(cfg.dataset_name, cfg.dataset_config)

    intent_feature = dataset["train"].features["intent"]
    oos_label = intent_feature.str2int("oos") if "oos" in intent_feature.names else 42

    # ── Extract and filter each split ──
    train_texts, train_labels_raw = _filter_in_scope(dataset["train"], oos_label)
    val_texts, val_labels_raw = _filter_in_scope(dataset["validation"], oos_label)
    test_texts, test_labels_raw = _filter_in_scope(dataset["test"], oos_label)

    # ── Remap labels to contiguous 0–149 ──
    all_labels_raw = train_labels_raw + val_labels_raw + test_labels_raw
    _, label_map = _remap_labels(all_labels_raw)

    train_labels = np.array([label_map[l] for l in train_labels_raw])
    val_labels = np.array([label_map[l] for l in val_labels_raw])
    test_labels = np.array([label_map[l] for l in test_labels_raw])

    num_classes = len(label_map)
    print(f"  In-scope classes: {num_classes}")
    print(f"  Full train size: {len(train_texts)}")

    # ── Subsample training set (stratified) ──
    train_texts, train_labels = _stratified_subsample(
        train_texts, train_labels, data_fraction, seed
    )
    print(f"  Subsampled train size: {len(train_texts)} ({data_fraction*100:.0f}%)")

    # ── Build vocabulary from (subsampled) training data ──
    vocab = Vocabulary(cfg.pad_token, cfg.unk_token)
    vocab.build(train_texts, min_freq=cfg.min_word_freq)
    print(f"  Vocabulary size: {len(vocab)}")

    # ── Encode all splits ──
    train_ids, train_lens = _encode_split(train_texts, vocab, cfg.max_seq_len)
    val_ids, val_lens = _encode_split(val_texts, vocab, cfg.max_seq_len)
    test_ids, test_lens = _encode_split(test_texts, vocab, cfg.max_seq_len)

    # ── Create DataLoaders ──
    train_loader = DataLoader(
        IntentDataset(train_ids, train_lens, train_labels),
        batch_size=cfg.batch_size,
        shuffle=True,
        drop_last=False,
    )
    val_loader = DataLoader(
        IntentDataset(val_ids, val_lens, val_labels),
        batch_size=cfg.batch_size,
        shuffle=False,
    )
    test_loader = DataLoader(
        IntentDataset(test_ids, test_lens, test_labels),
        batch_size=cfg.batch_size,
        shuffle=False,
    )

    return train_loader, val_loader, test_loader, vocab, num_classes
