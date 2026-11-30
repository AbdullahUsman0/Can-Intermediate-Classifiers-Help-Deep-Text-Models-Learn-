"""
Model architectures: BaselineLSTM and AuxiliaryLSTM.

Both use explicitly stacked single-layer LSTMs (nn.ModuleList) so we can
tap intermediate layer outputs for the auxiliary classifier and gradient logging.
"""

import torch
import torch.nn as nn
from typing import Tuple, Optional


class StackedLSTMClassifier(nn.Module):
    """
    Stacked LSTM text classifier with optional auxiliary supervision.

    Architecture:
        Embedding → LSTM_1 → LSTM_2 → ... → LSTM_N → Final Classifier
                                ↓ (optional)
                          Aux Classifier

    When aux_layer_index is None, this acts as the Baseline model.
    When aux_layer_index is set, an auxiliary classification head is attached
    to that layer's output (0-indexed). The aux head is only used during training.
    """

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        hidden_dim: int,
        num_classes: int,
        num_layers: int = 4,
        dropout: float = 0.3,
        aux_layer_index: Optional[int] = None,
        pad_idx: int = 0,
    ):
        super().__init__()

        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        self.aux_layer_index = aux_layer_index

        # ── Embedding ──
        self.embedding = nn.Embedding(
            vocab_size, embedding_dim, padding_idx=pad_idx
        )

        # ── Stacked single-layer LSTMs ──
        self.lstm_layers = nn.ModuleList()
        self.dropout_layers = nn.ModuleList()

        for i in range(num_layers):
            input_dim = embedding_dim if i == 0 else hidden_dim
            self.lstm_layers.append(
                nn.LSTM(
                    input_size=input_dim,
                    hidden_size=hidden_dim,
                    num_layers=1,
                    batch_first=True,
                    bidirectional=False,
                )
            )
            # Dropout between layers (not after the final layer)
            if i < num_layers - 1:
                self.dropout_layers.append(nn.Dropout(dropout))
            else:
                self.dropout_layers.append(nn.Identity())

        # ── Final classification head ──
        self.final_dropout = nn.Dropout(dropout)
        self.final_classifier = nn.Linear(hidden_dim, num_classes)

        # ── Auxiliary classification head (optional) ──
        self.aux_classifier = None
        if aux_layer_index is not None:
            assert 0 <= aux_layer_index < num_layers - 1, (
                f"aux_layer_index must be in [0, {num_layers - 2}], got {aux_layer_index}"
            )
            self.aux_classifier = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, num_classes),
            )

    def remove_aux_head(self) -> None:
        """Remove auxiliary head for inference so baseline and aux share identical architecture."""
        self.aux_classifier = None
        self.aux_layer_index = None

    def forward(
        self, x: torch.Tensor, lengths: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass.

        Args:
            x: (batch_size, seq_len) — integer token indices
            lengths: (batch_size,) — true sequence lengths before padding

        Returns:
            final_logits: (batch_size, num_classes)
            aux_logits:   (batch_size, num_classes) or None if no aux head / eval mode
        """
        batch_size, seq_len = x.size()
        embedded = self.embedding(x)  # (batch_size, seq_len, embedding_dim)

        if lengths is not None:
            lengths_cpu = lengths.detach().cpu().clamp(min=1, max=seq_len)
            batch_indices = torch.arange(batch_size, device=x.device)
            last_indices = (lengths - 1).clamp(min=0, max=seq_len - 1)
        else:
            lengths_cpu = None

        aux_logits = None
        out = embedded

        for i in range(self.num_layers):
            if lengths_cpu is not None:
                packed = nn.utils.rnn.pack_padded_sequence(
                    out, lengths_cpu, batch_first=True, enforce_sorted=False
                )
                packed_out, _ = self.lstm_layers[i](packed)
                out, _ = nn.utils.rnn.pad_packed_sequence(
                    packed_out, batch_first=True, total_length=seq_len
                )
            else:
                out, _ = self.lstm_layers[i](out)

            out = self.dropout_layers[i](out)

            # Tap intermediate output for auxiliary classifier (training only)
            if self.training and self.aux_classifier is not None and i == self.aux_layer_index:
                aux_hidden = (
                    out[batch_indices, last_indices, :]
                    if lengths_cpu is not None
                    else out[:, -1, :]
                )
                aux_logits = self.aux_classifier(aux_hidden)

        # Final classification: last real token of the top LSTM layer
        final_hidden = (
            out[batch_indices, last_indices, :]
            if lengths_cpu is not None
            else out[:, -1, :]
        )
        final_logits = self.final_classifier(self.final_dropout(final_hidden))

        return final_logits, aux_logits


def build_model(
    vocab_size: int,
    num_classes: int,
    cfg,
    aux_weight: float = 0.0,
) -> StackedLSTMClassifier:
    """
    Factory function to build either a baseline or auxiliary model.

    If aux_weight > 0, an auxiliary head is attached at cfg.aux_layer_index.
    If aux_weight == 0, no auxiliary head → pure baseline.
    """
    aux_layer = cfg.aux_layer_index if aux_weight > 0.0 else None

    model = StackedLSTMClassifier(
        vocab_size=vocab_size,
        embedding_dim=cfg.embedding_dim,
        hidden_dim=cfg.hidden_dim,
        num_classes=num_classes,
        num_layers=cfg.num_lstm_layers,
        dropout=cfg.dropout,
        aux_layer_index=aux_layer,
        pad_idx=0,  # <PAD> is always index 0
    )
    return model
