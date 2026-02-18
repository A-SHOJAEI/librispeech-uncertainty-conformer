from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn as nn
import torchaudio


def _conv_out_length(length: torch.Tensor, kernel_size: int, stride: int, padding: int) -> torch.Tensor:
    return torch.div(length + (2 * padding) - kernel_size, stride, rounding_mode="floor") + 1


def _conv_out_dim(size: int, kernel_size: int, stride: int, padding: int) -> int:
    return ((size + (2 * padding) - kernel_size) // stride) + 1


class DeepSpeech2CTC(nn.Module):
    def __init__(self, n_mels: int, vocab_size: int, hidden_size: int = 256, lstm_layers: int = 5) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )

        freq_out = _conv_out_dim(_conv_out_dim(n_mels, 3, 2, 1), 3, 2, 1)
        rnn_input = 32 * freq_out

        self.rnn = nn.LSTM(
            input_size=rnn_input,
            hidden_size=hidden_size,
            num_layers=lstm_layers,
            dropout=0.1,
            bidirectional=True,
            batch_first=True,
        )
        self.classifier = nn.Linear(hidden_size * 2, vocab_size)

    def forward(self, features: torch.Tensor, feature_lengths: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = features.unsqueeze(1)
        x = self.conv(x)

        out_lengths = _conv_out_length(feature_lengths, 3, 2, 1)
        out_lengths = _conv_out_length(out_lengths, 3, 2, 1)

        x = x.permute(0, 2, 1, 3).contiguous()
        bsz, frames, channels, freq = x.shape
        x = x.view(bsz, frames, channels * freq)

        packed = nn.utils.rnn.pack_padded_sequence(
            x, out_lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        packed_out, _ = self.rnn(packed)
        unpacked, _ = nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True)
        logits = self.classifier(unpacked)

        return logits, out_lengths


class ConformerCTC(nn.Module):
    def __init__(self, n_mels: int, vocab_size: int, d_model: int = 256, num_layers: int = 12) -> None:
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.LayerNorm(n_mels),
            nn.Linear(n_mels, d_model),
            nn.Dropout(0.1),
        )
        self.encoder = torchaudio.models.Conformer(
            input_dim=d_model,
            num_heads=4,
            ffn_dim=d_model * 4,
            num_layers=num_layers,
            depthwise_conv_kernel_size=31,
            dropout=0.1,
        )
        self.classifier = nn.Linear(d_model, vocab_size)

    def forward(self, features: torch.Tensor, feature_lengths: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.input_proj(features)
        encoded, out_lengths = self.encoder(x, feature_lengths)
        logits = self.classifier(encoded)
        return logits, out_lengths


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1), :]


class TransformerCTC(nn.Module):
    def __init__(self, n_mels: int, vocab_size: int, d_model: int = 256, num_layers: int = 12) -> None:
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.LayerNorm(n_mels),
            nn.Linear(n_mels, d_model),
            nn.Dropout(0.1),
        )
        self.pos = PositionalEncoding(d_model=d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=4,
            dim_feedforward=d_model * 4,
            dropout=0.1,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.classifier = nn.Linear(d_model, vocab_size)

    def forward(self, features: torch.Tensor, feature_lengths: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.input_proj(features)
        x = self.pos(x)

        max_len = x.size(1)
        steps = torch.arange(max_len, device=x.device).unsqueeze(0)
        mask = steps >= feature_lengths.unsqueeze(1)

        encoded = self.encoder(x, src_key_padding_mask=mask)
        logits = self.classifier(encoded)
        return logits, feature_lengths


@dataclass
class ModelSpec:
    name: str
    model: nn.Module


def build_model(model_name: str, n_mels: int, vocab_size: int) -> nn.Module:
    if model_name == "deepspeech2":
        return DeepSpeech2CTC(n_mels=n_mels, vocab_size=vocab_size)
    if model_name == "conformer":
        return ConformerCTC(n_mels=n_mels, vocab_size=vocab_size)
    if model_name == "transformer":
        return TransformerCTC(n_mels=n_mels, vocab_size=vocab_size)
    raise ValueError(f"Unsupported model: {model_name}")
