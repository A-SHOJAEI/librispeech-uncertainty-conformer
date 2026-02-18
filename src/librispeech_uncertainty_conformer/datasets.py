from __future__ import annotations

import json
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torchaudio
from torch.utils.data import DataLoader, Dataset

from .tokenizer import CTCTokenizer


@dataclass
class Sample:
    utt_id: str
    audio_filepath: str
    text: str
    duration: float
    split: str


class SpeechDataset(Dataset):
    def __init__(
        self,
        manifest_path: str | Path,
        tokenizer: CTCTokenizer,
        sample_rate: int,
        n_mels: int,
        win_length_ms: int,
        hop_length_ms: int,
        specaugment: bool = False,
    ) -> None:
        self.samples = load_manifest(manifest_path)
        self.tokenizer = tokenizer
        self.sample_rate = sample_rate
        self.specaugment = specaugment
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=int(sample_rate * (win_length_ms / 1000.0)),
            win_length=int(sample_rate * (win_length_ms / 1000.0)),
            hop_length=int(sample_rate * (hop_length_ms / 1000.0)),
            n_mels=n_mels,
            power=2.0,
        )
        self.freq_mask = torchaudio.transforms.FrequencyMasking(freq_mask_param=12)
        self.time_mask = torchaudio.transforms.TimeMasking(time_mask_param=24)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.samples[idx]
        waveform, sr = load_audio(sample.audio_filepath)
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        if sr != self.sample_rate:
            waveform = torchaudio.functional.resample(waveform, sr, self.sample_rate)

        features = self.mel(waveform).squeeze(0).transpose(0, 1)
        features = torch.log(features + 1e-6)

        if self.specaugment:
            features_aug = features.transpose(0, 1)
            features_aug = self.freq_mask(features_aug)
            features_aug = self.time_mask(features_aug)
            features = features_aug.transpose(0, 1)

        token_ids = self.tokenizer.encode(sample.text)
        if len(token_ids) == 0:
            token_ids = [1]

        return {
            "utt_id": sample.utt_id,
            "features": features,
            "feature_length": features.shape[0],
            "targets": torch.tensor(token_ids, dtype=torch.long),
            "target_length": len(token_ids),
            "text": sample.text,
            "duration": float(sample.duration),
        }


def load_audio(path: str | Path) -> tuple[torch.Tensor, int]:
    try:
        return torchaudio.load(str(path))
    except RuntimeError as exc:
        if Path(path).suffix.lower() != ".wav":
            raise
        return load_wav_with_stdlib(path, cause=exc)


def load_wav_with_stdlib(path: str | Path, cause: Exception | None = None) -> tuple[torch.Tensor, int]:
    try:
        with wave.open(str(path), "rb") as handle:
            channels = handle.getnchannels()
            sample_rate = handle.getframerate()
            sample_width = handle.getsampwidth()
            n_frames = handle.getnframes()
            audio_bytes = handle.readframes(n_frames)
    except Exception as exc:
        if cause is None:
            raise
        raise RuntimeError(f"Failed to load audio file {path}") from cause

    if sample_width == 1:
        pcm = np.frombuffer(audio_bytes, dtype=np.uint8).astype(np.float32)
        pcm = (pcm - 128.0) / 128.0
    elif sample_width == 2:
        pcm = np.frombuffer(audio_bytes, dtype="<i2").astype(np.float32) / 32768.0
    elif sample_width == 4:
        pcm = np.frombuffer(audio_bytes, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        if cause is None:
            raise RuntimeError(f"Unsupported WAV sample width for {path}: {sample_width} bytes")
        raise RuntimeError(f"Unsupported WAV sample width for {path}: {sample_width} bytes") from cause

    if channels > 1:
        pcm = pcm.reshape(-1, channels).mean(axis=1)

    waveform = torch.from_numpy(pcm).unsqueeze(0)
    return waveform, sample_rate


def collate_batch(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    feature_lengths = torch.tensor([item["feature_length"] for item in items], dtype=torch.long)
    target_lengths = torch.tensor([item["target_length"] for item in items], dtype=torch.long)

    max_frames = int(feature_lengths.max().item())
    feat_dim = items[0]["features"].shape[1]

    padded = torch.zeros((len(items), max_frames, feat_dim), dtype=torch.float32)
    for i, item in enumerate(items):
        frames = item["feature_length"]
        padded[i, :frames, :] = item["features"]

    targets = torch.cat([item["targets"] for item in items], dim=0)

    return {
        "utt_ids": [item["utt_id"] for item in items],
        "features": padded,
        "feature_lengths": feature_lengths,
        "targets": targets,
        "target_lengths": target_lengths,
        "texts": [item["text"] for item in items],
        "durations": torch.tensor([item["duration"] for item in items], dtype=torch.float32),
    }


def make_dataloader(
    manifest_path: str | Path,
    tokenizer: CTCTokenizer,
    batch_size: int,
    num_workers: int,
    sample_rate: int,
    n_mels: int,
    win_length_ms: int,
    hop_length_ms: int,
    shuffle: bool,
    specaugment: bool,
) -> DataLoader:
    dataset = SpeechDataset(
        manifest_path=manifest_path,
        tokenizer=tokenizer,
        sample_rate=sample_rate,
        n_mels=n_mels,
        win_length_ms=win_length_ms,
        hop_length_ms=hop_length_ms,
        specaugment=specaugment,
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_batch,
    )


def load_manifest(path: str | Path) -> list[Sample]:
    items: list[Sample] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            payload = json.loads(line)
            items.append(
                Sample(
                    utt_id=payload["id"],
                    audio_filepath=payload["audio_filepath"],
                    text=payload["text"],
                    duration=float(payload.get("duration", 0.0)),
                    split=payload.get("split", "unknown"),
                )
            )
    return items


def read_transcripts_from_manifest(path: str | Path) -> list[str]:
    texts: list[str] = []
    for item in load_manifest(path):
        if item.text:
            texts.append(item.text)
    return texts
