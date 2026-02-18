from __future__ import annotations

import argparse
import hashlib
import json
import random
import tarfile
import urllib.parse
import urllib.request
import wave
from pathlib import Path
from typing import Any, Dict

import torch
import torchaudio
from tqdm import tqdm

from .config import load_config
from .datasets import read_transcripts_from_manifest
from .text import normalize_transcript
from .tokenizer import train_sentencepiece
from .utils import ensure_dir, set_reproducibility, utc_timestamp, write_json


def md5sum(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def download_file(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "librispeech-uncertainty-conformer/1.0"})
    with urllib.request.urlopen(req) as response, destination.open("wb") as output:
        total = int(response.headers.get("Content-Length", "0"))
        progress = tqdm(total=total if total > 0 else None, unit="B", unit_scale=True, desc=destination.name)
        while True:
            block = response.read(1024 * 1024)
            if not block:
                break
            output.write(block)
            progress.update(len(block))
        progress.close()


def parse_md5_file(path: Path) -> dict[str, str]:
    checksums: dict[str, str] = {}
    if not path.exists():
        return checksums

    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 2:
                checksums[parts[-1].lstrip("*")] = parts[0]
    return checksums


def _is_within_directory(directory: Path, target: Path) -> bool:
    directory = directory.resolve()
    target = target.resolve()
    return str(target).startswith(str(directory))


def safe_extract_tar(archive: Path, destination: Path) -> None:
    with tarfile.open(archive, "r:*") as tar:
        for member in tar.getmembers():
            member_path = destination / member.name
            if not _is_within_directory(destination, member_path):
                raise RuntimeError(f"Unsafe path detected in archive: {member.name}")
        tar.extractall(path=destination)


def prepare_librispeech(cfg: Dict[str, Any]) -> None:
    paths = cfg["paths"]
    data_cfg = cfg["data"]

    raw_root = ensure_dir(paths["raw_root"])
    extract_root = ensure_dir(paths["extract_root"])
    manifest_root = ensure_dir(paths["manifest_root"])

    urls: list[str] = data_cfg.get("urls", [])
    if not urls:
        raise ValueError("data.urls is required for mode=librispeech")

    md5_url = next((url for url in urls if url.endswith("md5sum.txt")), None)
    md5_map: dict[str, str] = {}

    if md5_url:
        md5_path = raw_root / "md5sum.txt"
        if not md5_path.exists():
            download_file(md5_url, md5_path)
        md5_map = parse_md5_file(md5_path)

    archive_paths: list[Path] = []
    for url in urls:
        name = Path(urllib.parse.urlparse(url).path).name
        if not name:
            raise ValueError(f"Could not infer filename from URL: {url}")
        destination = raw_root / name

        expected_md5 = md5_map.get(name)
        if destination.exists() and expected_md5:
            actual = md5sum(destination)
            if actual != expected_md5:
                destination.unlink()

        if not destination.exists():
            download_file(url, destination)

        if expected_md5:
            actual = md5sum(destination)
            if actual != expected_md5:
                raise RuntimeError(
                    f"Checksum mismatch for {name}: expected {expected_md5}, got {actual}."
                )

        if destination.suffix in {".gz", ".tgz"} and name != "md5sum.txt":
            archive_paths.append(destination)

    for archive in archive_paths:
        marker = extract_root / f".extracted-{archive.name}.ok"
        if marker.exists():
            continue
        safe_extract_tar(archive, extract_root)
        marker.write_text(utc_timestamp(), encoding="utf-8")

    build_librispeech_manifests(cfg, extract_root, manifest_root)


def _read_transcript_file(path: Path, text_cfg: Dict[str, Any]) -> dict[str, str]:
    items: dict[str, str] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            utt_id, transcript = line.split(" ", 1)
            items[utt_id] = normalize_transcript(
                transcript,
                uppercase=text_cfg.get("normalize_uppercase", True),
                strip_punctuation=text_cfg.get("strip_punctuation", True),
            )
    return items


def _audio_duration_seconds(audio_path: Path) -> float:
    try:
        info = torchaudio.info(str(audio_path))
        if info.sample_rate <= 0:
            return 0.0
        return float(info.num_frames) / float(info.sample_rate)
    except Exception:
        return 0.0


def _manifest_path(manifest_root: Path, split: str) -> Path:
    return manifest_root / f"{split}.jsonl"


def _write_wav_pcm16(path: Path, waveform: torch.Tensor, sample_rate: int) -> None:
    wav = waveform.detach().cpu()
    if wav.ndim == 1:
        wav = wav.unsqueeze(0)
    if wav.ndim != 2:
        raise ValueError(f"Expected waveform with shape [channels, frames], got {tuple(wav.shape)}")
    if wav.size(0) > 1:
        wav = wav.mean(dim=0, keepdim=True)

    pcm16 = (wav.squeeze(0).clamp(-1.0, 1.0) * 32767.0).round().to(torch.int16).numpy()
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm16.tobytes())


def build_librispeech_manifests(cfg: Dict[str, Any], extract_root: Path, manifest_root: Path) -> None:
    text_cfg = cfg.get("text", {})
    data_cfg = cfg.get("data", {})

    requested_splits = (
        data_cfg.get("train_subsets", [])
        + data_cfg.get("dev_subsets", [])
        + data_cfg.get("test_subsets", [])
    )

    librispeech_root = extract_root / "LibriSpeech"
    if not librispeech_root.exists():
        raise FileNotFoundError(f"Expected extraction at {librispeech_root}")

    for split in requested_splits:
        split_root = librispeech_root / split
        if not split_root.exists():
            raise FileNotFoundError(f"Missing split directory: {split_root}")

        transcript_maps: dict[str, str] = {}
        for trans_path in split_root.rglob("*.trans.txt"):
            transcript_maps.update(_read_transcript_file(trans_path, text_cfg))

        out_path = _manifest_path(manifest_root, split)
        count = 0
        with out_path.open("w", encoding="utf-8") as handle:
            for utt_id, transcript in transcript_maps.items():
                utt_parts = utt_id.split("-")
                if len(utt_parts) >= 2:
                    speaker, chapter = utt_parts[0], utt_parts[1]
                    canonical_base = split_root / speaker / chapter / utt_id
                else:
                    canonical_base = split_root / utt_id
                audio_candidates = [
                    canonical_base.with_suffix(".flac"),
                    canonical_base.with_suffix(".wav"),
                    canonical_base.with_suffix(".sph"),
                    split_root / f"{utt_id}.flac",
                    split_root / f"{utt_id}.wav",
                ]

                audio_path = next((p for p in audio_candidates if p.exists()), None)
                if audio_path is None:
                    continue

                record = {
                    "id": utt_id,
                    "audio_filepath": str(audio_path.resolve()),
                    "text": transcript,
                    "duration": _audio_duration_seconds(audio_path),
                    "split": split,
                }
                handle.write(json.dumps(record) + "\n")
                count += 1

        if count == 0:
            raise RuntimeError(f"No manifest records were generated for split={split}")

    merge_train_manifests(manifest_root, data_cfg.get("train_subsets", []))


def merge_train_manifests(manifest_root: Path, train_subsets: list[str]) -> None:
    train_path = _manifest_path(manifest_root, "train")
    with train_path.open("w", encoding="utf-8") as out_handle:
        for split in train_subsets:
            split_path = _manifest_path(manifest_root, split)
            with split_path.open("r", encoding="utf-8") as in_handle:
                for line in in_handle:
                    out_handle.write(line)


def prepare_synthetic(cfg: Dict[str, Any]) -> None:
    paths = cfg["paths"]
    data_cfg = cfg["data"]
    text_cfg = cfg.get("text", {})
    sample_rate = int(data_cfg.get("sample_rate", 16000))

    synthetic_root = ensure_dir(Path(paths["data_root"]) / "synthetic")
    manifest_root = ensure_dir(paths["manifest_root"])

    words = [
        "HELLO",
        "WORLD",
        "SPEECH",
        "RECOGNITION",
        "MODEL",
        "CURRICULUM",
        "UNCERTAINTY",
        "BASELINE",
        "EXPERIMENT",
        "TOKEN",
        "AUDIO",
        "ROBUST",
    ]

    splits: dict[str, int] = data_cfg.get("synthetic", {}).get("splits", {})
    for split, n_samples in splits.items():
        split_dir = ensure_dir(synthetic_root / split)
        manifest_path = _manifest_path(manifest_root, split)

        with manifest_path.open("w", encoding="utf-8") as handle:
            for idx in range(int(n_samples)):
                utt_id = f"{split}-{idx:05d}"
                phrase_len = random.randint(3, 8)
                phrase = " ".join(random.choice(words) for _ in range(phrase_len))
                text = normalize_transcript(
                    phrase,
                    uppercase=text_cfg.get("normalize_uppercase", True),
                    strip_punctuation=text_cfg.get("strip_punctuation", True),
                )

                duration = 0.35 + 0.12 * phrase_len + random.random() * 0.2
                num_frames = int(duration * sample_rate)
                t = torch.linspace(0, duration, num_frames, dtype=torch.float32)
                waveform = (
                    0.15 * torch.sin(2.0 * torch.pi * 220.0 * t)
                    + 0.07 * torch.sin(2.0 * torch.pi * 440.0 * t)
                    + 0.03 * torch.randn_like(t)
                ).clamp(-1.0, 1.0)

                audio_path = split_dir / f"{utt_id}.wav"
                _write_wav_pcm16(audio_path, waveform, sample_rate=sample_rate)

                record = {
                    "id": utt_id,
                    "audio_filepath": str(audio_path.resolve()),
                    "text": text,
                    "duration": float(duration),
                    "split": split,
                }
                handle.write(json.dumps(record) + "\n")

    if (manifest_root / "train.jsonl").exists() is False and (manifest_root / "train-clean-100.jsonl").exists():
        merge_train_manifests(manifest_root, ["train-clean-100", "train-clean-360"])


def train_tokenizer_from_manifests(cfg: Dict[str, Any]) -> str:
    manifest_root = Path(cfg["paths"]["manifest_root"])
    tok_cfg = cfg["tokenizer"]

    train_manifest = manifest_root / "train.jsonl"
    if not train_manifest.exists():
        # For synthetic configs train split is emitted directly.
        train_manifest = manifest_root / "train.jsonl"

    if not train_manifest.exists():
        raise FileNotFoundError(
            f"Could not find train manifest at {train_manifest}. Data preparation likely failed."
        )

    texts = read_transcripts_from_manifest(train_manifest)
    model_path = train_sentencepiece(
        texts=texts,
        model_prefix=tok_cfg["model_prefix"],
        vocab_size=int(tok_cfg["vocab_size"]),
        model_type=str(tok_cfg.get("model_type", "bpe")),
    )
    return model_path


def write_data_summary(cfg: Dict[str, Any], tokenizer_model: str) -> None:
    artifacts_root = Path(cfg["paths"]["artifacts_root"])
    payload = {
        "prepared_at_utc": utc_timestamp(),
        "mode": cfg["data"]["mode"],
        "tokenizer_model": tokenizer_model,
        "manifest_root": cfg["paths"]["manifest_root"],
    }
    write_json(artifacts_root / "data_summary.json", payload)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare LibriSpeech data and tokenizer.")
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    project_cfg = cfg.get("project", {})
    set_reproducibility(seed=int(project_cfg.get("seed", 1337)), deterministic=bool(project_cfg.get("deterministic", True)))

    mode = cfg["data"].get("mode", "synthetic")
    if mode == "librispeech":
        prepare_librispeech(cfg)
    elif mode == "synthetic":
        prepare_synthetic(cfg)
    else:
        raise ValueError(f"Unsupported data mode: {mode}")

    tokenizer_model = train_tokenizer_from_manifests(cfg)
    write_data_summary(cfg, tokenizer_model)

    print(f"Data preparation completed. Tokenizer: {tokenizer_model}")


if __name__ == "__main__":
    main()
