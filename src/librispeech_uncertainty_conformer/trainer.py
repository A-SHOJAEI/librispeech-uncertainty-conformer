from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import torch
import torch.nn as nn
from tqdm import tqdm

from .config import config_hash, load_config
from .datasets import make_dataloader
from .metrics import safe_ratio, word_error_stats
from .models import build_model
from .text import normalize_transcript
from .tokenizer import CTCTokenizer
from .utils import ensure_dir, env_snapshot, git_commit_hash, select_device, set_reproducibility, utc_timestamp, write_json


@dataclass
class EntropyTracker:
    ema: float

    def __post_init__(self) -> None:
        self.values: dict[str, float] = {}

    def update(self, utt_ids: list[str], entropy_values: torch.Tensor) -> None:
        for i, utt_id in enumerate(utt_ids):
            value = float(entropy_values[i].item())
            prev = self.values.get(utt_id, value)
            self.values[utt_id] = self.ema * prev + (1.0 - self.ema) * value

    def get(self, utt_id: str, fallback: float) -> float:
        return self.values.get(utt_id, fallback)


def manifest_for_split(cfg: Dict[str, Any], split: str) -> Path:
    path = Path(cfg["paths"]["manifest_root"]) / f"{split}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"Missing manifest for split '{split}': {path}")
    return path


def ctc_greedy_decode(logits: torch.Tensor, lengths: torch.Tensor, blank_id: int = 0) -> list[list[int]]:
    predictions = torch.argmax(logits, dim=-1)
    decoded: list[list[int]] = []

    for i in range(predictions.size(0)):
        last = None
        seq: list[int] = []
        for token in predictions[i, : int(lengths[i].item())].tolist():
            if token == blank_id:
                last = None
                continue
            if token == last:
                continue
            seq.append(token)
            last = token
        decoded.append(seq)

    return decoded


def batch_entropy(logits: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    probs = torch.softmax(logits.detach(), dim=-1)
    ent = -(probs * torch.log(probs + 1e-8)).sum(dim=-1)
    ent = ent / max(math.log(logits.size(-1)), 1e-6)

    time_idx = torch.arange(logits.size(1), device=logits.device).unsqueeze(0)
    mask = time_idx < lengths.unsqueeze(1)
    ent = (ent * mask).sum(dim=1) / torch.clamp(mask.sum(dim=1), min=1)
    return ent


def uncertainty_weights(
    utt_ids: list[str],
    entropy_values: torch.Tensor,
    tracker: EntropyTracker,
    epoch_idx: int,
    warmup_epochs: int,
) -> torch.Tensor:
    tracker.update(utt_ids, entropy_values)
    progress = min(1.0, float(epoch_idx + 1) / float(max(warmup_epochs, 1)))

    weights = []
    for i, utt_id in enumerate(utt_ids):
        difficulty = tracker.get(utt_id, float(entropy_values[i].item()))
        weight = 1.0 - (1.0 - progress) * difficulty
        weights.append(max(0.1, min(weight, 1.0)))

    return torch.tensor(weights, device=entropy_values.device, dtype=torch.float32)


def evaluate_dev(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    tokenizer: CTCTokenizer,
    ctc_loss: nn.CTCLoss,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_words = 0
    total_word_errors = 0

    with torch.no_grad():
        for batch in dataloader:
            features = batch["features"].to(device)
            feature_lengths = batch["feature_lengths"].to(device)
            targets = batch["targets"].to(device)
            target_lengths = batch["target_lengths"]

            logits, out_lengths = model(features, feature_lengths)
            log_probs = torch.log_softmax(logits, dim=-1).transpose(0, 1)

            loss_vec = ctc_loss(
                log_probs,
                targets,
                out_lengths.cpu().to(dtype=torch.long),
                target_lengths.cpu().to(dtype=torch.long),
            )
            total_loss += float(loss_vec.mean().item())

            pred_ids = ctc_greedy_decode(logits, out_lengths)
            for ref_text, token_ids in zip(batch["texts"], pred_ids):
                hyp_text = normalize_transcript(tokenizer.decode(token_ids))
                errors, total = word_error_stats(ref_text, hyp_text)
                total_word_errors += errors
                total_words += total

    denom = max(len(dataloader), 1)
    return {
        "loss": total_loss / denom,
        "wer": safe_ratio(total_word_errors, total_words),
    }


def train_experiment(
    cfg: Dict[str, Any],
    exp_cfg: Dict[str, Any],
    tokenizer: CTCTokenizer,
    device: torch.device,
) -> dict[str, Any]:
    training_cfg = cfg["training"]
    feature_cfg = cfg["features"]

    batch_size = int(training_cfg["batch_size"])
    num_workers = int(training_cfg["num_workers"])
    sample_rate = int(cfg["data"].get("sample_rate", 16000))

    train_loader = make_dataloader(
        manifest_path=manifest_for_split(cfg, "train"),
        tokenizer=tokenizer,
        batch_size=batch_size,
        num_workers=num_workers,
        sample_rate=sample_rate,
        n_mels=int(feature_cfg["n_mels"]),
        win_length_ms=int(feature_cfg["win_length_ms"]),
        hop_length_ms=int(feature_cfg["hop_length_ms"]),
        shuffle=True,
        specaugment=bool(exp_cfg.get("specaugment", True)),
    )

    val_loader = make_dataloader(
        manifest_path=manifest_for_split(cfg, str(training_cfg.get("validation_split", "dev-other"))),
        tokenizer=tokenizer,
        batch_size=batch_size,
        num_workers=num_workers,
        sample_rate=sample_rate,
        n_mels=int(feature_cfg["n_mels"]),
        win_length_ms=int(feature_cfg["win_length_ms"]),
        hop_length_ms=int(feature_cfg["hop_length_ms"]),
        shuffle=False,
        specaugment=False,
    )

    model = build_model(
        model_name=str(exp_cfg["model"]),
        n_mels=int(feature_cfg["n_mels"]),
        vocab_size=tokenizer.vocab_size,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training_cfg["learning_rate"]),
        weight_decay=float(training_cfg["weight_decay"]),
    )

    ctc_loss = nn.CTCLoss(blank=tokenizer.blank_id, reduction="none", zero_infinity=True)

    amp_enabled = bool(training_cfg.get("amp", False)) and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)

    tracker = EntropyTracker(ema=float(training_cfg.get("uncertainty_entropy_ema", 0.9)))
    warmup_epochs = int(training_cfg.get("curriculum_warmup_epochs", 1))

    checkpoint_root = ensure_dir(cfg["paths"]["checkpoint_root"])
    checkpoint_path = checkpoint_root / f"{exp_cfg['name']}.pt"

    epochs = int(training_cfg["epochs"])
    best_val_wer = float("inf")
    history: list[dict[str, float]] = []

    for epoch in range(epochs):
        model.train()
        train_loss_sum = 0.0
        train_batches = 0

        audio_seconds = 0.0
        step_start = time.perf_counter()

        progress = tqdm(train_loader, desc=f"train {exp_cfg['name']} epoch {epoch + 1}/{epochs}")
        for batch in progress:
            features = batch["features"].to(device)
            feature_lengths = batch["feature_lengths"].to(device)
            targets = batch["targets"].to(device)
            target_lengths = batch["target_lengths"]

            optimizer.zero_grad(set_to_none=True)

            autocast_kwargs: dict[str, Any] = {"device_type": device.type, "enabled": amp_enabled}
            if device.type == "cuda":
                autocast_kwargs["dtype"] = torch.float16

            with torch.autocast(**autocast_kwargs):
                logits, out_lengths = model(features, feature_lengths)
                log_probs = torch.log_softmax(logits, dim=-1).transpose(0, 1)
                loss_vec = ctc_loss(
                    log_probs,
                    targets,
                    out_lengths.cpu().to(dtype=torch.long),
                    target_lengths.cpu().to(dtype=torch.long),
                )

                if exp_cfg.get("uncertainty_curriculum", False):
                    entropy = batch_entropy(logits, out_lengths)
                    weights = uncertainty_weights(
                        utt_ids=batch["utt_ids"],
                        entropy_values=entropy,
                        tracker=tracker,
                        epoch_idx=epoch,
                        warmup_epochs=warmup_epochs,
                    )
                    loss = (loss_vec * weights).sum() / torch.clamp(weights.sum(), min=1e-6)
                else:
                    loss = loss_vec.mean()

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(training_cfg.get("grad_clip_norm", 5.0)))
            scaler.step(optimizer)
            scaler.update()

            train_loss_sum += float(loss.item())
            train_batches += 1
            audio_seconds += float(batch["durations"].sum().item())

            progress.set_postfix(loss=f"{loss.item():.4f}")

        elapsed = max(time.perf_counter() - step_start, 1e-6)
        throughput = audio_seconds / elapsed

        dev_metrics = evaluate_dev(model, val_loader, tokenizer, ctc_loss, device)
        train_loss = train_loss_sum / max(train_batches, 1)

        epoch_metrics = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "dev_loss": dev_metrics["loss"],
            "dev_wer": dev_metrics["wer"],
            "train_audio_sec_per_sec": throughput,
        }
        history.append(epoch_metrics)

        if dev_metrics["wer"] <= best_val_wer:
            best_val_wer = dev_metrics["wer"]
            torch.save(
                {
                    "experiment": exp_cfg,
                    "state_dict": model.state_dict(),
                    "tokenizer_model": f"{cfg['tokenizer']['model_prefix']}.model",
                    "feature_config": feature_cfg,
                    "created_at_utc": utc_timestamp(),
                    "best_dev_wer": best_val_wer,
                },
                checkpoint_path,
            )

    return {
        "experiment": exp_cfg,
        "checkpoint": str(checkpoint_path),
        "best_dev_wer": best_val_wer,
        "history": history,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train ASR experiments.")
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    parser.add_argument(
        "--experiments",
        default="",
        help="Optional comma-separated experiment names to run. Defaults to all experiments in config.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    project_cfg = cfg.get("project", {})
    set_reproducibility(seed=int(project_cfg.get("seed", 1337)), deterministic=bool(project_cfg.get("deterministic", True)))

    tokenizer_path = Path(f"{cfg['tokenizer']['model_prefix']}.model")
    if not tokenizer_path.exists():
        raise FileNotFoundError(
            f"Tokenizer model not found at {tokenizer_path}. Run data preparation first."
        )

    tokenizer = CTCTokenizer(tokenizer_path)
    device = select_device(str(cfg["training"].get("device", "auto")))

    requested = {name.strip() for name in args.experiments.split(",") if name.strip()}
    experiments = []
    for exp in cfg.get("experiments", []):
        if requested and exp["name"] not in requested:
            continue
        experiments.append(exp)

    if not experiments:
        raise ValueError("No experiments selected for training.")

    summaries: dict[str, Any] = {
        "project": cfg.get("project", {}),
        "config_hash": config_hash(cfg),
        "config_path": cfg["_meta"]["config_path"],
        "git_commit": git_commit_hash(),
        "device": str(device),
        "env": env_snapshot(),
        "experiments": {},
    }

    for exp_cfg in experiments:
        print(f"[train] Starting experiment: {exp_cfg['name']}")
        summary = train_experiment(cfg, exp_cfg, tokenizer, device)
        summaries["experiments"][exp_cfg["name"]] = summary
        print(f"[train] Completed {exp_cfg['name']} best_dev_wer={summary['best_dev_wer']:.4f}")

    artifacts_root = ensure_dir(cfg["paths"]["artifacts_root"])
    write_json(artifacts_root / "train_summary.json", summaries)


if __name__ == "__main__":
    main()
