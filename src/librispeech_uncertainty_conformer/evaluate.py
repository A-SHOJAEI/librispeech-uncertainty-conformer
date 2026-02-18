from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Dict

import torch

from .config import config_hash, load_config
from .datasets import make_dataloader
from .metrics import bootstrap_delta_ci, char_error_stats, safe_ratio, word_error_stats
from .models import build_model
from .report import generate_report_file
from .text import normalize_transcript
from .tokenizer import CTCTokenizer
from .trainer import ctc_greedy_decode, manifest_for_split
from .utils import ensure_dir, env_snapshot, git_commit_hash, select_device, set_reproducibility, utc_timestamp, write_json


def evaluate_split(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    tokenizer: CTCTokenizer,
    device: torch.device,
) -> tuple[dict[str, float], dict[str, list[int]]]:
    model.eval()

    word_errors: list[int] = []
    word_totals: list[int] = []
    char_errors: list[int] = []
    char_totals: list[int] = []

    total_audio = 0.0
    decode_seconds = 0.0

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    with torch.no_grad():
        for batch in dataloader:
            features = batch["features"].to(device)
            feature_lengths = batch["feature_lengths"].to(device)

            start = time.perf_counter()
            logits, out_lengths = model(features, feature_lengths)
            token_batches = ctc_greedy_decode(logits, out_lengths)
            decode_seconds += time.perf_counter() - start

            total_audio += float(batch["durations"].sum().item())

            for ref_text, token_ids in zip(batch["texts"], token_batches):
                hyp_text = normalize_transcript(tokenizer.decode(token_ids))
                w_err, w_total = word_error_stats(ref_text, hyp_text)
                c_err, c_total = char_error_stats(ref_text, hyp_text)
                word_errors.append(w_err)
                word_totals.append(w_total)
                char_errors.append(c_err)
                char_totals.append(c_total)

    wer = safe_ratio(sum(word_errors), sum(word_totals))
    cer = safe_ratio(sum(char_errors), sum(char_totals))
    rtf = decode_seconds / max(total_audio, 1e-6)
    throughput = total_audio / max(decode_seconds, 1e-6)

    peak_vram = (
        int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
    )

    summary = {
        "wer": wer,
        "cer": cer,
        "rtf": rtf,
        "throughput_audio_sec_per_sec": throughput,
        "peak_vram_bytes": peak_vram,
        "num_utterances": len(word_errors),
    }
    stats = {
        "word_errors": word_errors,
        "word_totals": word_totals,
        "char_errors": char_errors,
        "char_totals": char_totals,
    }
    return summary, stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate ASR checkpoints and generate reports.")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    project_cfg = cfg.get("project", {})

    set_reproducibility(seed=int(project_cfg.get("seed", 1337)), deterministic=bool(project_cfg.get("deterministic", True)))

    tokenizer_path = Path(f"{cfg['tokenizer']['model_prefix']}.model")
    if not tokenizer_path.exists():
        raise FileNotFoundError(f"Tokenizer model not found: {tokenizer_path}")

    tokenizer = CTCTokenizer(tokenizer_path)
    device = select_device(str(cfg["training"].get("device", "auto")))

    feature_cfg = cfg["features"]
    batch_size = int(cfg["training"]["batch_size"])
    num_workers = int(cfg["training"]["num_workers"])
    sample_rate = int(cfg["data"].get("sample_rate", 16000))

    eval_cfg = cfg.get("evaluation", {})
    eval_splits: list[str] = eval_cfg.get("splits", ["dev-clean", "dev-other", "test-clean", "test-other"])

    all_results: dict[str, Any] = {
        "project": cfg.get("project", {}),
        "config_hash": config_hash(cfg),
        "config_path": cfg["_meta"]["config_path"],
        "git_commit": git_commit_hash(),
        "evaluated_at_utc": utc_timestamp(),
        "device": str(device),
        "env": env_snapshot(),
        "experiments": {},
        "comparisons": {},
    }

    per_utt_store: dict[str, dict[str, dict[str, list[int]]]] = {}

    checkpoint_root = Path(cfg["paths"]["checkpoint_root"])

    for exp_cfg in cfg.get("experiments", []):
        exp_name = exp_cfg["name"]
        checkpoint_path = checkpoint_root / f"{exp_name}.pt"
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Missing checkpoint for experiment '{exp_name}': {checkpoint_path}")

        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        model = build_model(
            model_name=str(exp_cfg["model"]),
            n_mels=int(feature_cfg["n_mels"]),
            vocab_size=tokenizer.vocab_size,
        ).to(device)
        model.load_state_dict(checkpoint["state_dict"])

        exp_results = {
            "description": exp_cfg.get("description", ""),
            "model": exp_cfg.get("model", ""),
            "checkpoint": str(checkpoint_path),
            "splits": {},
        }
        per_utt_store[exp_name] = {}

        for split in eval_splits:
            dataloader = make_dataloader(
                manifest_path=manifest_for_split(cfg, split),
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
            split_summary, split_stats = evaluate_split(model, dataloader, tokenizer, device)
            exp_results["splits"][split] = split_summary
            per_utt_store[exp_name][split] = split_stats
            print(
                f"[eval] {exp_name} {split} wer={split_summary['wer']:.4f} cer={split_summary['cer']:.4f}"
            )

        all_results["experiments"][exp_name] = exp_results

    baseline_name = str(eval_cfg.get("baseline_experiment", "baseline_deepspeech2"))
    if baseline_name in per_utt_store:
        for split in eval_splits:
            all_results["comparisons"].setdefault(split, {})
            base_stats = per_utt_store[baseline_name][split]
            for exp_name, exp_stats_map in per_utt_store.items():
                if exp_name == baseline_name:
                    continue
                exp_stats = exp_stats_map[split]
                ci = bootstrap_delta_ci(
                    baseline_errors=base_stats["word_errors"],
                    baseline_totals=base_stats["word_totals"],
                    experiment_errors=exp_stats["word_errors"],
                    experiment_totals=exp_stats["word_totals"],
                    n_samples=int(eval_cfg.get("bootstrap_samples", 1000)),
                    confidence=float(eval_cfg.get("bootstrap_confidence", 0.95)),
                    seed=int(project_cfg.get("seed", 1337)),
                )
                all_results["comparisons"][split][exp_name] = {"delta_wer": ci}

    artifacts_root = ensure_dir(cfg["paths"]["artifacts_root"])
    results_path = artifacts_root / "results.json"
    report_path = artifacts_root / "report.md"

    write_json(results_path, all_results)
    generate_report_file(all_results, cfg, report_path)

    print(f"Evaluation complete: {results_path}")
    print(f"Report complete: {report_path}")


if __name__ == "__main__":
    main()
