from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict

from .config import load_config
from .utils import read_json, utc_timestamp


def _fmt_pct(value: float) -> str:
    return f"{value * 100:.2f}%"


def _fmt_float(value: float) -> str:
    return f"{value:.4f}"


def generate_report_markdown(results: Dict[str, Any], cfg: Dict[str, Any]) -> str:
    project = cfg.get("project", {})
    eval_cfg = cfg.get("evaluation", {})

    lines: list[str] = []
    lines.append(f"# {project.get('title', project.get('name', 'ASR Research Report'))}")
    lines.append("")
    lines.append(f"Generated: {utc_timestamp()}")
    lines.append(f"Config: `{cfg['_meta']['config_path']}`")
    lines.append("")

    lines.append("## Research question")
    lines.append(
        "On LibriSpeech, can uncertainty-aware curriculum weighting in a Conformer-CTC system reduce "
        "WER on `test-other` while maintaining `test-clean` performance at the same compute budget?"
    )
    lines.append("")

    lines.append("## Tracked experiments")
    for exp_name, exp_result in results.get("experiments", {}).items():
        desc = exp_result.get("description", "")
        lines.append(f"- `{exp_name}`: {desc}")
    lines.append("")

    for split in eval_cfg.get("splits", []):
        lines.append(f"## Split: {split}")
        lines.append("| Experiment | WER | CER | RTF | Throughput (audio sec/s) |")
        lines.append("|---|---:|---:|---:|---:|")
        for exp_name, exp_result in results.get("experiments", {}).items():
            metrics = exp_result.get("splits", {}).get(split)
            if not metrics:
                continue
            lines.append(
                f"| `{exp_name}` | {_fmt_pct(metrics['wer'])} | {_fmt_pct(metrics['cer'])} | "
                f"{_fmt_float(metrics['rtf'])} | {_fmt_float(metrics['throughput_audio_sec_per_sec'])} |"
            )
        lines.append("")

    lines.append("## Bootstrap confidence intervals (WER deltas vs baseline)")
    comparisons = results.get("comparisons", {})
    if not comparisons:
        lines.append("No baseline comparison could be computed.")
    else:
        for split, split_comp in comparisons.items():
            lines.append(f"### {split}")
            lines.append("| Experiment | Mean Delta WER | 95% CI |")
            lines.append("|---|---:|---:|")
            for exp_name, payload in split_comp.items():
                delta = payload["delta_wer"]
                lines.append(
                    f"| `{exp_name}` | {_fmt_pct(delta['delta'])} | "
                    f"[{_fmt_pct(delta['lower'])}, {_fmt_pct(delta['upper'])}] |"
                )
            lines.append("")

    lines.append("## Baseline and required ablation")
    baseline_name = eval_cfg.get("baseline_experiment", "baseline_deepspeech2")
    ablation_name = eval_cfg.get("ablation_experiment", "ablation_uniform_weighting")
    lines.append(f"- Baseline: `{baseline_name}` (DeepSpeech2-style 2D-CNN + 5-layer BiLSTM CTC).")
    lines.append(f"- Ablation: `{ablation_name}` (remove uncertainty-aware curriculum; uniform loss weighting).")
    lines.append("")

    return "\n".join(lines).strip() + "\n"


def generate_report_file(results: Dict[str, Any], cfg: Dict[str, Any], output_path: str | Path) -> None:
    text = generate_report_markdown(results, cfg)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate markdown report from results.json")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    parser.add_argument("--results", default="artifacts/results.json", help="Path to results.json")
    parser.add_argument("--output", default="artifacts/report.md", help="Output markdown path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    results = read_json(args.results)
    generate_report_file(results, cfg, args.output)
    print(f"Report written to {args.output}")


if __name__ == "__main__":
    main()
