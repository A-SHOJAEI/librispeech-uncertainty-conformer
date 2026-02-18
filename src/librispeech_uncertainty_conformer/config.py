from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict

import yaml


Config = Dict[str, Any]


def load_config(path: str | Path) -> Config:
    config_path = Path(path).resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        cfg: Config = yaml.safe_load(handle)

    root = config_path.parent.parent if config_path.parent.name == "configs" else Path.cwd()
    cfg["_meta"] = {
        "config_path": str(config_path),
        "project_root": str(root.resolve()),
    }

    paths = cfg.setdefault("paths", {})
    data_root = Path(paths.get("data_root", "data"))
    artifacts_root = Path(paths.get("artifacts_root", "artifacts"))

    if not data_root.is_absolute():
        data_root = (root / data_root).resolve()
    if not artifacts_root.is_absolute():
        artifacts_root = (root / artifacts_root).resolve()

    paths["data_root"] = str(data_root)
    paths["artifacts_root"] = str(artifacts_root)
    paths.setdefault("raw_root", str((data_root / "raw").resolve()))
    paths.setdefault("extract_root", str((data_root / "extracted").resolve()))
    paths.setdefault("manifest_root", str((data_root / "manifests").resolve()))
    paths.setdefault("checkpoint_root", str((artifacts_root / "checkpoints").resolve()))
    paths.setdefault("logs_root", str((artifacts_root / "logs").resolve()))

    tok = cfg.setdefault("tokenizer", {})
    model_prefix = Path(tok.get("model_prefix", artifacts_root / "tokenizer"))
    if not model_prefix.is_absolute():
        model_prefix = (root / model_prefix).resolve()
    tok["model_prefix"] = str(model_prefix)

    return cfg


def config_hash(cfg: Config) -> str:
    compact = json.dumps(cfg, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(compact.encode("utf-8")).hexdigest()[:16]
