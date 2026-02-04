from __future__ import annotations

import json
import hashlib
from pathlib import Path
from typing import Any, Dict

def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def config_hash(cfg: dict) -> str:
    raw = json.dumps(cfg, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]

def freeze_config_to_out(cfg: dict, out_dir: Path) -> str:
    h = config_hash(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "config_frozen.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, sort_keys=True)
    with open(out_dir / "config_hash.txt", "w", encoding="utf-8") as f:
        f.write(h + "\n")
    return h
